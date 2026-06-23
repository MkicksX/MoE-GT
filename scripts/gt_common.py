#!/usr/bin/env python

import copy
import json
import pathlib
import random
import sys
from typing import Dict, Iterable, List, Optional

import dill
import numpy as np
import torch
from omegaconf import OmegaConf


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
APP_ROOT = REPO_ROOT / "moe-dp"

sys.path.insert(0, str(APP_ROOT))
sys.path.insert(0, str(REPO_ROOT / "third_party" / "robosuite"))
sys.path.insert(0, str(REPO_ROOT / "third_party" / "robomimic"))
sys.path.insert(0, str(REPO_ROOT / "third_party" / "mimicgen"))
sys.path.insert(0, str(REPO_ROOT / "third_party" / "robosuite-task-zoo"))
sys.path.insert(0, str(REPO_ROOT / "third_party" / "gym-0.21.0"))

import hydra
from moe_dp.task_registry import get_max_steps

OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("get_max_steps", get_max_steps, replace=True)


def resolve_repo_path(path_value: str) -> pathlib.Path:
    path = pathlib.Path(path_value)
    if path.is_absolute():
        return path

    candidates = [
        APP_ROOT / path,
        REPO_ROOT / path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def set_global_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def load_model(checkpoint_path: str, device: str = "cuda:0"):
    checkpoint_path = resolve_repo_path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    payload = torch.load(str(checkpoint_path), pickle_module=dill, map_location="cpu")
    cfg = copy.deepcopy(payload["cfg"])

    model = hydra.utils.instantiate(cfg.policy)
    state_dict = payload["state_dicts"].get("ema_model", payload["state_dicts"].get("model"))
    if state_dict is None:
        raise KeyError("Checkpoint does not contain model or ema_model state dict")

    clean_state_dict = {}
    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[7:]
        clean_state_dict[key] = value

    model.load_state_dict(clean_state_dict, strict=False)

    normalizer_state = payload["state_dicts"].get("normalizer")
    if normalizer_state is not None:
        model.normalizer.load_state_dict(normalizer_state)

    model.to(device)
    model.eval()
    return model, cfg


def _filter_env_runner(env_runner, eval_mode: str) -> None:
    keep_indices = []
    for idx, prefix in enumerate(env_runner.env_prefixs):
        if eval_mode == "test" and prefix.startswith("test/"):
            keep_indices.append(idx)
        elif eval_mode == "test_reset" and prefix.startswith("test_reset/"):
            keep_indices.append(idx)

    if not keep_indices:
        raise ValueError(f"No envs matched eval_mode={eval_mode}")

    env_runner.env_init_fn_dills = [env_runner.env_init_fn_dills[i] for i in keep_indices]
    env_runner.env_prefixs = [env_runner.env_prefixs[i] for i in keep_indices]
    env_runner.env_seeds = [env_runner.env_seeds[i] for i in keep_indices]


def create_env_runner(
    cfg,
    task_name: str,
    n_envs: int,
    n_test: int,
    output_dir: pathlib.Path,
    eval_mode: str = "test",
    test_start_seed: Optional[int] = None,
):
    env_runner_cfg = OmegaConf.to_container(cfg.task.env_runner, resolve=True)
    dataset_path = env_runner_cfg.get("dataset_path")
    if dataset_path is not None:
        env_runner_cfg["dataset_path"] = str(resolve_repo_path(dataset_path))

    class_path = env_runner_cfg["_target_"]
    params = {key: value for key, value in env_runner_cfg.items() if key != "_target_"}

    module_name, class_name = class_path.rsplit(".", 1)
    module = __import__(module_name, fromlist=[class_name])
    env_runner_cls = getattr(module, class_name)

    params["n_envs"] = n_envs
    params["n_test"] = n_test
    params["n_test_vis"] = 0
    params["max_steps"] = get_max_steps(task_name)
    params["output_dir"] = str(output_dir)
    params["exp_name"] = f"gt_{eval_mode}"
    if test_start_seed is not None:
        params["test_start_seed"] = int(test_start_seed)

    env_runner = env_runner_cls(**params)
    _filter_env_runner(env_runner, eval_mode=eval_mode)
    return env_runner


def load_gt_noise(gt_noise_path: str) -> torch.Tensor:
    gt_noise = np.load(str(resolve_repo_path(gt_noise_path)))
    gt_noise = torch.tensor(gt_noise, dtype=torch.float32)
    if gt_noise.dim() != 2:
        raise ValueError(f"Expected gt_noise to have shape (horizon, action_dim), got {tuple(gt_noise.shape)}")
    return gt_noise


def make_random_ticket(horizon: int, action_dim: int, rng: np.random.Generator, sigma: float) -> np.ndarray:
    return rng.normal(loc=0.0, scale=sigma, size=(horizon, action_dim)).astype(np.float32)


def evaluate_ticket(
    model,
    cfg,
    ticket: Optional[np.ndarray],
    n_test: int,
    n_envs: int,
    eval_mode: str,
    seed: int,
    output_dir: pathlib.Path,
    test_start_seed: Optional[int] = None,
) -> Dict[str, object]:
    device = model.device
    set_global_seeds(seed)
    env_runner = create_env_runner(
        cfg=cfg,
        task_name=cfg.task_name,
        n_envs=n_envs,
        n_test=n_test,
        output_dir=output_dir,
        eval_mode=eval_mode,
        test_start_seed=test_start_seed,
    )

    if ticket is not None:
        env_runner.gt_noise = torch.tensor(ticket, dtype=torch.float32, device=device)
    else:
        env_runner.gt_noise = None

    runner_log = env_runner.run(model)
    scores = []
    prefix = "test/sim_max_reward_" if eval_mode == "test" else "test_reset/"
    for key, value in runner_log.items():
        if key.startswith(prefix) and "sim_max_reward_" in key:
            scores.append(float(value))

    if not scores:
        raise RuntimeError(f"No per-episode scores found for eval_mode={eval_mode}")

    mean_scores = {
        key: float(value)
        for key, value in runner_log.items()
        if key.startswith(prefix) and key.endswith("mean_score")
    }

    return {
        "scores": scores,
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "median": float(np.median(scores)),
        "min": float(np.min(scores)),
        "max": float(np.max(scores)),
        "mean_scores": mean_scores,
        "runner_log": runner_log,
    }


def summarize_search_results(records: Iterable[Dict[str, object]]) -> List[Dict[str, object]]:
    return sorted(records, key=lambda item: item["fitness"], reverse=True)


def write_json(path: pathlib.Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(payload, f, indent=2)
