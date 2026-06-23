#!/usr/bin/env python3

import argparse
import os
import pathlib
import sys
import tempfile

import h5py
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
from hydra import compose, initialize_config_dir

from moe_dp.task_registry import get_interface_name, get_max_steps, get_reset_objs


OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("get_max_steps", get_max_steps, replace=True)
OmegaConf.register_new_resolver("split_before_underscore", lambda x: x.split("_")[0], replace=True)
OmegaConf.register_new_resolver("capitalize", lambda x: x.capitalize(), replace=True)


DEFAULT_TASKS = [
    "Square_D0",
    "Stack_D0",
    "Threading_D0",
    "StackThree_D0",
    "ThreePieceAssembly_D0",
    "NutAssembly_D0",
    "PickPlace_D0",
]


def resolve_repo_path(path_value: str) -> pathlib.Path:
    path = pathlib.Path(path_value)
    if path.is_absolute():
        return path
    return APP_ROOT / path


def check_dataset(task: str) -> str:
    dataset_path = APP_ROOT / "data" / task / f"{task}.hdf5"
    if not dataset_path.is_file():
        return f"missing dataset: {dataset_path}"
    with h5py.File(dataset_path, "r") as f:
        env_name = f["data"].attrs["env_args"]
        demo_count = len(f["data"].keys())
    return f"dataset ok demos={demo_count} env_args_present={bool(env_name)}"


def compose_cfg(task: str, alg: str):
    config_dir = str(APP_ROOT / "moe_dp" / "config")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg = compose(
            config_name=alg,
            overrides=[
                f"task={task}",
                f"task_name={task}",
                "logging.mode=offline",
                "training.device=cpu",
                "task.env_runner.n_envs=1",
                "task.env_runner.n_test=1",
                "task.env_runner.n_test_vis=0",
            ],
        )
    return cfg


def check_cfg(task: str, alg: str) -> str:
    cfg = compose_cfg(task, alg)
    dataset_path = resolve_repo_path(cfg.task.dataset.dataset_path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"{alg} dataset path missing: {dataset_path}")
    _ = hydra.utils.instantiate(cfg.policy)
    return f"{alg} cfg ok"


def check_env_runner(task: str) -> str:
    cfg = compose_cfg(task, "dp_unet_mlp_moe")
    env_runner_cfg = OmegaConf.to_container(cfg.task.env_runner, resolve=True)
    if "dataset_path" in env_runner_cfg:
        env_runner_cfg["dataset_path"] = str(resolve_repo_path(env_runner_cfg["dataset_path"]))
    class_path = env_runner_cfg["_target_"]
    params = {k: v for k, v in env_runner_cfg.items() if k != "_target_"}
    module_name, class_name = class_path.rsplit(".", 1)
    module = __import__(module_name, fromlist=[class_name])
    env_runner_cls = getattr(module, class_name)
    with tempfile.TemporaryDirectory(prefix=f"validate_{task}_") as tmpdir:
        params["n_envs"] = 1
        params["n_test"] = 1
        params["n_test_vis"] = 0
        params["max_steps"] = get_max_steps(task)
        params["output_dir"] = tmpdir
        runner = env_runner_cls(**params)
        runner.env.close()
    return "env runner ok"


def check_scripts(task: str) -> str:
    script_root = REPO_ROOT / "scripts" / "by_task" / task
    required = [
        script_root / "moedp_baseline_gt.sh",
        script_root / "dp_unet_baseline_gt_v1.sh",
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        return "missing scripts: " + ", ".join(missing)
    return "scripts ok"


def check_registry(task: str) -> str:
    interface = get_interface_name(task)
    max_steps = get_max_steps(task)
    reset_objs = get_reset_objs(task)
    if not reset_objs:
        return "registry reset objs missing"
    return f"registry ok interface={interface} max_steps={max_steps} reset={reset_objs[0]['reset_obj_name']}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="*", default=DEFAULT_TASKS)
    args = parser.parse_args()

    failed = False
    for task in args.tasks:
        print(f"[task] {task}")
        checks = [
            ("registry", lambda: check_registry(task)),
            ("dataset", lambda: check_dataset(task)),
            ("dp_unet", lambda: check_cfg(task, "dp_unet")),
            ("moedp", lambda: check_cfg(task, "dp_unet_mlp_moe")),
            ("env_runner", lambda: check_env_runner(task)),
            ("scripts", lambda: check_scripts(task)),
        ]
        for name, fn in checks:
            try:
                msg = fn()
                print(f"  [ok] {name}: {msg}")
            except Exception as exc:
                failed = True
                print(f"  [fail] {name}: {type(exc).__name__}: {exc}")
        print()

    if failed:
        raise SystemExit(1)
    print("ALL_CHECKS_PASSED")


if __name__ == "__main__":
    main()
