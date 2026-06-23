#!/usr/bin/env python

import argparse
import datetime
import pathlib
import time

import numpy as np

from gt_common import (
    evaluate_ticket,
    load_model,
    make_random_ticket,
    summarize_search_results,
    write_json,
)


DEFAULT_CONFIRM_TOPK = 3
DEFAULT_CONFIRM_N_TEST = 100
DEFAULT_BASELINE_TEST_MIN = 0.0


def get_stage_seed_starts(seed, coarse_n_test, refine_n_test, confirm_n_test):
    coarse_start = 100000 + seed * 1000000
    refine_start = coarse_start + coarse_n_test
    confirm_start = refine_start + refine_n_test
    confirm_end = confirm_start + confirm_n_test
    return {
        "coarse": coarse_start,
        "refine": refine_start,
        "confirm": confirm_start,
        "confirm_end": confirm_end,
    }


def get_reset_metric_values(mean_scores):
    return {
        key: float(value)
        for key, value in mean_scores.items()
        if key.startswith("test_reset/") and key.endswith("/mean_score")
    }


def compute_selection_score(confirm_record, selection_mode):
    reset_mean = float(confirm_record["confirm_reset_mean"])
    test_mean = float(confirm_record["confirm_test_mean"])
    reset_metrics = confirm_record["confirm_reset_metrics"]

    if selection_mode == "reset_only":
        return reset_mean
    if selection_mode == "safe_reset":
        return (reset_mean, test_mean)
    if selection_mode == "kitchen_balanced":
        if reset_metrics:
            min_reset = min(reset_metrics.values())
            return (min_reset, reset_mean, test_mean)
        return (reset_mean, test_mean)
    raise ValueError(f"Unsupported selection_mode={selection_mode}")


def select_best_confirm_record(confirm_records, selection_mode, baseline_test_min):
    eligible = [
        record
        for record in confirm_records
        if float(record["confirm_test_mean"]) >= float(baseline_test_min)
    ]
    pool = eligible if eligible else confirm_records
    ranked = sorted(
        pool,
        key=lambda item: compute_selection_score(item, selection_mode),
        reverse=True,
    )
    best = ranked[0]
    return best, ranked, bool(eligible)


def random_search(
    model,
    cfg,
    num_tickets,
    sigma,
    coarse_n_test,
    refine_topk,
    refine_n_test,
    confirm_topk,
    confirm_n_test,
    baseline_test_min,
    selection_mode,
    n_envs,
    eval_mode,
    seed,
    output_dir,
):
    horizon = int(cfg.horizon)
    action_dim = int(cfg.shape_meta.action.shape[0])
    rng = np.random.default_rng(seed)
    stage_seeds = get_stage_seed_starts(
        seed=seed,
        coarse_n_test=coarse_n_test,
        refine_n_test=refine_n_test,
        confirm_n_test=confirm_n_test,
    )
    records = []
    confirm_records = []

    start_time = time.time()
    for ticket_idx in range(num_tickets):
        ticket = make_random_ticket(horizon=horizon, action_dim=action_dim, rng=rng, sigma=sigma)
        eval_dir = output_dir / "coarse" / f"ticket_{ticket_idx:04d}"
        results = evaluate_ticket(
            model=model,
            cfg=cfg,
            ticket=ticket,
            n_test=coarse_n_test,
            n_envs=n_envs,
            eval_mode=eval_mode,
            seed=seed,
            output_dir=eval_dir,
            test_start_seed=stage_seeds["coarse"],
        )
        record = {
            "ticket_idx": ticket_idx,
            "fitness": results["mean"],
            "std": results["std"],
            "ticket": ticket,
            "stage": "coarse",
            "coarse_mean_scores": results["mean_scores"],
        }
        records.append(record)
        elapsed = time.time() - start_time
        print(
            f"[coarse] {ticket_idx + 1}/{num_tickets} "
            f"fitness={results['mean']:.4f} std={results['std']:.4f} "
            f"stage_seed_start={stage_seeds['coarse']} elapsed={elapsed/60:.1f}m"
        )

    coarse_ranked = summarize_search_results(records)
    top_records = coarse_ranked[: min(refine_topk, len(coarse_ranked))]
    refined = []
    for record in top_records:
        eval_dir = output_dir / "refine" / f"ticket_{record['ticket_idx']:04d}"
        results = evaluate_ticket(
            model=model,
            cfg=cfg,
            ticket=record["ticket"],
            n_test=refine_n_test,
            n_envs=n_envs,
            eval_mode=eval_mode,
            seed=seed,
            output_dir=eval_dir,
            test_start_seed=stage_seeds["refine"],
        )
        refined_record = {
            "ticket_idx": record["ticket_idx"],
            "fitness": results["mean"],
            "std": results["std"],
            "ticket": record["ticket"],
            "stage": "refine",
            "coarse_fitness": record["fitness"],
            "refine_mean_scores": results["mean_scores"],
        }
        refined.append(refined_record)
        print(
            f"[refine] ticket={record['ticket_idx']:04d} "
            f"fitness={results['mean']:.4f} std={results['std']:.4f} "
            f"stage_seed_start={stage_seeds['refine']}"
        )

    final_ranked = summarize_search_results(refined if refined else coarse_ranked)

    if eval_mode != "test_reset":
        return {
            "best_record": final_ranked[0],
            "coarse_ranked": coarse_ranked,
            "refine_ranked": final_ranked,
            "confirm_ranked": [],
            "confirm_stage": None,
            "selection_used_fallback": False,
            "stage_seeds": stage_seeds,
        }

    confirm_candidates = final_ranked[: min(confirm_topk, len(final_ranked))]
    for record in confirm_candidates:
        reset_dir = output_dir / "confirm" / "test_reset" / f"ticket_{record['ticket_idx']:04d}"
        test_dir = output_dir / "confirm" / "test" / f"ticket_{record['ticket_idx']:04d}"

        reset_results = evaluate_ticket(
            model=model,
            cfg=cfg,
            ticket=record["ticket"],
            n_test=confirm_n_test,
            n_envs=n_envs,
            eval_mode="test_reset",
            seed=seed,
            output_dir=reset_dir,
            test_start_seed=stage_seeds["confirm"],
        )
        test_results = evaluate_ticket(
            model=model,
            cfg=cfg,
            ticket=record["ticket"],
            n_test=confirm_n_test,
            n_envs=n_envs,
            eval_mode="test",
            seed=seed,
            output_dir=test_dir,
            test_start_seed=stage_seeds["confirm"],
        )

        confirm_record = {
            "ticket_idx": record["ticket_idx"],
            "ticket": record["ticket"],
            "fitness": reset_results["mean"],
            "std": reset_results["std"],
            "stage": "confirm",
            "coarse_fitness": record.get("coarse_fitness"),
            "refine_fitness": record["fitness"],
            "confirm_reset_mean": reset_results["mean"],
            "confirm_reset_std": reset_results["std"],
            "confirm_reset_metrics": get_reset_metric_values(reset_results["mean_scores"]),
            "confirm_test_mean": float(test_results["mean_scores"].get("test/mean_score", test_results["mean"])),
            "confirm_test_std": test_results["std"],
            "confirm_test_metrics": test_results["mean_scores"],
        }
        confirm_records.append(confirm_record)
        print(
            f"[confirm] ticket={record['ticket_idx']:04d} "
            f"reset={confirm_record['confirm_reset_mean']:.4f} "
            f"test={confirm_record['confirm_test_mean']:.4f} "
            f"stage_seed_start={stage_seeds['confirm']}"
        )

    best_record, confirm_ranked, used_constraint = select_best_confirm_record(
        confirm_records=confirm_records,
        selection_mode=selection_mode,
        baseline_test_min=baseline_test_min,
    )
    return {
        "best_record": best_record,
        "coarse_ranked": coarse_ranked,
        "refine_ranked": final_ranked,
        "confirm_ranked": confirm_ranked,
        "confirm_stage": {
            "selection_mode": selection_mode,
            "baseline_test_min": baseline_test_min,
            "constraint_satisfied": used_constraint,
        },
        "selection_used_fallback": not used_constraint,
        "stage_seeds": stage_seeds,
    }


def infer_default_selection_mode(task_name, eval_mode):
    if eval_mode != "test_reset":
        return "reset_only"
    if task_name == "Kitchen_T0":
        return "kitchen_balanced"
    return "safe_reset"


def main():
    parser = argparse.ArgumentParser(description="Search for a fixed Golden Ticket noise vector.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--search_method", type=str, default="random", choices=["random"])
    parser.add_argument("--num_tickets", type=int, default=64)
    parser.add_argument("--sigma", type=float, default=1.0)
    parser.add_argument("--coarse_n_test", type=int, default=1)
    parser.add_argument("--refine_topk", type=int, default=8)
    parser.add_argument("--refine_n_test", type=int, default=5)
    parser.add_argument("--confirm_topk", type=int, default=DEFAULT_CONFIRM_TOPK)
    parser.add_argument("--confirm_n_test", type=int, default=DEFAULT_CONFIRM_N_TEST)
    parser.add_argument("--baseline_test_min", type=float, default=DEFAULT_BASELINE_TEST_MIN)
    parser.add_argument(
        "--selection_mode",
        type=str,
        default=None,
        choices=["reset_only", "safe_reset", "kitchen_balanced"],
    )
    parser.add_argument("--n_envs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--eval_mode", type=str, default="test", choices=["test", "test_reset"])
    parser.add_argument("--output_dir", type=str, default="results/gt_search")
    args = parser.parse_args()

    device = f"cuda:{args.gpu}"
    model, cfg = load_model(args.checkpoint, device=device)
    selection_mode = args.selection_mode or infer_default_selection_mode(cfg.task_name, args.eval_mode)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = pathlib.Path(args.output_dir) / f"{cfg.task_name}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    search_results = random_search(
        model=model,
        cfg=cfg,
        num_tickets=args.num_tickets,
        sigma=args.sigma,
        coarse_n_test=args.coarse_n_test,
        refine_topk=args.refine_topk,
        refine_n_test=args.refine_n_test,
        confirm_topk=args.confirm_topk,
        confirm_n_test=args.confirm_n_test,
        baseline_test_min=args.baseline_test_min,
        selection_mode=selection_mode,
        n_envs=args.n_envs,
        eval_mode=args.eval_mode,
        seed=args.seed,
        output_dir=output_dir,
    )

    best = search_results["best_record"]
    best_noise_path = output_dir / "gt_noise.npy"
    np.save(best_noise_path, best["ticket"])

    coarse_ranked = search_results["coarse_ranked"]
    refine_ranked = search_results["refine_ranked"]
    confirm_ranked = search_results["confirm_ranked"]
    coarse_baseline = coarse_ranked[0]["fitness"] if coarse_ranked else None
    refine_baseline = refine_ranked[0]["fitness"] if refine_ranked else None

    meta = {
        "task": cfg.task_name,
        "checkpoint": args.checkpoint,
        "search_method": args.search_method,
        "num_tickets": args.num_tickets,
        "sigma": args.sigma,
        "coarse_n_test": args.coarse_n_test,
        "refine_topk": args.refine_topk,
        "refine_n_test": args.refine_n_test,
        "confirm_topk": args.confirm_topk,
        "confirm_n_test": args.confirm_n_test,
        "baseline_test_min": args.baseline_test_min,
        "selection_mode": selection_mode,
        "n_envs": args.n_envs,
        "seed": args.seed,
        "eval_mode": args.eval_mode,
        "best_ticket_idx": best["ticket_idx"],
        "best_fitness": best["fitness"],
        "best_std": best["std"],
        "coarse_best_fitness": coarse_baseline,
        "refine_best_fitness": refine_baseline,
        "confirm_best_reset_mean": best.get("confirm_reset_mean"),
        "confirm_best_test_mean": best.get("confirm_test_mean"),
        "confirm_best_reset_metrics": best.get("confirm_reset_metrics"),
        "selection_used_fallback": search_results["selection_used_fallback"],
        "confirm_stage": search_results["confirm_stage"],
        "stage_seed_starts": search_results["stage_seeds"],
        "gt_noise_path": str(best_noise_path),
    }
    write_json(output_dir / "gt_noise_meta.json", meta)

    leaderboard = []
    for item in refine_ranked[: min(20, len(refine_ranked))]:
        leaderboard.append(
            {
                "ticket_idx": item["ticket_idx"],
                "fitness": item["fitness"],
                "std": item["std"],
                "stage": item["stage"],
            }
        )

    confirm_leaderboard = []
    for item in confirm_ranked[: min(20, len(confirm_ranked))]:
        confirm_leaderboard.append(
            {
                "ticket_idx": item["ticket_idx"],
                "confirm_reset_mean": item["confirm_reset_mean"],
                "confirm_test_mean": item["confirm_test_mean"],
                "confirm_reset_metrics": item["confirm_reset_metrics"],
                "stage": item["stage"],
            }
        )

    write_json(
        output_dir / "leaderboard.json",
        {
            "results": leaderboard,
            "confirm_results": confirm_leaderboard,
        },
    )

    print(f"Best ticket: {best['ticket_idx']:04d}")
    print(f"Best fitness: {best['fitness']:.4f} +/- {best['std']:.4f}")
    if "confirm_test_mean" in best:
        print(
            f"Confirm metrics: reset={best['confirm_reset_mean']:.4f} "
            f"test={best['confirm_test_mean']:.4f} mode={selection_mode}"
        )
    print(f"Saved ticket to {best_noise_path}")


if __name__ == "__main__":
    main()
