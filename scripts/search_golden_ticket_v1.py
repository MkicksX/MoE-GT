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


def random_search_v1(
    model,
    cfg,
    num_tickets,
    sigma,
    coarse_n_test,
    refine_topk,
    refine_n_test,
    n_envs,
    eval_mode,
    seed,
    output_dir,
):
    horizon = int(cfg.horizon)
    action_dim = int(cfg.shape_meta.action.shape[0])
    rng = np.random.default_rng(seed)
    coarse_records = []
    refined_records = []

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
        )
        coarse_records.append(
            {
                "ticket_idx": ticket_idx,
                "fitness": results["mean"],
                "std": results["std"],
                "ticket": ticket,
                "stage": "coarse",
                "coarse_mean_scores": results["mean_scores"],
            }
        )
        elapsed = time.time() - start_time
        print(
            f"[coarse-v1] {ticket_idx + 1}/{num_tickets} "
            f"fitness={results['mean']:.4f} std={results['std']:.4f} "
            f"elapsed={elapsed/60:.1f}m"
        )

    coarse_ranked = summarize_search_results(coarse_records)
    for record in coarse_ranked[: min(refine_topk, len(coarse_ranked))]:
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
        )
        refined_records.append(
            {
                "ticket_idx": record["ticket_idx"],
                "fitness": results["mean"],
                "std": results["std"],
                "ticket": record["ticket"],
                "stage": "refine",
                "coarse_fitness": record["fitness"],
                "refine_mean_scores": results["mean_scores"],
            }
        )
        print(
            f"[refine-v1] ticket={record['ticket_idx']:04d} "
            f"fitness={results['mean']:.4f} std={results['std']:.4f}"
        )

    final_ranked = summarize_search_results(refined_records if refined_records else coarse_ranked)
    return {
        "best_record": final_ranked[0],
        "coarse_ranked": coarse_ranked,
        "refine_ranked": final_ranked,
    }


def main():
    parser = argparse.ArgumentParser(description="Search for a fixed Golden Ticket noise vector with V1 coarse/refine semantics.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--search_method", type=str, default="random", choices=["random"])
    parser.add_argument("--num_tickets", type=int, default=16)
    parser.add_argument("--sigma", type=float, default=1.0)
    parser.add_argument("--coarse_n_test", type=int, default=1)
    parser.add_argument("--refine_topk", type=int, default=4)
    parser.add_argument("--refine_n_test", type=int, default=5)
    parser.add_argument("--n_envs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--eval_mode", type=str, default="test_reset", choices=["test", "test_reset"])
    parser.add_argument("--output_dir", type=str, default="results/gt_search_v1")
    args = parser.parse_args()

    device = f"cuda:{args.gpu}"
    model, cfg = load_model(args.checkpoint, device=device)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = pathlib.Path(args.output_dir) / f"{cfg.task_name}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    search_results = random_search_v1(
        model=model,
        cfg=cfg,
        num_tickets=args.num_tickets,
        sigma=args.sigma,
        coarse_n_test=args.coarse_n_test,
        refine_topk=args.refine_topk,
        refine_n_test=args.refine_n_test,
        n_envs=args.n_envs,
        eval_mode=args.eval_mode,
        seed=args.seed,
        output_dir=output_dir,
    )

    best = search_results["best_record"]
    best_noise_path = output_dir / "gt_noise.npy"
    np.save(best_noise_path, best["ticket"])

    meta = {
        "task": cfg.task_name,
        "checkpoint": args.checkpoint,
        "search_method": args.search_method,
        "search_variant": "v1_coarse_refine_only",
        "num_tickets": args.num_tickets,
        "sigma": args.sigma,
        "coarse_n_test": args.coarse_n_test,
        "refine_topk": args.refine_topk,
        "refine_n_test": args.refine_n_test,
        "n_envs": args.n_envs,
        "seed": args.seed,
        "eval_mode": args.eval_mode,
        "best_ticket_idx": best["ticket_idx"],
        "best_fitness": best["fitness"],
        "best_std": best["std"],
        "coarse_best_fitness": search_results["coarse_ranked"][0]["fitness"] if search_results["coarse_ranked"] else None,
        "refine_best_fitness": search_results["refine_ranked"][0]["fitness"] if search_results["refine_ranked"] else None,
        "gt_noise_path": str(best_noise_path),
    }
    write_json(output_dir / "gt_noise_meta.json", meta)

    leaderboard = []
    for item in search_results["refine_ranked"][: min(20, len(search_results["refine_ranked"]))]:
        leaderboard.append(
            {
                "ticket_idx": item["ticket_idx"],
                "fitness": item["fitness"],
                "std": item["std"],
                "stage": item["stage"],
            }
        )
    write_json(output_dir / "leaderboard.json", {"results": leaderboard})

    print(f"Best ticket: {best['ticket_idx']:04d}")
    print(f"Best fitness: {best['fitness']:.4f} +/- {best['std']:.4f}")
    print(f"Saved ticket to {best_noise_path}")


if __name__ == "__main__":
    main()
