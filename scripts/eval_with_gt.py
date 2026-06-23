#!/usr/bin/env python

import argparse
import datetime
import pathlib

from gt_common import evaluate_ticket, load_gt_noise, load_model, write_json


def main():
    parser = argparse.ArgumentParser(description="Evaluate a diffusion policy with optional Golden Ticket noise.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--gt_noise", type=str, default=None, help="Path to .npy ticket. Omit for random baseline.")
    parser.add_argument("--n_test", type=int, default=50)
    parser.add_argument("--n_envs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--eval_mode", type=str, default="test", choices=["test", "test_reset"])
    parser.add_argument("--output", type=str, default="results/eval_with_gt.json")
    args = parser.parse_args()

    device = f"cuda:{args.gpu}"
    model, cfg = load_model(args.checkpoint, device=device)

    ticket = None
    if args.gt_noise:
        ticket = load_gt_noise(args.gt_noise).cpu().numpy()

    run_dir = pathlib.Path("data/eval_gt") / datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    results = evaluate_ticket(
        model=model,
        cfg=cfg,
        ticket=ticket,
        n_test=args.n_test,
        n_envs=args.n_envs,
        eval_mode=args.eval_mode,
        seed=args.seed,
        output_dir=run_dir,
    )

    payload = {
        "checkpoint": args.checkpoint,
        "gt_noise": args.gt_noise,
        "task": cfg.task_name,
        "eval_mode": args.eval_mode,
        "n_test": args.n_test,
        "n_envs": args.n_envs,
        "seed": args.seed,
        "mean_score": results["mean"],
        "std_score": results["std"],
        "median_score": results["median"],
        "min_score": results["min"],
        "max_score": results["max"],
        "per_episode_scores": results["scores"],
    }
    write_json(pathlib.Path(args.output), payload)

    print(f"Task: {cfg.task_name}")
    print(f"Mode: {args.eval_mode}")
    print(f"GT: {'yes' if args.gt_noise else 'no'}")
    print(f"Mean score: {results['mean']:.4f} +/- {results['std']:.4f}")
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
