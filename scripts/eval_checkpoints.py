#!/usr/bin/env python

import argparse
import pathlib
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description="Evaluate multiple checkpoints with eval_with_gt.py")
    parser.add_argument("--checkpoint_dir", type=str, required=True)
    parser.add_argument("--pattern", type=str, default="*.ckpt")
    parser.add_argument("--n_test", type=int, default=20)
    parser.add_argument("--n_envs", type=int, default=4)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--eval_mode", type=str, default="test", choices=["test", "test_reset"])
    parser.add_argument("--output_dir", type=str, default="results/eval_ckpts")
    args = parser.parse_args()

    script_path = pathlib.Path(__file__).resolve().parent / "eval_with_gt.py"
    checkpoint_dir = pathlib.Path(args.checkpoint_dir)
    output_dir = pathlib.Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoints = sorted(checkpoint_dir.glob(args.pattern))
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints matched {args.pattern} in {checkpoint_dir}")

    for ckpt in checkpoints:
        output_path = output_dir / f"{ckpt.stem}.json"
        cmd = [
            sys.executable,
            str(script_path),
            "--checkpoint",
            str(ckpt),
            "--n_test",
            str(args.n_test),
            "--n_envs",
            str(args.n_envs),
            "--gpu",
            str(args.gpu),
            "--eval_mode",
            args.eval_mode,
            "--output",
            str(output_path),
        ]
        print(f"[eval] {ckpt.name}")
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
