#!/bin/bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)

TASK="${1:-}"
RUN_TAG="${2:-baseline01}"
SEED="${3:-0}"
GPU="${4:-0}"
EPOCHS="${5:-180}"

if [[ -z "${TASK}" ]]; then
  echo "Usage: bash scripts/run_extra_core_task_baseline_gt.sh <TASK> [RUN_TAG] [SEED] [GPU] [EPOCHS]" >&2
  exit 1
fi

case "${TASK}" in
  Square_D0|Stack_D0|Threading_D0|StackThree_D0|ThreePieceAssembly_D0|NutAssembly_D0|PickPlace_D0)
    ;;
  *)
    echo "Error: unsupported extra task '${TASK}'." >&2
    exit 1
    ;;
esac

ALG="dp_unet_mlp_moe"
OUT_DIR="${REPO_ROOT}/moe-dp/data/outputs/${TASK}-${ALG}-${RUN_TAG}_seed${SEED}"
CKPT_DIR="${OUT_DIR}/checkpoints"
GT_ROOT="${REPO_ROOT}/results/gt_search_v2/${TASK}/s0"
PYTHON_BIN="/home/hfel1/miniforge3/envs/moedp/bin/python"
BASELINE_EVAL_DIR="${REPO_ROOT}/moe-dp/data/outputs/${TASK}-${ALG}-baseline_seed42"
GT_EVAL_DIR="${REPO_ROOT}/moe-dp/data/outputs/${TASK}-${ALG}-gt_v2_seed42"

cd "${REPO_ROOT}"

CKPT=$(CKPT_DIR="${CKPT_DIR}" "${PYTHON_BIN}" - <<'PY'
import os

ckpt_dir = os.environ["CKPT_DIR"]
if not os.path.isdir(ckpt_dir):
    print("")
    raise SystemExit(0)
best = None
best_score = float("-inf")

for name in os.listdir(ckpt_dir):
    if name == "latest.ckpt":
        continue
    if "test_mean_score-" in name:
        score = float(name.rsplit("test_mean_score-", 1)[1].split(".ckpt")[0])
    elif "test_mean_score=" in name:
        score = float(name.split("test_mean_score=", 1)[1].split(".ckpt")[0])
    else:
        continue
    if score > best_score:
        best_score = score
        best = name

if best is None:
    raise SystemExit(f"No scored checkpoint found in {ckpt_dir}")

print(os.path.join(ckpt_dir, best))
PY
)

if [[ -z "${CKPT}" ]]; then
  bash scripts/train_policy.sh "${ALG}" "${TASK}" "${RUN_TAG}" "${SEED}" "${GPU}" \
    training.num_epochs="${EPOCHS}" \
    training.rollout_every=20 \
    training.checkpoint_every=20 \
    checkpoint.save_ckpt=True \
    checkpoint.save_last_ckpt=False \
    task.env_runner.n_envs=4 \
    task.env_runner.n_test=50 \
    task.env_runner.n_test_vis=0

  CKPT=$(CKPT_DIR="${CKPT_DIR}" "${PYTHON_BIN}" - <<'PY'
import os

ckpt_dir = os.environ["CKPT_DIR"]
best = None
best_score = float("-inf")

for name in os.listdir(ckpt_dir):
    if name == "latest.ckpt":
        continue
    if "test_mean_score-" in name:
        score = float(name.rsplit("test_mean_score-", 1)[1].split(".ckpt")[0])
    elif "test_mean_score=" in name:
        score = float(name.split("test_mean_score=", 1)[1].split(".ckpt")[0])
    else:
        continue
    if score > best_score:
        best_score = score
        best = name

if best is None:
    raise SystemExit(f"No scored checkpoint found in {ckpt_dir}")

print(os.path.join(ckpt_dir, best))
PY
)
else
  echo "Reusing existing checkpoint: ${CKPT}"
fi

echo "BEST_CKPT=${CKPT}"

if ! find "${BASELINE_EVAL_DIR}" -path '*/runner_log.txt' -print -quit | grep -q .; then
  bash scripts/eval_policy_mimicgen_async.sh \
    --alg "${ALG}" \
    --task "${TASK}" \
    --checkpoint "${CKPT}" \
    --tag baseline \
    --seed 42 \
    --gpu "${GPU}" \
    --n-envs 4 \
    --n-test 50 \
    --n-test-vis 0
else
  echo "Skipping baseline eval; found existing runner_log under ${BASELINE_EVAL_DIR}"
fi

GT_NOISE=$(GT_ROOT="${GT_ROOT}" TASK="${TASK}" "${PYTHON_BIN}" - <<'PY'
import os
import pathlib

gt_root = pathlib.Path(os.environ["GT_ROOT"])
task = os.environ["TASK"]
matches = sorted(gt_root.glob(f"{task}_*/gt_noise.npy"))
print(matches[-1] if matches else "")
PY
)

if [[ -z "${GT_NOISE}" ]]; then
  "${PYTHON_BIN}" scripts/search_golden_ticket.py \
    --checkpoint "${CKPT}" \
    --eval_mode test_reset \
    --num_tickets 16 \
    --sigma 1.0 \
    --coarse_n_test 4 \
    --refine_topk 4 \
    --refine_n_test 20 \
    --confirm_topk 4 \
    --confirm_n_test 50 \
    --baseline_test_min 0.50 \
    --selection_mode safe_reset \
    --n_envs 1 \
    --seed 0 \
    --gpu "${GPU}" \
    --output_dir "${GT_ROOT}"
else
  echo "Reusing existing GT noise: ${GT_NOISE}"
fi

GT_NOISE=$(GT_ROOT="${GT_ROOT}" TASK="${TASK}" "${PYTHON_BIN}" - <<'PY'
import os
import pathlib

gt_root = pathlib.Path(os.environ["GT_ROOT"])
task = os.environ["TASK"]
matches = sorted(gt_root.glob(f"{task}_*/gt_noise.npy"))
print(matches[-1] if matches else "")
PY
)

if [[ -z "${GT_NOISE}" ]]; then
  echo "Error: failed to locate GT noise under ${GT_ROOT}" >&2
  exit 1
fi

echo "GT_NOISE=${GT_NOISE}"

if ! find "${GT_EVAL_DIR}" -path '*/runner_log.txt' -print -quit | grep -q .; then
  bash scripts/eval_policy_mimicgen_async.sh \
    --alg "${ALG}" \
    --task "${TASK}" \
    --checkpoint "${CKPT}" \
    --tag gt_v2 \
    --seed 42 \
    --gpu "${GPU}" \
    --n-envs 4 \
    --n-test 50 \
    --n-test-vis 0 \
    --gt-noise "${GT_NOISE}"
else
  echo "Skipping GT eval; found existing runner_log under ${GT_EVAL_DIR}"
fi
