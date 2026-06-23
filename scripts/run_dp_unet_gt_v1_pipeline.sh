#!/bin/bash

set -euo pipefail

if [[ $# -lt 2 || $# -gt 4 ]]; then
  echo "Usage: $0 <TASK> <RUN_TAG> [GPU] [SEED]" >&2
  exit 1
fi

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
PYTHON_BIN="/home/hfel1/miniforge3/envs/moedp/bin/python"

TASK="$1"
RUN_TAG="$2"
GPU="${3:-0}"
SEED="${4:-0}"
ALG="dp_unet"
N_ENVS="4"
N_TEST="50"
GT_SEARCH_SEED="0"
GT_ROOT="${REPO_ROOT}/results/gt_search_v1/${TASK}_dp_unet/s${GT_SEARCH_SEED}"
OUT_DIR="${REPO_ROOT}/moe-dp/data/outputs/${TASK}-${ALG}-${RUN_TAG}_seed${SEED}"
CKPT_DIR="${OUT_DIR}/checkpoints"
EVAL_TAG="gt_v1_dp"
BASELINE_EVAL_DIR="${REPO_ROOT}/moe-dp/data/outputs/${TASK}-${ALG}-baseline_seed42"
GT_EVAL_DIR="${REPO_ROOT}/moe-dp/data/outputs/${TASK}-${ALG}-${EVAL_TAG}_seed42"

find_best_ckpt() {
  CKPT_DIR_IN="$1" "${PYTHON_BIN}" - <<'PY'
import os

ckpt_dir = os.environ["CKPT_DIR_IN"]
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

print("" if best is None else os.path.join(ckpt_dir, best))
PY
}

cd "${REPO_ROOT}"

CKPT="$(find_best_ckpt "${CKPT_DIR}")"
if [[ -n "${CKPT}" ]]; then
  echo "Reusing existing checkpoint: ${CKPT}"
else
  echo "No scored checkpoint found under ${CKPT_DIR}. Starting training."
  bash scripts/train_policy.sh "${ALG}" "${TASK}" "${RUN_TAG}" "${SEED}" "${GPU}" \
    training.num_epochs=180 \
    training.rollout_every=20 \
    training.checkpoint_every=20 \
    checkpoint.save_ckpt=True \
    checkpoint.save_last_ckpt=False \
    task.env_runner.n_envs="${N_ENVS}" \
    task.env_runner.n_test="${N_TEST}" \
    task.env_runner.n_test_vis=0
  CKPT="$(find_best_ckpt "${CKPT_DIR}")"
fi

if [[ -z "${CKPT}" ]]; then
  echo "Error: failed to find a scored checkpoint in ${CKPT_DIR}" >&2
  exit 1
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
    --n-envs "${N_ENVS}" \
    --n-test "${N_TEST}" \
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
  "${PYTHON_BIN}" scripts/search_golden_ticket_v1.py \
    --checkpoint "${CKPT}" \
    --eval_mode test_reset \
    --num_tickets 16 \
    --sigma 1.0 \
    --coarse_n_test 1 \
    --refine_topk 4 \
    --refine_n_test 5 \
    --n_envs 1 \
    --seed "${GT_SEARCH_SEED}" \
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
    --tag "${EVAL_TAG}" \
    --seed 42 \
    --gpu "${GPU}" \
    --n-envs "${N_ENVS}" \
    --n-test "${N_TEST}" \
    --n-test-vis 0 \
    --gt-noise "${GT_NOISE}"
else
  echo "Skipping GT eval; found existing runner_log under ${GT_EVAL_DIR}"
fi
