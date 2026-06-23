#!/bin/bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)

# shellcheck source=./_runtime_env.sh
source "${SCRIPT_DIR}/_runtime_env.sh"

GPU="0"
export CUDA_VISIBLE_DEVICES="${GPU}"

pick_best_ckpt() {
  local ckpt_dir="$1"
  CKPT_DIR="${ckpt_dir}" "${MOEDP_PYTHON_BIN}" - <<'PY'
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
}

find_task_gt_noise() {
  local gt_root="$1"
  local task_name="$2"
  find "${gt_root}" -path "*/${task_name}_*/gt_noise.npy" | sort | tail -n 1
}

run_gt_search_and_eval() {
  local task_name="$1"
  local alg_name="$2"
  local checkpoint_path="$3"
  local gt_root="$4"
  local eval_tag="$5"

  "${MOEDP_PYTHON_BIN}" scripts/search_golden_ticket.py \
    --checkpoint "${checkpoint_path}" \
    --eval_mode test_reset \
    --num_tickets 16 \
    --sigma 1.0 \
    --coarse_n_test 1 \
    --refine_topk 4 \
    --refine_n_test 5 \
    --n_envs 1 \
    --seed 0 \
    --gpu "${GPU}" \
    --output_dir "${gt_root}"

  local gt_noise
  gt_noise=$(find_task_gt_noise "${gt_root}" "${task_name}")
  if [[ -z "${gt_noise}" ]]; then
    echo "Error: failed to locate GT noise for ${task_name} under ${gt_root}" >&2
    exit 1
  fi

  echo "GT_NOISE=${gt_noise}"

  bash scripts/eval_policy_mimicgen_async.sh \
    --alg "${alg_name}" \
    --task "${task_name}" \
    --checkpoint "${checkpoint_path}" \
    --tag "${eval_tag}" \
    --seed 42 \
    --gpu "${GPU}" \
    --n-envs 4 \
    --n-test 50 \
    --n-test-vis 0 \
    --gt-noise "${gt_noise}"
}

cd "${REPO_ROOT}"

echo "===== Stage 1: Finish Coffee GT ====="
COFFEE_TASK="Coffee_Preparation_T0"
COFFEE_ALG="dp_unet_mlp_moe"
COFFEE_RUN_TAG="overnight_coffee01"
COFFEE_SEED="0"
COFFEE_OUT_DIR="${REPO_ROOT}/moe-dp/data/outputs/${COFFEE_TASK}-${COFFEE_ALG}-${COFFEE_RUN_TAG}_seed${COFFEE_SEED}"
COFFEE_CKPT_DIR="${COFFEE_OUT_DIR}/checkpoints"
COFFEE_GT_ROOT="${REPO_ROOT}/results/gt_search"

COFFEE_CKPT=$(pick_best_ckpt "${COFFEE_CKPT_DIR}")
echo "COFFEE_BEST_CKPT=${COFFEE_CKPT}"

run_gt_search_and_eval \
  "${COFFEE_TASK}" \
  "${COFFEE_ALG}" \
  "${COFFEE_CKPT}" \
  "${COFFEE_GT_ROOT}" \
  "gt_weak"

echo "===== Stage 2: Kitchen_T0 baseline + GT ====="
KITCHEN_TASK="Kitchen_T0"
KITCHEN_ALG="dp_unet_mlp_moe"
KITCHEN_RUN_TAG="overnight_kitchent001"
KITCHEN_SEED="0"
KITCHEN_OUT_DIR="${REPO_ROOT}/moe-dp/data/outputs/${KITCHEN_TASK}-${KITCHEN_ALG}-${KITCHEN_RUN_TAG}_seed${KITCHEN_SEED}"
KITCHEN_CKPT_DIR="${KITCHEN_OUT_DIR}/checkpoints"
KITCHEN_GT_ROOT="${REPO_ROOT}/results/gt_search"

bash scripts/train_policy.sh "${KITCHEN_ALG}" "${KITCHEN_TASK}" "${KITCHEN_RUN_TAG}" "${KITCHEN_SEED}" "${GPU}" \
  training.num_epochs=180 \
  training.rollout_every=20 \
  training.checkpoint_every=20 \
  checkpoint.save_ckpt=True \
  task.env_runner.n_envs=4 \
  task.env_runner.n_test=50 \
  task.env_runner.n_test_vis=0

KITCHEN_CKPT=$(pick_best_ckpt "${KITCHEN_CKPT_DIR}")
echo "KITCHEN_BEST_CKPT=${KITCHEN_CKPT}"

bash scripts/eval_policy_mimicgen_async.sh \
  --alg "${KITCHEN_ALG}" \
  --task "${KITCHEN_TASK}" \
  --checkpoint "${KITCHEN_CKPT}" \
  --tag baseline \
  --seed 42 \
  --gpu "${GPU}" \
  --n-envs 4 \
  --n-test 50 \
  --n-test-vis 0

run_gt_search_and_eval \
  "${KITCHEN_TASK}" \
  "${KITCHEN_ALG}" \
  "${KITCHEN_CKPT}" \
  "${KITCHEN_GT_ROOT}" \
  "gt_weak"
