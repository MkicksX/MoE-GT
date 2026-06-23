#!/bin/bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/../../.." && pwd)

TASK="Coffee_Preparation_T0"
GPU="0"
SEED="0"
SEARCH_TAG="s0"
CKPT="/media/hfel1/UbuntuFiles1/MZJ/moedp/moe-dp/data/outputs/Coffee_Preparation_T0-dp_unet_mlp_moe-overnight_coffee01_seed0/checkpoints/epoch-0120-test_mean_score-0.480.ckpt"
SEARCH_ROOT="${REPO_ROOT}/results/gt_search_v2/${TASK}/${SEARCH_TAG}"
EVAL_TAG="gt_v2"

cd "${REPO_ROOT}"

python3 scripts/search_golden_ticket.py \
  --checkpoint "${CKPT}" \
  --eval_mode test_reset \
  --num_tickets 16 \
  --sigma 1.0 \
  --coarse_n_test 4 \
  --refine_topk 4 \
  --refine_n_test 20 \
  --confirm_topk 4 \
  --confirm_n_test 50 \
  --baseline_test_min 0.46 \
  --selection_mode safe_reset \
  --n_envs 1 \
  --seed "${SEED}" \
  --gpu "${GPU}" \
  --output_dir "${SEARCH_ROOT}"

GT_NOISE=$(find "${SEARCH_ROOT}" -path "*/${TASK}_*/gt_noise.npy" | sort | tail -n 1)

if [[ -z "${GT_NOISE}" ]]; then
  echo "Error: failed to locate GT noise under ${SEARCH_ROOT}" >&2
  exit 1
fi

echo "GT_NOISE=${GT_NOISE}"

bash scripts/eval_policy_mimicgen_async.sh \
  --alg dp_unet_mlp_moe \
  --task "${TASK}" \
  --checkpoint "${CKPT}" \
  --tag "${EVAL_TAG}" \
  --seed 42 \
  --gpu "${GPU}" \
  --n-envs 4 \
  --n-test 50 \
  --n-test-vis 0 \
  --gt-noise "${GT_NOISE}"
