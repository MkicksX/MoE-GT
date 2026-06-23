#!/bin/bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/../../.." && pwd)

TASK="Hammer_Cleanup_T0"
ALG="dp_unet"
RUN_TAG="overnight_dp01"
SEED="0"
GPU="0"
OUT_DIR="${REPO_ROOT}/moe-dp/data/outputs/${TASK}-${ALG}-${RUN_TAG}_seed${SEED}"
CKPT_DIR="${OUT_DIR}/checkpoints"
SEARCH_TAG="s0"
SEARCH_ROOT="${REPO_ROOT}/results/gt_search_v2/${TASK}_dp_unet/${SEARCH_TAG}"
EVAL_TAG="gt_v2_dp"

cd "${REPO_ROOT}"

bash scripts/train_policy.sh "${ALG}" "${TASK}" "${RUN_TAG}" "${SEED}" "${GPU}" \
  training.num_epochs=180 \
  training.rollout_every=20 \
  training.checkpoint_every=20 \
  checkpoint.save_ckpt=True \
  task.env_runner.n_envs=4 \
  task.env_runner.n_test=50 \
  task.env_runner.n_test_vis=0

CKPT=$(CKPT_DIR="${CKPT_DIR}" python3 - <<'PY'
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

echo "BEST_CKPT=${CKPT}"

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

python3 scripts/search_golden_ticket.py \
  --checkpoint "${CKPT}" \
  --eval_mode test_reset \
  --num_tickets 16 \
  --sigma 1.0 \
  --coarse_n_test 4 \
  --refine_topk 4 \
  --refine_n_test 20 \
  --confirm_topk 4 \
  --confirm_n_test 100 \
  --baseline_test_min 0.78 \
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
  --alg "${ALG}" \
  --task "${TASK}" \
  --checkpoint "${CKPT}" \
  --tag "${EVAL_TAG}" \
  --seed 42 \
  --gpu "${GPU}" \
  --n-envs 4 \
  --n-test 50 \
  --n-test-vis 0 \
  --gt-noise "${GT_NOISE}"
