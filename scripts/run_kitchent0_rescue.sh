#!/bin/bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)

# shellcheck source=./_runtime_env.sh
source "${SCRIPT_DIR}/_runtime_env.sh"

TASK="Kitchen_T0"
ALG="dp_unet_mlp_moe"
RUN_TAG="overnight_kitchent001"
TRAIN_SEED="0"
GPU="0"
SEARCH_SEEDS=(0 1 2 3 4 5)
NUM_TICKETS=16
SIGMA=1.0
COARSE_N_TEST=4
REFINE_TOPK=4
REFINE_N_TEST=20
SEARCH_N_ENVS=1
EVAL_N_ENVS=4
EVAL_N_TEST=100

OUT_DIR="${REPO_ROOT}/moe-dp/data/outputs/${TASK}-${ALG}-${RUN_TAG}_seed${TRAIN_SEED}"
CKPT_DIR="${OUT_DIR}/checkpoints"
GT_ROOT_BASE="${REPO_ROOT}/results/gt_search_rescue/${TASK}"
SUMMARY_DIR="${REPO_ROOT}/results/rescue_summary/${TASK}"
SUMMARY_TSV="${SUMMARY_DIR}/summary.tsv"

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

extract_metric() {
  local log_file="$1"
  local metric_name="$2"
  awk -v key="${metric_name}" 'index($0, key ": ") == 1 {print substr($0, length(key) + 3)}' "${log_file}" | tail -n 1
}

mkdir -p "${SUMMARY_DIR}"
printf "search_seed\tcheckpoint\ttest_mean_score\tpot_reset_mean_score\tcube_reset_mean_score\tgt_noise\n" > "${SUMMARY_TSV}"

cd "${REPO_ROOT}"

CKPT=$(pick_best_ckpt "${CKPT_DIR}")
echo "BEST_CKPT=${CKPT}"
echo "SEARCH_BUDGET=num_tickets=${NUM_TICKETS},coarse_n_test=${COARSE_N_TEST},refine_topk=${REFINE_TOPK},refine_n_test=${REFINE_N_TEST}"
echo "FORMAL_EVAL=n_envs=${EVAL_N_ENVS},n_test=${EVAL_N_TEST}"

for SEARCH_SEED in "${SEARCH_SEEDS[@]}"; do
  echo "===== Kitchen_T0 rescue search seed ${SEARCH_SEED} ====="
  SEARCH_ROOT="${GT_ROOT_BASE}/seed${SEARCH_SEED}"
  mkdir -p "${SEARCH_ROOT}"

  "${MOEDP_PYTHON_BIN}" scripts/search_golden_ticket.py \
    --checkpoint "${CKPT}" \
    --eval_mode test_reset \
    --num_tickets "${NUM_TICKETS}" \
    --sigma "${SIGMA}" \
    --coarse_n_test "${COARSE_N_TEST}" \
    --refine_topk "${REFINE_TOPK}" \
    --refine_n_test "${REFINE_N_TEST}" \
    --n_envs "${SEARCH_N_ENVS}" \
    --seed "${SEARCH_SEED}" \
    --gpu "${GPU}" \
    --output_dir "${SEARCH_ROOT}"

  GT_NOISE=$(find "${SEARCH_ROOT}" -path "*/${TASK}_*/gt_noise.npy" | sort | tail -n 1)
  if [[ -z "${GT_NOISE}" ]]; then
    echo "Error: failed to locate GT noise for ${TASK} seed ${SEARCH_SEED}" >&2
    exit 1
  fi

  echo "GT_NOISE=${GT_NOISE}"

  TAG="rescue_s${SEARCH_SEED}"
  bash scripts/eval_policy_mimicgen_async.sh \
    --alg "${ALG}" \
    --task "${TASK}" \
    --checkpoint "${CKPT}" \
    --tag "${TAG}" \
    --seed 42 \
    --gpu "${GPU}" \
    --n-envs "${EVAL_N_ENVS}" \
    --n-test "${EVAL_N_TEST}" \
    --n-test-vis 0 \
    --gt-noise "${GT_NOISE}"

  RUN_DIR="${REPO_ROOT}/moe-dp/data/outputs/${TASK}-${ALG}-${TAG}_seed42"
  LOG_FILE=$(find "${RUN_DIR}" -path "*/runner_log.txt" | sort | tail -n 1)
  if [[ -z "${LOG_FILE}" ]]; then
    echo "Error: failed to locate runner_log.txt for ${TAG}" >&2
    exit 1
  fi

  TEST_SCORE=$(extract_metric "${LOG_FILE}" "test/mean_score")
  POT_SCORE=$(extract_metric "${LOG_FILE}" "test_reset/PotObject_joint0/mean_score")
  CUBE_SCORE=$(extract_metric "${LOG_FILE}" "test_reset/cube_bread_joint0/mean_score")

  printf "%s\t%s\t%s\t%s\t%s\t%s\n" \
    "${SEARCH_SEED}" "${CKPT}" "${TEST_SCORE}" "${POT_SCORE}" "${CUBE_SCORE}" "${GT_NOISE}" \
    >> "${SUMMARY_TSV}"
done

echo "Saved summary to ${SUMMARY_TSV}"
cat "${SUMMARY_TSV}"
