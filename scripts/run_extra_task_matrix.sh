#!/bin/bash

set -euo pipefail

if [[ $# -lt 1 || $# -gt 4 ]]; then
  echo "Usage: $0 <mode:moedp|dpunet|all> [run_tag] [gpu] [seed]" >&2
  exit 1
fi

MODE="$1"
RUN_TAG="${2:-overnight01}"
GPU="${3:-0}"
SEED="${4:-0}"

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
cd "${REPO_ROOT}"

TASKS=(
  Square_D0
  Stack_D0
  Threading_D0
  StackThree_D0
  ThreePieceAssembly_D0
  NutAssembly_D0
  PickPlace_D0
)

run_moedp() {
  local task="$1"
  echo "[moedp] ${task}"
  bash "scripts/by_task/${task}/moedp_baseline_gt.sh" "${RUN_TAG}" "${SEED}" "${GPU}" "180"
}

run_dpunet() {
  local task="$1"
  echo "[dpunet] ${task}"
  bash "scripts/by_task/${task}/dp_unet_baseline_gt_v1.sh" "${RUN_TAG}" "${GPU}" "${SEED}"
}

case "${MODE}" in
  moedp)
    for task in "${TASKS[@]}"; do
      run_moedp "${task}"
    done
    ;;
  dpunet)
    for task in "${TASKS[@]}"; do
      run_dpunet "${task}"
    done
    ;;
  all)
    for task in "${TASKS[@]}"; do
      run_moedp "${task}"
      run_dpunet "${task}"
    done
    ;;
  *)
    echo "Error: mode must be one of moedp|dpunet|all" >&2
    exit 1
    ;;
esac
