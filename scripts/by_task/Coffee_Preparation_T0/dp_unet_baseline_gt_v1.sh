#!/bin/bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/../../.." && pwd)

bash "${REPO_ROOT}/scripts/run_dp_unet_gt_v1_pipeline.sh" "Coffee_Preparation_T0" "overnight_dp01" "${1:-0}" "${2:-0}"
