#!/bin/bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/../../.." && pwd)
cd "${REPO_ROOT}"
bash scripts/run_dp_unet_gt_v1_pipeline.sh ThreePieceAssembly_D0 "${1:-baseline01}" "${2:-0}" "${3:-0}"
