#!/bin/bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)

cd "${REPO_ROOT}"

echo "===== Running Kitchen_T0 rescue ====="
bash scripts/run_kitchent0_rescue.sh

echo "===== Running Hammer_Cleanup_T0 rescue ====="
bash scripts/run_hammer_rescue.sh

echo "Done."
