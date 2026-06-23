#!/bin/bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
DATA_ROOT="${REPO_ROOT}/moe-dp/data"

download_one() {
  local task_name="$1"
  local remote_name="$2"
  local out_dir="${DATA_ROOT}/${task_name}"
  local out_file="${out_dir}/${task_name}.hdf5"

  mkdir -p "${out_dir}"
  echo "[download] ${task_name} <- ${remote_name}"
  wget -c -O "${out_file}" "https://huggingface.co/datasets/amandlek/mimicgen_datasets/resolve/main/core/${remote_name}"
}

download_one "Square_D0" "square_d0.hdf5"
download_one "Stack_D0" "stack_d0.hdf5"
download_one "Threading_D0" "threading_d0.hdf5"
download_one "StackThree_D0" "stack_three_d0.hdf5"
download_one "ThreePieceAssembly_D0" "three_piece_assembly_d0.hdf5"
download_one "NutAssembly_D0" "nut_assembly_d0.hdf5"
download_one "PickPlace_D0" "pick_place_d0.hdf5"

echo "[done] downloaded extra MimicGen core tasks into ${DATA_ROOT}"
