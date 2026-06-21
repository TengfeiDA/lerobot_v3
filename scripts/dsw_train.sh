#!/usr/bin/env bash
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Usage:
#   bash scripts/dsw_train.sh <config_path>
#   bash scripts/dsw_train.sh train_configs/fold_garments/pi05_fold_garments_test_0620.yaml
#   bash scripts/dsw_train.sh train_configs/fold_garments/pi05_fold_garments_test_0620.yaml --resume=true

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ $# -lt 1 || -z "${1:-}" ]]; then
  echo "Usage: bash scripts/dsw_train.sh <config_path> [extra lerobot-train args...]" >&2
  exit 1
fi

CONFIG="${1}"
shift

cd "${REPO_ROOT}"
source .venv/bin/activate

lerobot-train --config_path="${CONFIG}" "$@"
