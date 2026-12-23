#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PROJECT_ROOT="${PROJECT_ROOT:-$PWD/local_run_data/wakesleep}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE=offline
export VLLM_NO_USAGE_STATS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
exec python3 -u -m v17.launch "$@"
