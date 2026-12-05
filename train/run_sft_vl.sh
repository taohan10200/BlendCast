#!/bin/bash
# Launch the existing SFT entry point from the repository root.
# Example: CUDA_VISIBLE_DEVICES=0 bash train/run_sft_vl.sh train/config.local.yaml
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
CONFIG=${1:-train/config.yaml}
mkdir -p logs checkpoints
LOG_FILE="logs/sft_vl_$(date +%Y%m%d_%H%M%S).log"
echo "Config: $CONFIG"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-not set}"
echo "Log: $LOG_FILE"
WANDB_DISABLED=${WANDB_DISABLED:-true} "$PYTHON" train/train_agent.py \
    --config "$CONFIG" --phase sft_vl 2>&1 | tee "$LOG_FILE"
