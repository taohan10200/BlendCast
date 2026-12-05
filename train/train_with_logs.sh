#!/bin/bash
# train_with_logs.sh — start AgentCast GRPO training (after the vLLM service is ready)
# run in tmux window 1
set -e

CONFIG_FILE="${1:-train/config.yaml}"
PHASE="${2:-all}"
LOG_FILE="logs/train_$(date +%Y%m%d_%H%M%S).log"

mkdir -p logs checkpoints

echo "=== AgentCast trainingstart ==="
echo "  config: $CONFIG_FILE"
echo "  phase: $PHASE"
echo "  log: $LOG_FILE"
echo ""

# waiting for vLLM serviceready
echo "waiting for vLLM serviceready..."
for i in {1..30}; do
    if curl -s http://localhost:8000/health > /dev/null 2>&1; then
        echo "vLLM service is ready"
        break
    fi
    echo "  Waiting... ($i/30)"
    sleep 10
done

python train/train_agent.py \
    --config "$CONFIG_FILE" \
    --phase "$PHASE" \
    2>&1 | tee "$LOG_FILE"
