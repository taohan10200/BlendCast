#!/bin/bash
# serve_with_logs.sh — start vLLM inference service (training rollout uses)
# run in tmux window 0
set -e

CONFIG_FILE="${1:-train/config.yaml}"
MODEL_PATH="${AGENTCAST_MODEL_PATH:-models/Qwen3.5-9B}"
PORT="${AGENTCAST_VLLM_PORT:-8000}"
LOG_FILE="logs/vllm_server.log"

mkdir -p logs

echo "=== AgentCast vLLM servicestart ==="
echo "  modelPaths: $MODEL_PATH"
echo "  port: $PORT"
echo "  log: $LOG_FILE"
echo ""

python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_PATH" \
    --tensor-parallel-size 2 \
    --max-model-len 16384 \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.9 \
    --port "$PORT" \
    --served-model-name "Qwen/Qwen2.5-7B-Instruct" \
    2>&1 | tee "$LOG_FILE"
