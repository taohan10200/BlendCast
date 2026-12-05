#!/bin/bash
# serve_narrative_vl.sh — Start vLLM server for the narrative VL model (Qwen3.5-9B)
# Used by prepare_sft_from_real_forecasts.py --narrative-llm-url http://localhost:8001/v1
# Runs on port 8001 (separate from the rollout server on 8000)
set -e

MODEL_PATH="${NARRATIVE_VL_MODEL_PATH:-models/Qwen3.5-9B}"
PORT="${NARRATIVE_VL_PORT:-8001}"
LOG_FILE="logs/narrative_vl_server.log"
SERVED_NAME="${NARRATIVE_VL_SERVED_NAME:-Qwen/Qwen3.5-9B}"
export CUDA_VISIBLE_DEVICES="${NARRATIVE_VL_GPUS:-2}"

mkdir -p logs

echo "=== AgentCast Narrative VL Server ==="
echo "  Model path : $MODEL_PATH"
echo "  Port       : $PORT"
echo "  Served as  : $SERVED_NAME"
echo "  GPUs       : $CUDA_VISIBLE_DEVICES"
echo "  Log        : $LOG_FILE"
echo ""

vllm serve \
    "$MODEL_PATH" \
    --served-model-name "$SERVED_NAME" \
    --tensor-parallel-size 1 \
    --max-model-len 32768 \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.85 \
    --port "$PORT" \
    --trust-remote-code \
    --limit-mm-per-prompt '{"image": 32}' \
    2>&1 | tee "$LOG_FILE"
