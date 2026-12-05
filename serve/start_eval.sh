#!/bin/bash
# serve/start_eval.sh — Start AgentCast VL evaluation dashboard service
#
# Usage：
#   bash serve/start_eval.sh                         # default: GPU 0, port 8080
#   bash serve/start_eval.sh --port 9091             # custom port
#   bash serve/start_eval.sh --llm-server-url http://HOST:18081/v1  # external LLM proxy URL
#   GPU=6 bash serve/start_eval.sh                   # select GPU
#
# Note: llm_server.py runs on a separate server; start it on that machine,
#       then pass its URL with --llm-server-url.

set -e

PYTHON=${PYTHON:-python}

# ── full-finetune mode ──────────────────────────────────────────────────────────────
# step checkpoints contain weights only; specify PROCESSOR separately using the base-model directory
BASE_MODEL=${BASE_MODEL:-checkpoints/agentcast}
PROCESSOR=${PROCESSOR:-models/Qwen3.5-9B}
# LORA=...   # full-finetune mode does not need LoRA

# ── LoRA mode (comment the two lines above and uncomment the two lines below when switching)────────────────────────
# BASE_MODEL=models/Qwen3.5-9B
# PROCESSOR=   # LoRA mode processor uses the same directory as the base model; leave empty
# LORA=./checkpoints/sft_lora_qwen3.5_9B_vl/checkpoint-2900

PORT=${PORT:-8080}
GPU=${GPU:-0}
OMP_NUM_THREADS=${OMP_NUM_THREADS:-16}
MKL_NUM_THREADS=${MKL_NUM_THREADS:-16}
OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-16}
NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-16}
TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}

# parse command-line arguments
_EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --port) PORT="$2"; shift 2 ;;
        --gpu)  GPU="$2";  shift 2 ;;
        *)      _EXTRA_ARGS+=("$1"); shift ;;
    esac
done
set -- "${_EXTRA_ARGS[@]+"${_EXTRA_ARGS[@]}"}"

cd "$(dirname "$0")/.."

echo "╔══════════════════════════════════════════════════════╗"
echo "║      AgentCast VL evaluation dashboard service                     ║"
echo "╠══════════════════════════════════════════════════════╣"
echo "║  Model    : $BASE_MODEL"
echo "║  GPU     : $GPU"
echo "║  port    : $PORT  (service is available after model loading completes)"
echo "║  CPU threads : OMP=$OMP_NUM_THREADS MKL=$MKL_NUM_THREADS OPENBLAS=$OPENBLAS_NUM_THREADS"
echo "╚══════════════════════════════════════════════════════╝"
echo ""

CUDA_VISIBLE_DEVICES=$GPU \
OMP_NUM_THREADS=$OMP_NUM_THREADS \
MKL_NUM_THREADS=$MKL_NUM_THREADS \
OPENBLAS_NUM_THREADS=$OPENBLAS_NUM_THREADS \
NUMEXPR_NUM_THREADS=$NUMEXPR_NUM_THREADS \
TOKENIZERS_PARALLELISM=$TOKENIZERS_PARALLELISM \
  "$PYTHON" serve/eval_app.py \
    --base-model  "$BASE_MODEL" \
    ${PROCESSOR:+--processor "$PROCESSOR"} \
    ${LORA:+--lora "$LORA"} \
    --port        "$PORT" \
    "$@"
