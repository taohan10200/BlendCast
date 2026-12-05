#!/usr/bin/env bash
# eval/run_analyses.sh
# ====================
# Analysis 1: ensemble member count vs WRMSE (equal weight / Oracle)
# Analysis 2: weight-distribution confusion matrix (BlendCast / equal weight / BMA / external VLM vs oracle)
#
# Usage: 
#   bash eval/run_analyses.sh           # run both (Analysis 1 about 2h , Analysis 2 about 2min)
#   bash eval/run_analyses.sh scaling   # run only Analysis 1
#   bash eval/run_analyses.sh weight    # run only Analysis 2
#   bash eval/run_analyses.sh full      # Analysis 1 full set (365 days , about 5h)
#
# output: 
#   results/ensemble_scaling.csv / .pdf / .png
#   results/weight_similarity.csv
#   results/weight_confusion.pdf / .png
#   results/weight_confusion_llm.pdf / .png
#   manuscript/figures/ensemble_scaling.pdf
#   manuscript/figures/weight_confusion.pdf
#   manuscript/figures/weight_confusion_llm.pdf

set -euo pipefail

PYTHON=/path/to/local/resource
REPO=.
LOG_DIR="${REPO}/results/logs"
mkdir -p "${LOG_DIR}" "${REPO}/results"

cd "${REPO}"

MODE="${1:-all}"
RUN_SCALING=true
RUN_WEIGHT=true
SAMPLE_EVERY=4         # default: sample one day every four days ≈ 90 dates × 3 leads = 270 cases , about 2h
[[ "$MODE" == "scaling" ]] && RUN_WEIGHT=false
[[ "$MODE" == "weight"  ]] && RUN_SCALING=false
[[ "$MODE" == "full"    ]] && SAMPLE_EVERY=1    # 365 days , about 5h

# ─────────────────────────────────────────────────────────────────────────────
# Analysis 1: Ensemble size scaling
#   data: 00Z Init , full year 2025 , every ${SAMPLE_EVERY} days
#   subsets: enumerate all C(7,k) (k=1..7 , at most 35 items)
#   Lead: T+72h  T+120h  T+240h
#   variable: Z500  T850
#   parallelism: 8 worker
# ─────────────────────────────────────────────────────────────────────────────
if $RUN_SCALING; then
    echo "════════════════════════════════════════════════════════"
    echo "Analysis 1: Ensemble size scaling  (sample_every=${SAMPLE_EVERY})"
    echo "════════════════════════════════════════════════════════"
    LOG1="${LOG_DIR}/scaling_$(date +%Y%m%d_%H%M%S).log"

    $PYTHON eval/ensemble_size_scaling.py \
        --eval-hours   0 \
        --sample-every "${SAMPLE_EVERY}" \
        --lead-times   120 240 \
        --vars         z500 \
        --max-subsets  35 \
        --workers      8 \
        --output       results/ensemble_scaling.csv \
        2>&1 | tee "${LOG1}"

    echo "✓ Analysis 1 done.  Log → ${LOG1}"

    if [[ -f results/ensemble_scaling.pdf ]]; then
        cp results/ensemble_scaling.pdf manuscript/figures/ensemble_scaling.pdf
        cp results/ensemble_scaling.png manuscript/figures/ensemble_scaling.png
        echo "✓ Figure → manuscript/figures/ensemble_scaling.pdf"
    fi
fi

# ─────────────────────────────────────────────────────────────────────────────
# Analysis 2: Weight distribution similarity (confusion matrix)
#   oracle:    results/optimal_weights.csv      (new solver , covers 00Z+12Z)
#   BlendCast: results/agentcast_ckpt3400_t0.7_n1.jsonl
#   Equal:     generate equal-weight coefficients from members covered by oracle data
#   BMA:       results/bma_2025.json             (inverse-RMSE weights)
#   External:  results/weights/baseline_*_t0.7.jsonl
# ─────────────────────────────────────────────────────────────────────────────
if $RUN_WEIGHT; then
    echo "════════════════════════════════════════════════════════"
    echo "Analysis 2: Weight similarity / confusion matrix"
    echo "════════════════════════════════════════════════════════"
    LOG2="${LOG_DIR}/weight_$(date +%Y%m%d_%H%M%S).log"

    $PYTHON eval/weight_similarity.py \
        --optimal-weights  results/optimal_weights.csv \
        --blendcast-jsonl  results/agentcast_ckpt3400_t0.7_n1.jsonl \
        --include-bma \
        --bma-checkpoint   results/bma_2025.json \
        --extra-jsonl      "InternVL-S1-Pro:results/weights/baseline_intern-s1-pro_t0.7.jsonl" \
        --extra-jsonl      "Kimi-K2.5:results/weights/baseline_kimi-k2.5_t0.7.jsonl" \
        --extra-jsonl      "Qwen3.5-397B:results/weights/baseline_qwen3.5-397b_t0.7.jsonl" \
        --extra-confusion-name weight_confusion_llm \
        --output           results/weight_similarity.csv \
        2>&1 | tee "${LOG2}"

    echo "✓ Analysis 2 done.  Log → ${LOG2}"

    if [[ -f results/weight_confusion.pdf ]]; then
        cp results/weight_confusion.pdf manuscript/figures/weight_confusion.pdf
        cp results/weight_confusion.png manuscript/figures/weight_confusion.png
        echo "✓ Figure → manuscript/figures/weight_confusion.pdf"
    fi

    if [[ -f results/weight_confusion_llm.pdf ]]; then
        cp results/weight_confusion_llm.pdf manuscript/figures/weight_confusion_llm.pdf
        cp results/weight_confusion_llm.png manuscript/figures/weight_confusion_llm.png
        echo "✓ Figure → manuscript/figures/weight_confusion_llm.pdf"
    fi
fi

# ─────────────────────────────────────────────────────────────────────────────
# keyrebuild LaTeX when key figures are ready
# ─────────────────────────────────────────────────────────────────────────────
if [[ -f manuscript/figures/ensemble_scaling.pdf && \
      -f manuscript/figures/weight_confusion.pdf && \
      -f manuscript/figures/weight_confusion_llm.pdf ]]; then
    echo "════════════════════════════════════════════════════════"
    echo "Recompiling LaTeX..."
    echo "════════════════════════════════════════════════════════"
    cd manuscript
    pdflatex -interaction=nonstopmode main.tex 2>&1 | tail -6
    cd "${REPO}"
    echo "✓ manuscript/main.pdf updated"
fi

echo ""
echo "All done."
