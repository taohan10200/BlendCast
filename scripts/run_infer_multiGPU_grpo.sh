#!/usr/bin/env bash
# =============================================================================
# run_infer_multiGPU.sh  —  AgentCast VLM multi-GPU parallel inference
#
# Usage:
#   bash scripts/run_infer_multiGPU_grpo.sh            # run directly (foreground progress dashboard)
#   bash scripts/run_infer_multiGPU_grpo.sh --dry-run  # count tasks only , do not load model
#   bash scripts/run_infer_multiGPU_grpo.sh --merge-only  # skip inference , only merge existing shards
#
# 5 GPUs (2 4 5 6 7) each owns one GPU , each runs a full 9B model , 
# inference progress is shown in a live dashboard; Ctrl-C safe exit , processes continue in background , reruns resume automatically.
# =============================================================================
set -euo pipefail

# ── parameters editable here ──────────────────────────────────────────────────────────
PYTHON=python
CHECKPOINT=./checkpoints/vl_grpo/checkpoint-120
PROCESSOR=models/Qwen3.5-9B

TEMPERATURE=0.7
N_SAMPLES=1
MAX_TOKENS=2480
BATCH_INIT_TIMES=2
EVAL_HOURS="0 12"           # infer once each day at 00Z and 12Z
LEAD_TIMES="24 48 72 96 120 144 168 192 216 240"

# GPU → time ranges (3 GPUs , each shardabout 122 days , evenly split across the year)
declare -A GPU_START=( [0]=20250101 [1]=20250503 [3]=20250902 )
declare -A GPU_END=(   [0]=20250502 [1]=20250901 [3]=20251231 )
GPUS=(0 1 3)

# outputpath
BASE=/path/to/local/resource
WDIR=$BASE/weights_grpo
RDIR=$BASE/raw_outputs/agentcast_grpo
LDIR=$BASE/../logs/infer_grpo_ckpt120
FINAL=$BASE/agentcast_grpo_ckpt120_t${TEMPERATURE}_n${N_SAMPLES}.jsonl
# ─────────────────────────────────────────────────────────────────────────────

DRY_RUN=false
MERGE_ONLY=false
for arg in "$@"; do
    case $arg in
        --dry-run)    DRY_RUN=true ;;
        --merge-only) MERGE_ONLY=true ;;
    esac
done

mkdir -p "$WDIR" "$RDIR" "$LDIR"

# ── progressdashboard ────────────────────────────────────────────────────────────────
# draw a width-character ASCII progress bar
_bar() {
    local written=$1 total=$2 width=${3:-38}
    local filled=0
    [ "$total" -gt 0 ] && filled=$(( written * width / total ))
    local i
    for (( i=0; i<filled; i++ ));       do printf '█'; done
    for (( i=filled; i<width; i++ ));   do printf '░'; done
}

# extract one numeric field from logs; || true ensure no grep result does not trigger set -e
_get() {
    local file=$1 pattern=$2
    grep "$pattern" "$file" 2>/dev/null \
        | grep -o "$pattern[0-9]*" | tail -1 | grep -o '[0-9]*$' || true
}

_monitor() {
    local pid_arr=("$@")
    local REFRESH=20        # refresh interval (seconds)
    local W=38              # progress barwidth

    # Ctrl-C exits monitoring only , background processes continue
    trap 'echo ""; echo "  [hint] monitor exited , background processes are still running.rerun the script to restore the dashboard."; exit 0' INT

    while true; do
        # ── clear screen and redraw ──────────────────────────────────────────────────────────
        printf '\033[H\033[2J'
        printf '════%.0s' $(seq 1 18); echo
        printf '  AgentCast multi-GPU inference progress dashboard    %s\n' "$(date '+%Y-%m-%d %H:%M:%S')"
        printf '════%.0s' $(seq 1 18); echo
        echo

        local all_done=true
        local sum_written=0 sum_total=0

        for i in "${!GPUS[@]}"; do
            local gpu="${GPUS[$i]}"
            local pid="${pid_arr[$i]}"
            local logfile="$LDIR/gpu${gpu}.log"
            local partfile="$WDIR/part_gpu${gpu}.jsonl"

            # read expected total count from logs (supports two formats)
            # old format: "total cases: 1450 ×"
            # new format: tqdm progress bar "0/1420" take the denominator
            local total
            total=$(tr '\r' '\n' < "$logfile" 2>/dev/null \
                    | grep -o '[0-9]*/[0-9]*' | grep -o '/[0-9]*$' \
                    | grep -o '[0-9]*' | sort -n | tail -1) || true
            total=${total:-0}

            # number of written records (JSONL line count , including old resume-skipped records)
            local written=0
            [ -f "$partfile" ] && written=$(wc -l < "$partfile")

            # skipped (resume): from "Resuming: N records" or "already_done=N"
            local skipped
            skipped=$(tr '\r' '\n' < "$logfile" 2>/dev/null \
                      | grep -o 'Resuming: [0-9]*' | grep -o '[0-9]*$' | tail -1) || true
            [ -z "$skipped" ] && skipped=$(_get "$logfile" 'already_done=')
            skipped=${skipped:-0}

            # parse failedrecord count
            local failed
            failed=$(_get "$logfile" 'failed=')
            failed=${failed:-0}

            # process status
            local status
            if kill -0 "$pid" 2>/dev/null; then
                status='\033[33mrunning\033[0m'
                all_done=false
            else
                # check whether it exited normally
                if grep -q 'done\.' "$logfile" 2>/dev/null; then
                    status='\033[32mdone\033[0m  '
                else
                    status='\033[31mexited with error\033[0m'
                    all_done=false   # may have crashed , wait for rerun
                fi
            fi

            # progress percentage
            local pct=0
            [ "$total" -gt 0 ] && pct=$(( (written + skipped) * 100 / total ))

            # draw progress bar
            local effective=$(( written + skipped ))
            local bar; bar=$(_bar "$effective" "$total" "$W")
            printf "  GPU %-2s [%s] %3d%%  written:%-5d skipping:%-5d failed:%-5d  %b\n" \
                "$gpu" "$bar" "$pct" "$written" "$skipped" "$failed" "$status"

            sum_written=$(( sum_written + written + skipped ))
            sum_total=$(( sum_total + (total > 0 ? total : 0) ))
        done

        # ── summary row ────────────────────────────────────────────────────────────
        echo
        printf '────%.0s' $(seq 1 18); echo
        local overall_pct=0
        [ "$sum_total" -gt 0 ] && overall_pct=$(( sum_written * 100 / sum_total ))
        local overall_bar; overall_bar=$(_bar "$sum_written" "$sum_total" "$W")
        printf "  total  [%s] %3d%%  %d / %d\n" \
            "$overall_bar" "$overall_pct" "$sum_written" "$sum_total"
        printf '────%.0s' $(seq 1 18); echo
        printf '  written=successfully written  skipping=already done by resume  failed=parse failed  |  refresh every %ds  |  Ctrl-C exit monitor\n' "$REFRESH"
        printf '────%.0s' $(seq 1 18); echo

        if $all_done; then
            echo ""
            echo "  all GPU processes are done！"
            break
        fi

        sleep "$REFRESH"
    done
}

# ── GPU idle check ──────────────────────────────────────────────────────────────
echo "==== GPU usage check ===="
for gpu in "${GPUS[@]}"; do
    procs=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader --id="$gpu" 2>/dev/null || true)
    if [ -n "$procs" ]; then
        echo "  [warning] GPU $gpu already has processes: PID $(echo "$procs" | tr '\n' ' ')"
    else
        echo "  [OK]   GPU $gpu idle"
    fi
done
echo ""

if $MERGE_ONLY; then
    echo "==== --merge-only: skip inference , merge directly ===="
else
    COMMON_ARGS=(
        --checkpoint       "$CHECKPOINT"
        --processor        "$PROCESSOR"
        --temperature      "$TEMPERATURE"
        --n-samples        "$N_SAMPLES"
        --max-tokens       "$MAX_TOKENS"
        --batch-init-times "$BATCH_INIT_TIMES"
        --eval-hours       $EVAL_HOURS
        --lead-times       $LEAD_TIMES
        --raw-output-dir   "$RDIR"
    )
    $DRY_RUN && COMMON_ARGS+=(--dry-run)

    echo "==== start inference processes ===="
    PIDS=()
    for gpu in "${GPUS[@]}"; do
        logfile="$LDIR/gpu${gpu}.log"
        partfile="$WDIR/part_gpu${gpu}.jsonl"
        echo "  GPU $gpu  ${GPU_START[$gpu]} – ${GPU_END[$gpu]}  log→ $logfile"

        CUDA_VISIBLE_DEVICES=$gpu \
        PYTORCH_ALLOC_CONF=expandable_segments:True \
        "$PYTHON" scripts/infer_vlm_weights.py \
            "${COMMON_ARGS[@]}" \
            --init-start "${GPU_START[$gpu]}" \
            --init-end   "${GPU_END[$gpu]}" \
            --output     "$partfile" \
            >> "$logfile" 2>&1 &
        PIDS+=($!)
    done
    echo ""
    echo "  PID: ${PIDS[*]}"
    echo ""

    if $DRY_RUN; then
        wait "${PIDS[@]}"
        echo "[dry-run] done."
        exit 0
    fi

    # ── foreground dashboard (wait for all processes) ────────────────────────────────────────────
    echo "  waiting for model loading to finish , dashboard will appear after 10s..."
    sleep 10
    _monitor "${PIDS[@]}"

    # check for failures
    FAIL=0
    for i in "${!PIDS[@]}"; do
        gpu=${GPUS[$i]}
        pid=${PIDS[$i]}
        # process has ended (_monitor exits, they should all be done)
        if ! grep -q 'done\.' "$LDIR/gpu${gpu}.log" 2>/dev/null; then
            echo "  [FAIL] GPU $gpu did not exit normally , please check $LDIR/gpu${gpu}.log"
            FAIL=1
        fi
    done
    [ "$FAIL" -eq 1 ] && { echo "partial GPU failed , skipping merge."; exit 1; }
fi

# ── merge shards ─────────────────────────────────────────────────────────────────
echo ""
echo "==== merge shards → $FINAL ===="
PARTS=()
for gpu in "${GPUS[@]}"; do
    p="$WDIR/part_gpu${gpu}.jsonl"
    [ -f "$p" ] && PARTS+=("$p") || echo "  [warning] shard does not exist , skipping: $p"
done
[ ${#PARTS[@]} -eq 0 ] && { echo "  no mergeable shards , exit."; exit 1; }

cat "${PARTS[@]}" > "$FINAL"
echo "  merge done: $(wc -l < "$FINAL") records"
echo "  output: $FINAL"
echo ""
echo "==== all done ===="
