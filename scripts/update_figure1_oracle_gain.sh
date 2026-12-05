#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="."
WORKDIR="/path/to/local/resource"
CONDA_BIN="/path/to/local/resource"
ENV_NAME="s2s"

CSV_PATH="${REPO_ROOT}/results/equal_and_optimal_wrmse_2025.csv"
FIG_DIR="${REPO_ROOT}/manuscript/figures/motivation_all_init_hours"
CACHE_PATH="${FIG_DIR}/compact_metrics_used_for_motivation_figures.csv"
LOG_DIR="${REPO_ROOT}/logs"
LOCK_DIR="/tmp/agentcast_figure1_oracle_gain.lock"

mkdir -p "${LOG_DIR}"

if ! mkdir "${LOCK_DIR}" 2>/dev/null; then
  printf '[%s] previous update still running; skip\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" \
    >> "${LOG_DIR}/figure1_oracle_gain_cron.log"
  exit 0
fi
trap 'rmdir "${LOCK_DIR}"' EXIT

{
  printf '[%s] update start: %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "${CSV_PATH}"
  cd "${WORKDIR}"
  "${CONDA_BIN}" run -n "${ENV_NAME}" python "${REPO_ROOT}/scripts/plot_intro_motivation_rankings.py" \
    --plots oracle_potential case_oracle_combined \
    --output-dir "${FIG_DIR}" \
    --resume-cache \
    --cache-file "${CACHE_PATH}" \
    --equal-optimal-csv "${CSV_PATH}" \
    --variables z500 q850 u850 t850 t2m u10 v10 msl \
    --case-init-time 2025100212 \
    --lead-hours 24 48 72 96 120 144 168 192 216 240 \
    --models aifs aurora fengwu fuxi graphcast pangu stormer \
    --init-hours 0 6 12 18
  printf '[%s] update done\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
} >> "${LOG_DIR}/figure1_oracle_gain_cron.log" 2>&1
