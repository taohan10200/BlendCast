"""
configs/path_config.py — AgentCast path and service configuration
===================================================
when migrating or redeploying , only this file needs editing.

parameters are grouped by use stage: 
  [data preparation]  scripts/prepare_sft_from_real_forecasts.py
  [training]      train/train_agent.py   (path-related; hyperparametersremain in train/config.yaml)
  [deployment]      serve/eval_app.py / serve/app.py / serve/weather_tools.py

train/config.yaml path-related fields in (data.era5_root, data.bench_root, 
training.output_dir etc.)must stay consistent with this file , update them together.
"""

from pathlib import Path
import os

# ── repository root directory (inferred automatically , no editing needed)──────────────────────────────────────────
_REPO_ROOT = Path(__file__).resolve().parents[1]


# =============================================================================
# [data preparation] scripts/prepare_sft_from_real_forecasts.py
# =============================================================================

# NWP model forecast NC root directory
# structure: {FORECAST_ROOT}/{model}/{YYYYMMDDHH}/{YYYY-MMDD}-{lead_h}.nc
FORECAST_ROOT = Path(os.environ.get("AGENTCAST_FORECAST_ROOT", "data/forecasts"))

# ERA5 pressure-level truth NPY root directory (grouped by date subdirectory)
# structure: {ERA5_ROOT}/{YYYY-MM-DD}/{HH:MM:SS}-{var}-{level}.npy
ERA5_ROOT = Path(os.environ.get("AGENTCAST_ERA5_ROOT", "data/era5/2025"))

# ERA5 single-level (surface)truth NPY root directory
# structure: {ERA5_SINGLE_ROOT}/{YYYY-MM-DD}/{HH:MM:SS}-{var}.npy
ERA5_SINGLE_ROOT = Path(os.environ.get("AGENTCAST_ERA5_SINGLE_ROOT", "data/era5/single/2025"))

# rendered forecast-map image cache directory (written during data preparation , read during deployment)
IMG_CACHE_DIR = Path(os.environ.get("AGENTCAST_IMG_CACHE_DIR", str(_REPO_ROOT / "data" / "sft_images")))


# =============================================================================
# [training] train/train_agent.py
# corresponds to train/config.yaml in data.era5_root / data.bench_root /
#                               training.output_dir / vllm.base_url
# =============================================================================

# ERA5 data root directory (training reward computation; corresponds to config.yaml data.era5_root)
ERA5_ROOT_TRAIN = Path(os.environ.get("AGENTCAST_ERA5_ROOT_TRAIN", "data/era5"))

# NWP-Benchmark repository path (training reward computation; corresponds to config.yaml data.bench_root)
BENCH_ROOT = Path(os.environ.get("AGENTCAST_BENCH_ROOT", "external/NWP-Benchmark"))

# checkpoint output directory (corresponds to config.yaml training.output_dir)
TRAIN_OUTPUT_DIR = _REPO_ROOT / "checkpoints"

# vLLM rollout service URL (only use_vllm=True is effective when; corresponds to config.yaml vllm.base_url)
VLLM_BASE_URL = "http://localhost:8000/v1"


# =============================================================================
# [deployment] serve/eval_app.py / serve/app.py / serve/weather_tools.py
# =============================================================================

# Qwen base-model path (HuggingFace format directory)
BASE_MODEL_PATH = os.environ.get("AGENTCAST_BASE_MODEL_PATH", "models/Qwen3.5-9B")

# eval_app.py listening port (evaluation dashboard UI)
EVAL_APP_PORT = 8080

# external LLM service proxy URL (llm_server.py started OpenAI compatible interface)
# used for: ① eval_app.py call external baseline models; ② scripts/ generate narrative text
LLM_SERVER_URL = "http://localhost:18081/v1"

# ForecastCache directory-scan JSON cache (safe to delete , automatically rebuilt at startup)
FC_INDEX_CACHE = Path(os.environ.get("AGENTCAST_FC_INDEX_CACHE", str(_REPO_ROOT / "data" / "fc_index_cache.json")))


# =============================================================================
# local precompute cache (avoid repeated NAS reads)
# =============================================================================

# model forecast NPZ cache (float16 , native resolution)
# structure: {NPZ_CACHE_DIR}/{YYYYMMDDHH}/{model}_lead{LLL:03d}.npz
# existing data: ~260 GB (2025 year 6-8 months); new data is written automatically on first NC read
NPZ_CACHE_DIR = Path(os.environ.get("AGENTCAST_NPZ_CACHE_DIR", str(_REPO_ROOT / "precomputed" / "npz_fc")))

# ERA5 truth NPZ cache (native 0.25° 721×1440 arrays; statistics loader downscales on read)
# structure: {ERA5_CACHE_DIR}/{YYYYMMDDHH}.npz   (named by valid_time)
# new data is written automatically on first NAS read; about for a full year 18 GB
ERA5_CACHE_DIR = Path(os.environ.get("AGENTCAST_ERA5_CACHE_DIR", str(_REPO_ROOT / "precomputed" / "era5")))
