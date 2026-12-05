#!/usr/bin/env python3
"""
scripts/precompute_cache.py
===========================
Pre-warm the local NPZ cache for model forecasts and ERA5 ground truth.

Without pre-warming, the cache is populated lazily on first access (each NC or
NAS read triggers a write-through save).  This script batches the pre-warming
so that subsequent benchmark / serve / SFT runs read entirely from local disk.

Usage
-----
# Pre-warm model forecast NPZ cache for all 2025 init_times, all leads
python scripts/precompute_cache.py forecasts \
    --init-start 20250101 --init-end 20251231 \
    --lead-times 24 48 72 96 120 144 168 192 216 240 \
    --workers 16

# Pre-warm ERA5 cache for every 6-hour valid_time in 2025
python scripts/precompute_cache.py era5 \
    --init-start 20250101 --init-end 20251231 \
    --workers 8

# Pre-warm both in one command
python scripts/precompute_cache.py all \
    --init-start 20250101 --init-end 20251231 \
    --lead-times 24 48 72 96 120 144 168 192 216 240 \
    --workers 16
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

# Redirect C-level stderr (fd 2) to /dev/null to suppress the HDF5
# format-detection diagnostic ("unable to open file: name = 'mem'") that fires
# on every netCDF4.Dataset(memory=...) call.  Python's sys.stderr is kept open
# on the real terminal so logging and exception tracebacks remain visible.
_real_stderr_fd = os.dup(2)
_devnull_fd = os.open(os.devnull, os.O_WRONLY)
os.dup2(_devnull_fd, 2)
os.close(_devnull_fd)
sys.stderr = os.fdopen(_real_stderr_fd, "w", 1)
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import List

from tqdm import tqdm

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

from configs.path_config import FORECAST_ROOT, FC_INDEX_CACHE, ERA5_CACHE_DIR
from env.config import ALL_MODELS
from env.forecast_cache import ForecastCache

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Forecast pre-warming
# ---------------------------------------------------------------------------

def _warm_forecast_one(
    cache: ForecastCache,
    model: str,
    init_time: datetime,
    lead_h: int,
) -> bool:
    """Load one (model, init_time, lead_h); write-through saves to NPZ. Returns True on success."""
    try:
        fc = cache.load_forecast(model, init_time, lead_h)
        return fc is not None
    except Exception as e:
        logger.debug("warm failed %s %s +%dh: %s", model, init_time.strftime("%Y%m%d%H"), lead_h, e)
        return False


def warm_forecasts(
    init_start: datetime,
    init_end: datetime,
    lead_times: List[int],
    n_workers: int = 16,
) -> None:
    cache = ForecastCache(
        outputs_root=FORECAST_ROOT,
        index_cache_path=FC_INDEX_CACHE,
        models=ALL_MODELS,
    )
    models = cache.models
    lead_set = set(lead_times)
    logger.info("Models (%d): %s", len(models), models)

    # Build task list: resolve lead times for all (model, init_time) pairs in
    # parallel to avoid 10k+ sequential NFS iterdir() calls.
    model_init_pairs = [
        (model, it)
        for model in models
        for it in cache.get_available_init_times(model)
        if init_start <= it <= init_end
    ]
    logger.info("Resolving lead times for %d (model, init_time) pairs "
                "(%d workers)…", len(model_init_pairs), n_workers)

    def _resolve(model_it):
        model, it = model_it
        return model, it, set(cache.get_lead_times(model, it)) & lead_set

    tasks = []
    skipped_cached = 0
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for model, it, avail_leads in pool.map(_resolve, model_init_pairs):
            for lh in avail_leads:
                npz = cache._npz_path(model, it, lh)
                if npz.exists():
                    skipped_cached += 1
                else:
                    tasks.append((model, it, lh))

    logger.info("Already cached: %d  |  Pending: %d", skipped_cached, len(tasks))
    if not tasks:
        logger.info("Nothing to do — all NPZ files already exist.")
        return

    saved = failed = 0
    with tqdm(total=len(tasks), desc="forecasts", unit="file", dynamic_ncols=True) as pbar:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = {pool.submit(_warm_forecast_one, cache, m, it, lh): (m, it, lh)
                    for m, it, lh in tasks}
            for fut in as_completed(futs):
                ok = fut.result()
                if ok:
                    saved += 1
                else:
                    failed += 1
                pbar.update(1)
                pbar.set_postfix(saved=saved, failed=failed)

    logger.info("Done — %d saved, %d failed (NC missing or read error)", saved, failed)


# ---------------------------------------------------------------------------
# ERA5 pre-warming
# ---------------------------------------------------------------------------

def _warm_era5_one(valid_time: datetime) -> bool:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))
    try:
        from prepare_sft_from_real_forecasts import load_era5_stat_grids_cached
        grids = load_era5_stat_grids_cached(valid_time)
        return bool(grids)
    except Exception as e:
        logger.debug("ERA5 warm failed %s: %s", valid_time, e)
        return False


def warm_era5(
    init_start: datetime,
    init_end: datetime,
    lead_times: List[int],
    n_workers: int = 8,
) -> None:
    # valid_times = every 6-hour step from init_start to init_end + max(lead_times)
    max_lead = max(lead_times) if lead_times else 0
    valid_end = init_end + timedelta(hours=max_lead)
    valid_times = []
    t = init_start
    while t <= valid_end:
        valid_times.append(t)
        t += timedelta(hours=6)

    logger.info("ERA5 valid_times: %d  (6-hourly from %s to %s)",
                len(valid_times), init_start.strftime("%Y%m%d%H"), valid_end.strftime("%Y%m%d%H"))

    # Filter out already-cached valid_times
    ERA5_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pending = [vt for vt in valid_times
               if not (ERA5_CACHE_DIR / f"{vt.strftime('%Y%m%d%H')}.npz").exists()]
    logger.info("Already cached: %d  /  Pending: %d", len(valid_times) - len(pending), len(pending))

    hit = miss = 0
    with tqdm(total=len(pending), desc="era5", unit="file", dynamic_ncols=True) as pbar:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = {pool.submit(_warm_era5_one, vt): vt for vt in pending}
            for fut in as_completed(futs):
                ok = fut.result()
                if ok:
                    hit += 1
                else:
                    miss += 1
                pbar.update(1)
                pbar.set_postfix(hit=hit, miss=miss)

    logger.info("ERA5 done — %d cached, %d failed/missing", hit, miss)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _dt(s: str) -> datetime:
    return datetime.strptime(s, "%Y%m%d")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-warm AgentCast local NPZ cache")
    parser.add_argument("target", choices=["forecasts", "era5", "all"],
                        help="What to pre-warm")
    parser.add_argument("--init-start", required=True, type=_dt, metavar="YYYYMMDD")
    parser.add_argument("--init-end",   required=True, type=_dt, metavar="YYYYMMDD")
    parser.add_argument("--lead-times", nargs="+", type=int,
                        default=[24, 48, 72, 96, 120, 144, 168, 192, 216, 240])
    parser.add_argument("--workers", type=int, default=16,
                        help="Number of parallel threads")
    args = parser.parse_args()

    if args.target in ("forecasts", "all"):
        warm_forecasts(args.init_start, args.init_end, args.lead_times, args.workers)

    if args.target in ("era5", "all"):
        warm_era5(args.init_start, args.init_end, args.lead_times, max(1, args.workers // 2))


if __name__ == "__main__":
    main()
