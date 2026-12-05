"""
eval/benchmark.py
=================
AgentCast quick benchmark evaluation.

Evaluate the following methods on the 2025 test set and compute latitude-weighted RMSE: 
  - 7 independent AI NWP models (pangu / stormer / fengwu / fuxi / graphcast / aurora / aifs)
  - equal_weight   equal-weight ensemble mean
  - bma            BMA weighted (06Z/18Z estimated from init data inverse-RMSE weights)
  - emos           EMOS equal-weight blend after bias correction (06Z/18Z bias estimated from init data)
  - optimal        per-variable oracle weights (oracle , requires ERA5)
  - vlm            VLM inferred weights (loaded from precomputed JSONL)

Train/eval split is based on initialization hour (no temporal leakage): 
  - --train-hours  used for BMA/EMOS parameter estimation (default 06 18)
  - --eval-hours   used for evaluation of all methods (default 00 12)

Usage::

    python eval/benchmark.py \\
        --init-start 20250101 --init-end 20251231 \\
        --lead-times 24 48 72 96 120 144 168 192 216 240 \\
        --train-hours 6 18 \\
        --eval-hours  0 12 \\
        --vlm-jsonl  data/sft_real_forecasts_vl_qwen3.5-397b-jan.jsonl \\
        --output     results/benchmark_2025.csv \\
        --workers    8
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from configs.path_config import FORECAST_ROOT, ERA5_ROOT, ERA5_CACHE_DIR
from env.config import ALL_MODELS, KEY_VARS
from env.forecast_cache import ForecastCache
from scripts.prepare_sft_from_real_forecasts import (
    build_forecast_stat_grids as build_sft_forecast_stat_grids,
    find_optimal_weights_per_var as find_sft_optimal_weights_per_var,
    load_era5_stat_grids_cached as load_sft_era5_stat_grids_cached,
)

logger = logging.getLogger(__name__)

# ── Latitude-weighted metrics (matches NWP-Benchmark/src/common/evaluator.py) ──

def _w1d(lat: np.ndarray) -> np.ndarray:
    """Normalised cosine latitude weights (H,) with mean = 1."""
    w = np.cos(np.deg2rad(lat)).clip(0.0).astype(np.float64)
    return w / (w.mean() + 1e-12)


def _weighted_mean(x: np.ndarray, lat: np.ndarray) -> float:
    """Area-weighted spatial mean of (H, W) field.
    Equivalent to NWP-Benchmark: sum(w2d * x) / sum(w2d) where w2d is broadcast.
    With mean(w1d)=1 → sum(w2d) = H*W, so this equals (w1d[:,no] * x).mean().
    """
    w = _w1d(lat)
    return float((w[:, None] * x).mean())


def wrmse(pred: np.ndarray, gt: np.ndarray, lat: np.ndarray) -> float:
    """Latitude-weighted RMSE for (H, W) arrays."""
    diff = pred.astype(np.float64) - gt.astype(np.float64)
    return float(np.sqrt(_weighted_mean(diff ** 2, lat)))


# ── Evaluation grid: ERA5 native 0.25° (721×1440) ────────────────────────────
# Evaluating on ERA5's own grid eliminates regridding for all 0.25° models
# (aifs, fengwu, fuxi, graphcast, pangu).  Only stormer and aurora need work.

_EVAL_H, _EVAL_W = 721, 1440
_EVAL_LAT = np.linspace(90.0, -90.0, _EVAL_H, dtype=np.float32)   # N→S
_EVAL_LON = np.linspace(0.0, 359.75, _EVAL_W, dtype=np.float32)
_ERA5_NATIVE_CACHE_ROOT = ERA5_CACHE_DIR

# Pre-computed latitude weights for the eval grid — constant for the entire run
_W1D_EVAL: np.ndarray = _w1d(_EVAL_LAT)  # (721,) float64, mean=1

# Per-(H,W) precomputed bilinear weights: (r0,r1,c0,c1,wr,wc,wrap_col)
# Avoids rebuilding scipy RegularGridInterpolator (67 ms/call) for every variable.
_BILINEAR_CACHE: Dict[Tuple[int, int], tuple] = {}


def _precompute_bilinear(src_lat: np.ndarray, src_lon: np.ndarray) -> tuple:
    H, W = len(src_lat), len(src_lon)
    if (H, W) in _BILINEAR_CACHE:
        return _BILINEAR_CACHE[(H, W)]

    lat = (src_lat[::-1] if src_lat[0] > src_lat[-1] else src_lat).astype(np.float64)
    lon = src_lon.astype(np.float64)

    # Append wrap column if lon doesn't reach eval grid's max lon
    if lon[-1] < float(_EVAL_LON[-1]):
        lon = np.append(lon, lon[0] + 360.0)
        wrap_col = True
    else:
        wrap_col = False

    tgt_lat = _EVAL_LAT[::-1].astype(np.float64)   # ascending S→N
    tgt_lon = _EVAL_LON.astype(np.float64)

    # Row indices & weights (along lat axis)
    i = np.searchsorted(lat, tgt_lat.clip(lat[0], lat[-1])) - 1
    i = np.clip(i, 0, len(lat) - 2)
    wr = ((tgt_lat - lat[i]) / (lat[i + 1] - lat[i])).clip(0, 1).astype(np.float32)
    r0 = i.astype(np.int32)
    r1 = r0 + 1

    # Col indices & weights (along lon axis)
    j = np.searchsorted(lon, tgt_lon.clip(lon[0], lon[-1])) - 1
    j = np.clip(j, 0, len(lon) - 2)
    wc = ((tgt_lon - lon[j]) / (lon[j + 1] - lon[j])).clip(0, 1).astype(np.float32)
    c0 = j.astype(np.int32)
    c1 = (j + 1).astype(np.int32)

    # Keep as 1D arrays — numpy broadcasts them efficiently at call time
    # and they stay in CPU cache (r0/r1: 2.8KB, c0/c1: 5.6KB, wr/wc: 2.8/5.6KB)
    # vs precomputed 2D R0/R1/C0/C1 (4 × 4MB = 16MB index reads per call)
    _BILINEAR_CACHE[(H, W)] = (r0, r1, c0, c1, wr, wc, wrap_col)
    return _BILINEAR_CACHE[(H, W)]


# Per-(H,W) cache of target meshgrid points for scipy fallback (kept for reference)
_INTERP_PTS_CACHE: Dict[Tuple[int, int], np.ndarray] = {}


def _regrid_to_eval(arr: np.ndarray, src_lat: np.ndarray, src_lon: np.ndarray) -> Optional[np.ndarray]:
    """Regrid (H, W) → (_EVAL_H, _EVAL_W) ERA5 native 0.25° grid.

    Fast-paths (no scipy):
      • 721×1440 N→S  — identity
      • 721×1440 S→N  — flip rows
      • 720×1440       — pad south-pole row (aurora)
    Fallback: scipy RegularGridInterpolator with cached target pts.
    """
    H, W = arr.shape

    if H == _EVAL_H and W == _EVAL_W:
        arr32 = arr.astype(np.float32)
        return arr32 if src_lat[0] > src_lat[-1] else arr32[::-1, :]

    if H == _EVAL_H - 1 and W == _EVAL_W:
        arr32 = arr.astype(np.float32)
        if src_lat[0] > src_lat[-1]:   # N→S: pad south pole at the end
            return np.concatenate([arr32, arr32[-1:, :]], axis=0)
        else:                           # S→N: pad north pole at the start, then flip
            return np.concatenate([arr32[:1, :], arr32], axis=0)[::-1, :]

    # Fast numpy bilinear fallback — 1D index arrays broadcast cheaply
    try:
        r0, r1, c0, c1, wr, wc, wrap_col = _precompute_bilinear(src_lat, src_lon)
        data = arr.astype(np.float32)
        if src_lat[0] > src_lat[-1]:
            data = data[::-1, :]
        if wrap_col:
            data = np.concatenate([data, data[:, :1]], axis=1)
        # Broadcasting (721,1) × (1,1440) → (721,1440) at call time
        # Indices fit in L1 cache; no 4MB index arrays read from RAM
        out_s2n = (data[r0[:, None], c0[None, :]] * ((1 - wr[:, None]) * (1 - wc[None, :]))
                 + data[r0[:, None], c1[None, :]] * ((1 - wr[:, None]) *      wc[None, :])
                 + data[r1[:, None], c0[None, :]] * (     wr[:, None]  * (1 - wc[None, :]))
                 + data[r1[:, None], c1[None, :]] * (     wr[:, None]  *      wc[None, :]))
        return out_s2n[::-1, :]
    except Exception as e:
        logger.debug("_regrid_to_eval failed: %s", e)
        return None


def _load_era5_native(valid_time: datetime) -> Dict[str, np.ndarray]:
    """Load ERA5 at native 0.25° grid (721, 1440) from precomputed/era5/ NPZ cache."""
    npz_path = _ERA5_NATIVE_CACHE_ROOT / f"{valid_time.strftime('%Y%m%d%H')}.npz"
    if npz_path.exists():
        try:
            data = np.load(str(npz_path), allow_pickle=False)
            # Only load KEY_VARS subset to avoid decompressing unused arrays
            from env.config import KEY_VARS as _KEY_VARS
            keys = [k for k in _KEY_VARS if k in data.files] or list(data.files)
            result = {k: data[k] for k in keys}
            if result:
                return result
        except Exception as e:
            logger.debug("ERA5 cache load failed %s: %s", npz_path, e)
    return {}


def _regrid_batch(arrays: np.ndarray, src_lat: np.ndarray, src_lon: np.ndarray) -> np.ndarray:
    """Batch bilinear regrid (N, H, W) → (N, _EVAL_H, _EVAL_W) using cached indices.

    For non-native grids, processes all N variables in one numpy call (no Python loop).
    """
    N, H, W = arrays.shape
    if H == _EVAL_H and W == _EVAL_W:
        arr32 = arrays.astype(np.float32)
        return arr32 if src_lat[0] > src_lat[-1] else arr32[:, ::-1, :]
    if H == _EVAL_H - 1 and W == _EVAL_W:
        arr32 = arrays.astype(np.float32)
        if src_lat[0] > src_lat[-1]:
            return np.concatenate([arr32, arr32[:, -1:, :]], axis=1)
        return np.concatenate([arr32[:, :1, :], arr32], axis=1)[:, ::-1, :]
    r0, r1, c0, c1, wr, wc, wrap_col = _precompute_bilinear(src_lat, src_lon)
    data = arrays.astype(np.float32)
    if src_lat[0] > src_lat[-1]:
        data = data[:, ::-1, :]
    if wrap_col:
        data = np.concatenate([data, data[:, :, :1]], axis=2)
    out_s2n = (data[:, r0[:, None], c0[None, :]] * ((1 - wr[:, None]) * (1 - wc[None, :]))
             + data[:, r0[:, None], c1[None, :]] * ((1 - wr[:, None]) *      wc[None, :])
             + data[:, r1[:, None], c0[None, :]] * (     wr[:, None]  * (1 - wc[None, :]))
             + data[:, r1[:, None], c1[None, :]] * (     wr[:, None]  *      wc[None, :]))
    return out_s2n[:, ::-1, :]


def _build_model_grids(
    forecasts: Dict[str, object],
    vars: List[str],
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    {model → ForecastData}  →  {model → {var → (721, 1440)}}
    0.25° models (721×1440): zero-cost identity.  Others: batched bilinear.
    """
    grids: Dict[str, Dict[str, np.ndarray]] = {}
    for model, fc in forecasts.items():
        avail_vars = [v for v in vars if fc.has(v)]
        if not avail_vars:
            continue
        H, W = len(fc.lat), len(fc.lon)
        if H == _EVAL_H and W == _EVAL_W:
            # Fast path: process per-var (zero-copy or single flip)
            model_grids: Dict[str, np.ndarray] = {}
            for var in avail_vars:
                out = _regrid_to_eval(fc.get(var), fc.lat, fc.lon)
                if out is not None and np.isfinite(out).any():
                    model_grids[var] = out
        else:
            # Batch all variables in one numpy call — avoids 8× Python loop overhead
            stack = np.stack([fc.get(v) for v in avail_vars], axis=0)  # (N, H, W)
            outs = _regrid_batch(stack, fc.lat, fc.lon)                 # (N, 721, 1440)
            model_grids = {
                v: outs[i] for i, v in enumerate(avail_vars)
                if np.isfinite(outs[i]).any()
            }
        if model_grids:
            grids[model] = model_grids
    return grids


def _sft_optimal_weights_by_var(
    forecasts: Dict[str, object],
    valid_time: datetime,
) -> Dict[str, Dict[str, float]]:
    """Oracle weights using the exact SFT data-generation solver."""
    era5_stat = load_sft_era5_stat_grids_cached(valid_time)
    if not era5_stat:
        return {}
    forecast_stat = build_sft_forecast_stat_grids(forecasts)
    if not forecast_stat:
        return {}
    weights, _ = find_sft_optimal_weights_per_var(
        forecast_stat,
        era5_stat,
        n_restarts=3,
        min_weight=0.03,
    )
    return weights


# ── BMA / EMOS training structures ────────────────────────────────────────────

_KEY_SEP = "\x00"   # separator for tuple→string serialization (safe: not in var/model names)


def _k2s(t: Tuple) -> str:
    return _KEY_SEP.join(str(x) for x in t)


def _s2k(s: str) -> Tuple:
    parts = s.split(_KEY_SEP)
    return (parts[0], int(parts[1]), parts[2])


class BMAweights:
    """
    Per-(variable, lead_h) inverse-RMSE weights estimated from a training set.
    w_m = (1/RMSE_m) / sum_j(1/RMSE_j)
    """

    def __init__(self):
        self._sse: Dict[Tuple[str, int, str], float] = {}
        self._cnt: Dict[Tuple[str, int, str], int]   = {}

    def update(self, var: str, lead_h: int, model: str, pred: np.ndarray,
               gt: np.ndarray, lat: np.ndarray) -> None:
        key = (var, lead_h, model)
        diff = pred.astype(np.float64) - gt.astype(np.float64)
        self._sse[key] = self._sse.get(key, 0.0) + _weighted_mean(diff ** 2, lat)
        self._cnt[key] = self._cnt.get(key, 0) + 1

    def weights(self, var: str, lead_h: int, models: List[str]) -> Dict[str, float]:
        rmse = {}
        for m in models:
            cnt = self._cnt.get((var, lead_h, m), 0)
            if cnt > 0:
                rmse[m] = (self._sse[(var, lead_h, m)] / cnt) ** 0.5
        if not rmse:
            n = len(models)
            return {m: 1.0 / n for m in models}
        inv = {m: 1.0 / (r + 1e-9) for m, r in rmse.items()}
        total = sum(inv.values())
        return {m: v / total for m, v in inv.items()}

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "sse": {_k2s(k): v for k, v in self._sse.items()},
            "cnt": {_k2s(k): v for k, v in self._cnt.items()},
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        logger.info("BMA checkpoint saved → %s (%d entries)", path, len(self._sse))

    @classmethod
    def from_file(cls, path: Path) -> "BMAweights":
        obj = cls()
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        obj._sse = {_s2k(k): v for k, v in data["sse"].items()}
        obj._cnt = {_s2k(k): int(v) for k, v in data["cnt"].items()}
        logger.info("BMA checkpoint loaded ← %s (%d entries)", path, len(obj._sse))
        return obj


class EMOSBiasTable:
    """
    Per-(variable, lead_h, model) mean bias estimated from a training set.
    Bias-corrected forecast: x_corr = x - bias_m
    """

    def __init__(self):
        self._sum: Dict[Tuple[str, int, str], float] = {}
        self._cnt: Dict[Tuple[str, int, str], int]   = {}

    def update(self, var: str, lead_h: int, model: str, pred: np.ndarray,
               gt: np.ndarray, lat: np.ndarray) -> None:
        key = (var, lead_h, model)
        diff = pred.astype(np.float64) - gt.astype(np.float64)
        self._sum[key] = self._sum.get(key, 0.0) + _weighted_mean(diff, lat)
        self._cnt[key] = self._cnt.get(key, 0) + 1

    def bias(self, var: str, lead_h: int, model: str) -> float:
        cnt = self._cnt.get((var, lead_h, model), 0)
        if cnt == 0:
            return 0.0
        return self._sum[(var, lead_h, model)] / cnt

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "sum": {_k2s(k): v for k, v in self._sum.items()},
            "cnt": {_k2s(k): v for k, v in self._cnt.items()},
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        logger.info("EMOS checkpoint saved → %s (%d entries)", path, len(self._sum))

    @classmethod
    def from_file(cls, path: Path) -> "EMOSBiasTable":
        obj = cls()
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        obj._sum = {_s2k(k): v for k, v in data["sum"].items()}
        obj._cnt = {_s2k(k): int(v) for k, v in data["cnt"].items()}
        logger.info("EMOS checkpoint loaded ← %s (%d entries)", path, len(obj._sum))
        return obj


# ── VLM weight loader ─────────────────────────────────────────────────────────

_MODEL_ALIAS: Dict[str, str] = {
    "feng": "fengwu", "feng2": "fengwu",
    "fux": "fuxi",
    "graph": "graphcast", "grapher": "graphcast",
}


def load_vlm_weights(jsonl_path: Path) -> Dict[Tuple[str, int], Dict[str, Dict[str, float]]]:
    """
    Load VLM-inferred weights from a SFT JSONL file.
    Returns {(init_time_str, lead_h) → {var → {model → weight}}}.
    """
    result: Dict[Tuple[str, int], Dict[str, Dict[str, float]]] = {}
    if not jsonl_path.exists():
        logger.warning("VLM JSONL not found: %s", jsonl_path)
        return result
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                meta = rec.get("meta", {})
                it = meta.get("init_time", "")
                lh = int(meta.get("lead_h", 0))
                pw = meta.get("per_var_weights", {})
                if it and lh and pw:
                    result[(it, lh)] = pw
            except Exception:
                pass
    logger.info("Loaded VLM weights for %d (init_time, lead_h) pairs", len(result))
    return result


def _apply_weights(
    model_grids: Dict[str, np.ndarray],   # {model → (H,W)}
    weights: Dict[str, float],
) -> Optional[np.ndarray]:
    """Weighted blend: alias-resolve model names, skip unmatched, normalize to sum=1."""
    total_w = 0.0
    blend = None
    for m, w in weights.items():
        m = _MODEL_ALIAS.get(m, m)  # resolve abbreviations; unmatched keys fall through
        if w <= 0.0 or m not in model_grids or model_grids[m] is None:
            continue
        arr = model_grids[m].astype(np.float64)
        blend = arr * w if blend is None else blend + arr * w
        total_w += w
    if blend is None or total_w < 1e-9:
        return None
    return (blend / total_w).astype(np.float32)


# ── Per-case evaluation ───────────────────────────────────────────────────────

ALL_METHODS = frozenset(["individual", "equal_weight", "bma", "emos", "optimal", "vlm"])


class _nullctx:
    """No-op context manager used when weights_csv is no."""
    def __enter__(self): return self
    def __exit__(self, *_): pass
    def write(self, *_): pass


def evaluate_case(
    init_time: datetime,
    lead_h: int,
    cache: ForecastCache,
    active_models: List[str],
    bma: BMAweights,
    emos: EMOSBiasTable,
    vlm_weights: Dict[Tuple[str, int], Dict[str, Dict[str, float]]],
    vars: List[str],
    is_train: bool,
    methods: Optional[frozenset] = None,
    n_workers: int = 4,
    forecasts: Optional[Dict] = None,
    era5: Optional[Dict] = None,
) -> Tuple[Optional[List[dict]], Optional[List[dict]]]:
    """
    run one (init_time, lead_h) case.

    Returns (metric_rows, weight_rows).  Both are no on failure or in training phase.

    forecasts: pre-loaded {model: ForecastData}; if no, loaded from cache.
    era5:      pre-loaded ERA5 dict; if no, loaded via _load_era5_native.
    metric_rows: [{init_time, lead_h, method, variable, wrmse}, ...]
    weight_rows: [{init_time, lead_h, method, variable, model, weight}, ...]
      Populated for equal_weight / bma / optimal / vlm.
      EMOS uses equal weights (its bias corrections are in the checkpoint JSON).
    """
    active_methods = methods if methods is not None else ALL_METHODS
    valid_time = init_time + timedelta(hours=lead_h)
    it_str = init_time.strftime("%Y%m%d%H")

    # Load all model forecasts in parallel (skip if pre-loaded)
    if forecasts is None:
        forecasts = cache.load_all_models(init_time, lead_h, n_workers=n_workers)
    # Restrict to active_models only (avoids regridding models not in the ensemble)
    if active_models:
        forecasts = {m: fc for m, fc in forecasts.items() if m in active_models}
    if len(forecasts) < 2:
        return None, None

    # Load ERA5 ground truth (skip if pre-fetched by caller)
    if era5 is None:
        era5 = _load_era5_native(valid_time)
    if not era5:
        return None, None

    # Regrid to ERA5 native 0.25° grid (721×1440)
    model_grids_all = _build_model_grids(forecasts, vars)
    if not model_grids_all:
        return None, None

    sft_optimal_weights: Dict[str, Dict[str, float]] = {}
    if (not is_train) and "optimal" in active_methods:
        try:
            sft_optimal_weights = _sft_optimal_weights_by_var(forecasts, valid_time)
        except Exception as e:
            logger.debug("SFT-style optimal weights failed %s +%dh: %s", it_str, lead_h, e)

    lat_stat = _EVAL_LAT  # (721,) N→S

    rows:   List[dict] = []
    wrows:  List[dict] = []   # weight rows: (init_time, lead_h, method, variable, model, weight)

    def _wrow(method: str, model: str, weight: float) -> dict:
        return {"init_time": it_str, "lead_h": lead_h,
                "method": method, "variable": var,
                "model": model, "weight": round(float(weight), 6)}

    for var in vars:
        gt = era5.get(var)
        if gt is None:
            continue

        model_var_grids: Dict[str, np.ndarray] = {
            m: model_grids_all[m][var]
            for m in model_grids_all
            if var in model_grids_all[m] and model_grids_all[m][var] is not None
        }
        if not model_var_grids:
            continue

        avail_models = list(model_var_grids.keys())

        # ── Training phase: only update BMA/EMOS accumulators ────────────────
        if is_train:
            for m, arr in model_var_grids.items():
                bma.update(var, lead_h, m, arr, gt, lat_stat)
                emos.update(var, lead_h, m, arr, gt, lat_stat)
            continue

        # ── Evaluation phase: compute requested methods ───────────────────────
        # gt64 is hoisted here so every method below reuses the same float64 copy.
        gt64 = gt.astype(np.float64)

        def _row(method: str, pred: Optional[np.ndarray]) -> Optional[dict]:
            if pred is None:
                return None
            try:
                d = pred.astype(np.float64) - gt64
                score = float(np.sqrt((_W1D_EVAL[:, None] * d ** 2).mean()))
            except Exception:
                return None
            return {
                "init_time": it_str,
                "lead_h":    lead_h,
                "method":    method,
                "variable":  var,
                "wrmse":     round(score, 5),
            }

        # individual: loop models sharing the same gt64 — 2.5× faster than
        # calling wrmse() per model (which would re-convert gt each time).
        if "individual" in active_methods:
            for m, arr in model_var_grids.items():
                d = arr.astype(np.float64) - gt64
                score = float(np.sqrt((_W1D_EVAL[:, None] * d ** 2).mean()))
                rows.append({"init_time": it_str, "lead_h": lead_h,
                             "method": m, "variable": var,
                             "wrmse": round(score, 5)})

        # Equal weight
        if "equal_weight" in active_methods:
            n_eq = len(avail_models)
            eq_w = {m: 1.0 / n_eq for m in avail_models}
            eq_blend = np.mean([arr.astype(np.float64) for arr in model_var_grids.values()], axis=0).astype(np.float32)
            r = _row("equal_weight", eq_blend)
            if r:
                rows.append(r)
                for m, w in eq_w.items():
                    wrows.append(_wrow("equal_weight", m, w))

        # BMA weighted
        if "bma" in active_methods:
            bma_w = bma.weights(var, lead_h, avail_models)
            bma_blend = _apply_weights(model_var_grids, bma_w)
            r = _row("bma", bma_blend)
            if r:
                rows.append(r)
                for m, w in bma_w.items():
                    wrows.append(_wrow("bma", m, w))

        # EMOS: bias-corrected equal-weight blend (weights not saved; biases are in ckpt)
        if "emos" in active_methods:
            emos_grids = {}
            for m, arr in model_var_grids.items():
                bias = emos.bias(var, lead_h, m)
                emos_grids[m] = (arr.astype(np.float64) - bias).astype(np.float32)
            emos_blend = np.mean([arr.astype(np.float64) for arr in emos_grids.values()], axis=0).astype(np.float32)
            r = _row("emos", emos_blend)
            if r:
                rows.append(r)

        # Optimal (oracle) weights
        if "optimal" in active_methods:
            try:
                opt_w = sft_optimal_weights.get(var, {})
                opt_blend = _apply_weights(model_var_grids, opt_w)
                r = _row("optimal", opt_blend)
                if r:
                    rows.append(r)
                    for m, w in opt_w.items():
                        wrows.append(_wrow("optimal", m, w))
            except Exception as e:
                logger.debug("optimal weights failed %s +%dh %s: %s", it_str, lead_h, var, e)

        # VLM inferred weights
        if "vlm" in active_methods:
            vlm_key = (it_str, lead_h)
            if vlm_key in vlm_weights:
                var_w = vlm_weights[vlm_key].get(var, {})
                if var_w:
                    vlm_w_norm = {m: float(w) for m, w in var_w.items()}
                    vlm_blend = _apply_weights(model_var_grids, vlm_w_norm)
                    r = _row("vlm", vlm_blend)
                    if r:
                        rows.append(r)
                        total_vlm = sum(vlm_w_norm.values()) + 1e-12
                        for m, w in vlm_w_norm.items():
                            wrows.append(_wrow("vlm", m, w / total_vlm))

    metric_rows = rows  if rows  else None
    weight_rows = wrows if wrows else None
    return metric_rows, weight_rows


# ── Main ──────────────────────────────────────────────────────────────────────

def run_benchmark(
    init_start: datetime,
    init_end: datetime,
    lead_times: List[int],
    train_hours: List[int],
    eval_hours: List[int],
    output_csv: Path,
    methods: Optional[List[str]] = None,
    vlm_jsonl: Optional[Path] = None,
    bma_checkpoint: Optional[Path] = None,
    emos_checkpoint: Optional[Path] = None,
    weights_csv: Optional[Path] = None,
    forecast_root: Path = Path(FORECAST_ROOT),
    vars: Optional[List[str]] = None,
    n_workers: int = 4,
    max_cases: Optional[int] = None,
) -> None:
    """
    methods: which methods to evaluate.  no / ["all"] → all methods.
      individual, equal_weight, bma, emos, optimal, vlm

    bma_checkpoint / emos_checkpoint: JSON file to save/load fitted parameters.
      If the file exists it is loaded (skips training).
      If it does not exist and training is needed, it is fitted then saved.

    weights_csv: optional path for per-case weights in long format.
      Columns: init_time, lead_h, method, variable, model, weight.
      Populated for equal_weight / bma / optimal / vlm.
    """
    active_methods = frozenset(methods if methods and methods != ["all"] else ALL_METHODS)
    needs_bma  = "bma"  in active_methods
    needs_emos = "emos" in active_methods

    eval_vars = vars or KEY_VARS
    logger.info("Init range   : %s – %s", init_start.strftime("%Y%m%d"), init_end.strftime("%Y%m%d"))
    logger.info("Methods      : %s", sorted(active_methods))
    logger.info("Train hours  : %s (BMA/EMOS fitting)", train_hours)
    logger.info("Eval  hours  : %s (all method evaluation)", eval_hours)
    logger.info("Lead times   : %s", lead_times)
    logger.info("variables    : %s", eval_vars)
    logger.info("Forecast root: %s", forecast_root)

    # Build cache
    cache = ForecastCache(outputs_root=forecast_root)
    active_models = [m for m in ALL_MODELS if m in cache.models]
    logger.info("Active models (%d): %s", len(active_models), active_models)

    # Discover init_times
    all_its: set = set()
    for m in active_models:
        for it in cache.get_available_init_times(m):
            if init_start <= it <= init_end:
                all_its.add(it)
    all_its_sorted = sorted(all_its)

    train_its = [it for it in all_its_sorted if it.hour in train_hours]
    eval_its  = [it for it in all_its_sorted if it.hour in eval_hours]

    if max_cases:
        train_its = train_its[:max_cases]
        eval_its  = eval_its[:max_cases]

    logger.info("Train init_times (%sZ): %d", "/".join(f"{h:02d}" for h in train_hours), len(train_its))
    logger.info("Eval  init_times (%sZ): %d", "/".join(f"{h:02d}" for h in eval_hours),  len(eval_its))

    # Load VLM weights
    vlm_w: Dict = {}
    if "vlm" in active_methods and vlm_jsonl:
        vlm_w = load_vlm_weights(vlm_jsonl)

    # ── BMA / EMOS: load checkpoint or fit from training data ────────────────
    bma  = BMAweights()
    emos = EMOSBiasTable()

    bma_fitted  = False
    emos_fitted = False

    if needs_bma and bma_checkpoint and Path(bma_checkpoint).exists():
        bma = BMAweights.from_file(bma_checkpoint)
        bma_fitted = True

    if needs_emos and emos_checkpoint and Path(emos_checkpoint).exists():
        emos = EMOSBiasTable.from_file(emos_checkpoint)
        emos_fitted = True

    run_training = (needs_bma and not bma_fitted) or (needs_emos and not emos_fitted)

    t0_total = time.time()

    if run_training:
        logger.info("Phase 1 — BMA/EMOS fitting: %d init_times × %d leads",
                    len(train_its), len(lead_times))
        with tqdm(train_its, desc="TRAIN", unit="init", dynamic_ncols=True) as pbar:
            for it in pbar:
                pbar.set_postfix(init=it.strftime("%Y%m%d%H"))
                bulk = cache.load_forecast_bulk(it, lead_times, n_workers=n_workers * 2)
                valid_times = [it + timedelta(hours=h) for h in lead_times]
                with ThreadPoolExecutor(max_workers=len(lead_times)) as _pool:
                    era5_bulk = dict(zip(lead_times,
                                        _pool.map(_load_era5_native, valid_times)))
                for lead_h in lead_times:
                    try:
                        evaluate_case(
                            it, lead_h, cache, active_models,
                            bma, emos, vlm_w, eval_vars,
                            is_train=True, methods=active_methods, n_workers=n_workers,
                            forecasts=bulk.get(lead_h),
                            era5=era5_bulk.get(lead_h) or None,
                        )
                    except Exception as exc:
                        logger.warning("[TRAIN] case failed %s +%dh: %s",
                                       it.strftime("%Y%m%d%H"), lead_h, exc)
        logger.info("Phase 1 done (%.0fs)", time.time() - t0_total)

        if needs_bma and not bma_fitted and bma_checkpoint:
            bma.save(bma_checkpoint)
        if needs_emos and not emos_fitted and emos_checkpoint:
            emos.save(emos_checkpoint)
    else:
        if needs_bma or needs_emos:
            logger.info("Phase 1 — skipped (checkpoints loaded)")

    # ── Phase 2: evaluation requested methods on eval_hours init_times ─────────
    total_eval = len(eval_its) * len(lead_times)
    logger.info("Phase 2 — Evaluation: %d cases (%d methods)", total_eval, len(active_methods))
    if weights_csv:
        logger.info("weights output: %s", weights_csv)
    done_eval = 0
    written = 0
    w_written = 0

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    metric_fields = ["init_time", "lead_h", "method", "variable", "wrmse"]
    weight_fields = ["init_time", "lead_h", "method", "variable", "model", "weight"]

    if weights_csv:
        weights_csv.parent.mkdir(parents=True, exist_ok=True)

    with open(output_csv, "w", newline="", encoding="utf-8") as fcsv, \
         (open(weights_csv, "w", newline="", encoding="utf-8") if weights_csv else _nullctx()) as fwcsv:

        writer  = csv.DictWriter(fcsv,  fieldnames=metric_fields)
        writer.writeheader()
        wwriter = csv.DictWriter(fwcsv, fieldnames=weight_fields) if weights_csv else None
        if wwriter:
            wwriter.writeheader()

        def _eval_one_lead(
            it: datetime,
            lead_h: int,
            forecasts_for_lead,
            era5_for_lead,
        ) -> Tuple[Optional[List[dict]], Optional[List[dict]]]:
            try:
                return evaluate_case(
                    it, lead_h, cache, active_models,
                    bma, emos, vlm_w, eval_vars,
                    is_train=False, methods=active_methods, n_workers=1,
                    forecasts=forecasts_for_lead,
                    era5=era5_for_lead,
                )
            except Exception as exc:
                logger.warning("[EVAL] case failed %s +%dh: %s",
                               it.strftime("%Y%m%d%H"), lead_h, exc)
                return None, None

        with tqdm(eval_its, desc="EVAL ", unit="init", dynamic_ncols=True) as pbar:
            for it in pbar:
                pbar.set_postfix(init=it.strftime("%Y%m%d%H"), rows=written)
                bulk = cache.load_forecast_bulk(it, lead_times, n_workers=n_workers * 2)
                valid_times = [it + timedelta(hours=h) for h in lead_times]
                with ThreadPoolExecutor(max_workers=len(lead_times)) as _pool:
                    era5_bulk = dict(zip(lead_times,
                                        _pool.map(_load_era5_native, valid_times)))

                # evaluation all lead_times for this init in parallel
                with ThreadPoolExecutor(max_workers=n_workers) as _epool:
                    lead_futures = {
                        _epool.submit(
                            _eval_one_lead, it, lh,
                            bulk.get(lh), era5_bulk.get(lh) or None,
                        ): lh
                        for lh in lead_times
                    }
                    for fut in as_completed(lead_futures):
                        done_eval += 1
                        metric_rows, weight_rows = fut.result()

                        if metric_rows:
                            writer.writerows(metric_rows)
                            fcsv.flush()
                            written += len(metric_rows)

                        if weight_rows and wwriter:
                            wwriter.writerows(weight_rows)
                            fwcsv.flush()
                            w_written += len(weight_rows)

    logger.info("done. Metrics: %d rows → %s", written, output_csv)
    if weights_csv:
        logger.info("      weights: %d rows → %s", w_written, weights_csv)
    logger.info("      Total time: %.0fs", time.time() - t0_total)
    _print_summary(output_csv, eval_vars, lead_times)


def _print_summary(csv_path: Path, vars: List[str], lead_times: List[int]) -> None:
    """Print mean WRMSE per method × variable for test cases."""
    from collections import defaultdict
    sums: Dict[Tuple[str, str], float] = defaultdict(float)
    cnts: Dict[Tuple[str, str], int]   = defaultdict(int)

    with open(csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = (row["method"], row["variable"])
            try:
                sums[key] += float(row["wrmse"])
                cnts[key] += 1
            except (ValueError, KeyError):
                pass

    methods = sorted(set(k[0] for k in sums))
    print("\n" + "=" * 72)
    print(f"{'Method':<18}" + "".join(f"{v:>8}" for v in vars))
    print("-" * 72)
    for method in methods:
        row_str = f"{method:<18}"
        for v in vars:
            key = (method, v)
            if cnts[key]:
                row_str += f"{sums[key]/cnts[key]:>8.2f}"
            else:
                row_str += f"{'N/A':>8}"
        print(row_str)
    print("=" * 72)

    # Skill vs equal_weight
    print("\nskill score (relative to equal-weight baseline , higher is better): ")
    for method in methods:
        if method in ALL_MODELS or method == "equal_weight":
            continue
        scores = []
        for v in vars:
            ew = sums.get(("equal_weight", v), 0)
            cnt_ew = cnts.get(("equal_weight", v), 0)
            m_val = sums.get((method, v), 0)
            cnt_m = cnts.get((method, v), 0)
            if cnt_ew > 0 and cnt_m > 0:
                skill = 1.0 - (m_val / cnt_m) / (ew / cnt_ew)
                scores.append(skill)
        if scores:
            mean_skill = np.mean(scores)
            marker = "★" if mean_skill > 0.02 else ("△" if mean_skill > 0 else "▼")
            print(f"  {method:<16}: {mean_skill:+.3%} {marker}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )

    _method_choices = sorted(ALL_METHODS) + ["all"]

    parser = argparse.ArgumentParser(
        description="AgentCast benchmark evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"available methods: {', '.join(sorted(ALL_METHODS))}  (or 'all')",
    )
    parser.add_argument("--init-start",      default="2025010106", help="evaluation start init_time (YYYYMMDDHH)")
    parser.add_argument("--init-end",        default="2025123118", help="evaluation end init_time (YYYYMMDDHH)")
    parser.add_argument("--train-hours",     nargs="+", type=int, default=[6, 18],
                        help="used for BMA/EMOS parameter estimationinitialization hours (default: 6 18)")
    parser.add_argument("--eval-hours",      nargs="+", type=int, default=[0, 12],
                        help="used for evaluation of all methodsinitialization hours (default: 0 12)")
    parser.add_argument("--methods",         nargs="+", default=["all"],
                        choices=_method_choices, metavar="METHOD",
                        help=f"methods to evaluate , space-separated (default: all).optional: {', '.join(sorted(ALL_METHODS))}")
    parser.add_argument("--lead-times",      nargs="+", type=int,
                        default=[24, 48, 72, 96, 120, 144, 168, 192, 216, 240])
    parser.add_argument("--variables",       nargs="+", default=None,
                        help=f"variables to evaluate (default: {KEY_VARS})")
    parser.add_argument("--forecast-root",   default=str(FORECAST_ROOT))
    parser.add_argument("--vlm-jsonl",       default=None,
                        help="VLM weights JSONL file (meta.per_var_weights field)")
    parser.add_argument("--bma-checkpoint",  default=None,
                        help="BMA Parameters JSON file (load if present and skip training; otherwise save after training)")
    parser.add_argument("--emos-checkpoint", default=None,
                        help="EMOS Parameters JSON file (load if present and skip training; otherwise save after training)")
    parser.add_argument("--output",          default="results/benchmark_2025.csv")
    parser.add_argument("--weights-output",  default=None,
                        help="weights output CSV (long table: init_time/lead_h/method/variable/model/weight)")
    parser.add_argument("--workers",         type=int, default=4,
                        help="number of threads for parallel NC loading")
    parser.add_argument("--max-cases",       type=int, default=None,
                        help="limit init_time count for each phase (for debugging)")
    args = parser.parse_args()

    run_benchmark(
        init_start      = datetime.strptime(args.init_start, "%Y%m%d%H"),
        init_end        = datetime.strptime(args.init_end,   "%Y%m%d%H"),
        lead_times      = args.lead_times,
        train_hours     = args.train_hours,
        eval_hours      = args.eval_hours,
        methods         = None if "all" in args.methods else args.methods,
        output_csv      = Path(args.output),
        vlm_jsonl       = Path(args.vlm_jsonl) if args.vlm_jsonl else None,
        bma_checkpoint  = Path(args.bma_checkpoint)  if args.bma_checkpoint  else None,
        emos_checkpoint = Path(args.emos_checkpoint) if args.emos_checkpoint else None,
        weights_csv     = Path(args.weights_output) if args.weights_output else None,
        forecast_root   = Path(args.forecast_root),
        vars            = args.variables,
        n_workers       = args.workers,
        max_cases       = args.max_cases,
    )


if __name__ == "__main__":
    main()
