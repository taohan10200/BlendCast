#!/usr/bin/env python3
"""
scripts/prepare_sft_from_real_forecasts.py
==========================================
Generate SFT cold-start data from real NWP forecast NC files.

Design principles:
  - Prompt contains only "observable" features: ensemble spread, per-model
    deviations from the ensemble mean, and synoptic pattern narrative
    (no ERA5 WRMSE values)
  - Optimal weights are derived offline from ERA5 RMSE minimization and
    appear only in the tool_call of the response
  - <think> reasoning references only observable ensemble diagnostics,
    never ERA5 WRMSE numbers

Data sources:
  Forecasts: /path/to/local/resource
  ERA5:      data/era5/2025/{YYYY-MM-DD}/{HH:MM:SS}-{var}-{level}.npy
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.interpolate import RegularGridInterpolator

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

from env.config import (  # noqa: E402
    VAR_META, ERA5_RMSE_VARS, ERA5_SINGLE_VARS,
    KEY_VARS, VAR_UNIT, ALL_MODELS,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─── Path constants（read centrally from configs/path_config）──────────────────────
from configs.path_config import (
    ERA5_ROOT,
    ERA5_SINGLE_ROOT,
    ERA5_CACHE_DIR,
    FORECAST_ROOT,
    LLM_SERVER_URL as NARRATIVE_API_URL,
)

# Local NPZ cache for ERA5 stat grids — avoids re-reading NAS on every call.
# Layout: {_ERA5_CACHE_ROOT}/{YYYYMMDDHH}.npz  (valid_time, not init_time)
_ERA5_CACHE_ROOT = ERA5_CACHE_DIR

# Available models at NARRATIVE_API_URL.
# Vision-capable models can receive forecast images (image_url content blocks).
# Text-only models receive the same prompt without images; pass --narrative-no-vision.
NARRATIVE_MODELS: Dict[str, Dict] = {
    "qwen3.5-397b":  {"vision": True,  "desc": "Qwen3.5 397B — recommended default"},
    "kimi-k2.5":     {"vision": True,  "desc": "Kimi K2.5 — strong vision reasoning"},
    "glm-5":         {"vision": True,  "desc": "GLM-5"},
    "minimax2.5":    {"vision": True,  "desc": "MiniMax 2.5"},
    "deepseek-v3.2": {"vision": False, "desc": "DeepSeek V3.2 — text-only, use --narrative-no-vision"},
    "intern-s1":     {"vision": False, "desc": "InternLM S1 — text-only, use --narrative-no-vision"},
    "intern-s1-pro": {"vision": False, "desc": "InternLM S1 Pro — text-only, use --narrative-no-vision"},
}
NARRATIVE_DEFAULT_MODEL = "qwen3.5-397b"




# Common statistics grid (0.5° resolution, 361×720)
STAT_LAT = np.linspace(90.0, -90.0, 361, dtype=np.float32)
STAT_LON = np.linspace(0.0, 359.5, 720, dtype=np.float32)
_LAT_W = np.cos(np.deg2rad(STAT_LAT)).clip(0.0)


# ─── ERA5 loading and downsampling ────────────────────────────────────────

ERA5_LAT = np.linspace(90.0, -90.0, 721, dtype=np.float32)
ERA5_LON = np.linspace(0.0, 360.0 - 0.25, 1440, dtype=np.float32)


def load_era5_field(valid_time: datetime, fc_var: str) -> Optional[np.ndarray]:
    """
    Load ERA5 pressure-level analysis field.
    Returns: (721, 1440) float32, or None if the file does not exist.
    """
    era5_info = ERA5_RMSE_VARS.get(fc_var)
    if era5_info is None:
        return None
    era5_var, level_str = era5_info
    date_str = valid_time.strftime("%Y-%m-%d")
    time_str = valid_time.strftime("%H:%M:%S")
    fpath = ERA5_ROOT / date_str / f"{time_str}-{era5_var}-{level_str}.npy"
    if not fpath.exists():
        return None
    return np.load(str(fpath))


def load_era5_surface_field(valid_time: datetime, fc_var: str) -> Optional[np.ndarray]:
    """
    Load ERA5 surface (single-level) analysis field (t2m/u10/v10/msl).
    Returns: (721, 1440) float32, or None if the file does not exist.
    """
    single_var = ERA5_SINGLE_VARS.get(fc_var)
    if single_var is None:
        return None
    date_str = valid_time.strftime("%Y-%m-%d")
    time_str = valid_time.strftime("%H:%M:%S")
    fpath = ERA5_SINGLE_ROOT / date_str / f"{time_str}-{single_var}.npy"
    if not fpath.exists():
        return None
    return np.load(str(fpath))


def regrid_to_stat(arr: np.ndarray, src_lat: np.ndarray, src_lon: np.ndarray) -> Optional[np.ndarray]:
    """
    Bilinear regrid to the common 0.5° statistics grid (361, 720).
    Handles:
    - lat ordering (N→S or S→N)
    - float boundary on latitude: target ±90° may slightly exceed source range
      due to float32 precision — clamped to source grid bounds
    - longitude periodicity: some models (e.g. Stormer) end at 358.59°, so
      target 359.5° would be out of range — append a 360°=0° wrap column
    """
    try:
        lat = src_lat.astype(np.float64)
        lon = src_lon.astype(np.float64)
        data = arr.astype(np.float64)

        # ── 1. lat must be strictly increasing (scipy requirement) ──────────
        if lat[0] > lat[-1]:
            lat = lat[::-1]
            data = data[::-1, :]

        # ── 2. Longitude wrap: if source max lon < target max (359.5°) ──────
        #    Append a 360° = 0° column to cover the full [0, 360) range
        tgt_lon_max = float(STAT_LON[-1])          # 359.5°
        if lon[-1] < tgt_lon_max:
            lon = np.append(lon, 360.0)
            data = np.concatenate([data, data[:, :1]], axis=1)

        # ── 3. Latitude clamp: target ±90° may slightly exceed source bounds ─
        tgt_lat = STAT_LAT[::-1].astype(np.float64)  # S→N order for interpolation
        tgt_lat = np.clip(tgt_lat, lat[0], lat[-1])   # clamp to source range

        tgt_lon = STAT_LON.astype(np.float64)

        interp = RegularGridInterpolator(
            (lat, lon), data,
            method="linear",
            bounds_error=True,   # True: remaining out-of-bounds is a real bug, raise rather than silently NaN
        )
        pts_lon, pts_lat = np.meshgrid(tgt_lon, tgt_lat)
        pts = np.stack([pts_lat.ravel(), pts_lon.ravel()], axis=1)
        out = interp(pts).reshape(361, 720).astype(np.float32)
        # Restore N→S order
        return out[::-1, :]
    except Exception as e:
        logger.debug("regrid failed: %s", e)
        return None


def regrid_era5_to_stat(arr: np.ndarray) -> np.ndarray:
    """ERA5 (721, 1440) → statistics grid (361, 720) via stride-2 subsampling."""
    # ERA5 at 0.25° → take every other point → 0.5° resolution
    return arr[::2, ::2][:361, :720].astype(np.float32)


def area_weighted_rmse(pred: np.ndarray, truth: np.ndarray) -> float:
    """Area-weighted RMSE on the (361, 720) statistics grid."""
    w = _LAT_W[:, np.newaxis]  # (361,1)
    diff2 = (pred - truth) ** 2
    mask = np.isfinite(diff2)
    if mask.sum() == 0:
        return np.nan
    return float(np.sqrt(np.sum(diff2 * w * mask) / np.sum(w * mask)))


# ─── Atmospheric field image rendering ────────────────────────────────────

# Convert statistics-grid coordinates [0, 360) → plotting coordinates [-180, 180)
_N_HALF = len(STAT_LON) // 2   # 360
_LONS_PLOT = np.concatenate([
    STAT_LON[_N_HALF:] - 360.0,   # -180 → -0.5°
    STAT_LON[:_N_HALF],            # 0 → 179.5°
])  # shape (720,)


def _roll_to_180(arr: np.ndarray) -> np.ndarray:
    """Roll statistics-grid lon=[0, 360) data to lon=[-180, 180) for Cartopy."""
    return np.roll(arr, -_N_HALF, axis=1)


# ─── Parallel render task dataclass (module-level for pickle / ProcessPoolExecutor) ─

@dataclass
class _RenderTask:
    """All data needed to render one field image. Must be pickle-compatible."""
    data: np.ndarray          # (361, 720) float32 — already on stat grid
    fpath: str                # absolute output path
    cmap: str
    vmin: float
    vmax: float
    title: str
    cb_label: str = ""
    contour_levels: Optional[np.ndarray] = None   # None = skip contours
    zero_contour: bool = False                     # draw thick zero-line
    image_key: str = ""                            # return key for image_paths dict
    sci_notation: bool = False                     # use ×10³ scientific notation on colorbar (always True for large-valued absolute fields)


def _execute_render_task(task: _RenderTask) -> Tuple[str, str]:
    """
    Module-level render worker — always called inside a spawned subprocess
    (ProcessPoolExecutor with spawn context), so plt.* global state is clean.
    Returns: (image_key, fpath) on success, ("", error_msg) on failure.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, ScalarFormatter

    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        _has_cartopy = True
    except ImportError:
        _has_cartopy = False

    data_plot = _roll_to_180(task.data)

    d_flat = data_plot[np.isfinite(data_plot)]
    g_mean = float(np.mean(d_flat))
    g_std  = float(np.std(d_flat))
    g_max  = float(np.max(d_flat))
    g_min  = float(np.min(d_flat))
    stats_text = (
        f"mean={g_mean:.1f}  std={g_std:.1f}\n"
        f"max={g_max:.1f}  min={g_min:.1f}"
    )

    try:
        if _has_cartopy:
            fig = plt.figure(figsize=(14, 6))
            ax = plt.axes(projection=ccrs.PlateCarree(central_longitude=0))
            ax.set_extent([-180, 180, -90, 90], crs=ccrs.PlateCarree())
            im = ax.pcolormesh(
                _LONS_PLOT, STAT_LAT, data_plot,
                cmap=task.cmap, vmin=task.vmin, vmax=task.vmax,
                transform=ccrs.PlateCarree(), shading="auto", rasterized=True,
            )
            if task.contour_levels is not None and len(task.contour_levels) > 0:
                ax.contour(
                    _LONS_PLOT, STAT_LAT, data_plot,
                    levels=task.contour_levels,
                    colors="k", linewidths=0.5, alpha=0.55,
                    transform=ccrs.PlateCarree(),
                )
            if task.zero_contour:
                ax.contour(
                    _LONS_PLOT, STAT_LAT, data_plot,
                    levels=[0.0],
                    colors="k", linewidths=1.2, alpha=0.85,
                    transform=ccrs.PlateCarree(),
                )
            ax.add_feature(cfeature.COASTLINE, linewidth=0.8, zorder=3)
            ax.add_feature(cfeature.BORDERS, linewidth=0.4, alpha=0.5, zorder=3)
            gl = ax.gridlines(
                crs=ccrs.PlateCarree(), draw_labels=True,
                linewidth=0.6, color="gray", alpha=0.5, linestyle="--",
            )
            gl.top_labels = False
            gl.right_labels = False
            gl.xlabel_style = {"size": 12}
            gl.ylabel_style = {"size": 12}
        else:
            fig, ax = plt.subplots(figsize=(14, 6))
            im = ax.pcolormesh(
                _LONS_PLOT, STAT_LAT, data_plot,
                cmap=task.cmap, vmin=task.vmin, vmax=task.vmax,
                shading="auto", rasterized=True,
            )
            if task.contour_levels is not None and len(task.contour_levels) > 0:
                ax.contour(
                    _LONS_PLOT, STAT_LAT, data_plot,
                    levels=task.contour_levels,
                    colors="k", linewidths=0.5, alpha=0.55,
                )
            if task.zero_contour:
                ax.contour(
                    _LONS_PLOT, STAT_LAT, data_plot,
                    levels=[0.0], colors="k", linewidths=1.2, alpha=0.85,
                )
            xt = np.arange(-180, 181, 60)
            yt = np.arange(-90, 91, 30)
            ax.set_xticks(xt)
            ax.set_yticks(yt)
            ax.set_xticklabels(
                [f"{abs(x)}E" if x >= 0 else f"{abs(x)}W" for x in xt], fontsize=12,
            )
            ax.set_yticklabels(
                [f"{abs(y)}N" if y >= 0 else f"{abs(y)}S" for y in yt], fontsize=12,
            )
            ax.grid(True, linewidth=0.6, color="gray", alpha=0.5, linestyle="--")

        cb = plt.colorbar(
            im, ax=ax, orientation="horizontal",
            pad=0.05, fraction=0.036, shrink=0.8,
        )
        cb.set_label(task.cb_label, fontsize=12)
        cb.locator = MaxNLocator(nbins=5, prune="both")
        if task.sci_notation:
            fmt = ScalarFormatter(useMathText=True)
            fmt.set_powerlimits((3, 3))   # always ×10³ notation for consistency across times
            cb.formatter = fmt
        cb.update_ticks()
        cb.ax.tick_params(labelsize=11)
        ax.set_title(task.title, fontsize=14, pad=6, fontweight="bold")
        ax.text(
            0.995, 0.03, stats_text,
            transform=ax.transAxes,
            fontsize=11, ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.80, edgecolor="gray"),
        )
        plt.tight_layout(pad=0.5)
        plt.savefig(task.fpath, dpi=100, bbox_inches="tight")
        plt.close(fig)
        return (task.image_key, task.fpath)
    except Exception as e:
        try:
            plt.close("all")
        except Exception:
            pass
        return ("", f"ERROR in {task.image_key}: {e}")


def render_var_images(
    fc_grids: Dict[str, Dict[str, np.ndarray]],
    case_img_dir: Path,
    render_vars: Optional[List[str]] = None,
    n_workers: int = 0,
) -> Dict[str, str]:
    """
    Render per-model forecast fields (0.5° statistics grid) as PNG map images.

    Four image types are produced per variable:
      {var}/{model}       Per-model absolute field (standard colormap + physical range)
      {var}/emean         Ensemble-mean absolute field
      {var}/spread        Ensemble spread std (YlOrRd, starts at 0)
      {var}/{model}_anom  Per-model deviation from ensemble mean (RdBu_r, symmetric)

    Args:
      fc_grids    : {model → {var → (361, 720)}} from build_forecast_stat_grids()
      case_img_dir: Output directory for PNGs (caller is responsible for creating it)
      render_vars : Variables to render; defaults to KEY_VARS (same set as observable prompt)
      n_workers   : Parallel worker count; 0 = auto (min(8, cpu_count)); 1 = serial

    Returns:
      {image_key → absolute path string}
      image_key format: "{var}/{model}" | "{var}/emean" | "{var}/spread" | "{var}/{model}_anom"
    """
    render_vars = render_vars or KEY_VARS
    models = sorted(fc_grids.keys())

    # ── 1. Build render task list ────────────────────────────────────────────
    tasks: List[_RenderTask] = []

    for var in render_vars:
        meta = VAR_META.get(var)
        if meta is None:
            continue

        arrays: Dict[str, np.ndarray] = {
            m: fc_grids[m][var]
            for m in models
            if var in fc_grids.get(m, {})
        }
        if not arrays:
            continue

        all_arrs = np.stack(list(arrays.values()), axis=0)  # (M, 361, 720)
        emean    = all_arrs.mean(axis=0)
        spread   = all_arrs.std(axis=0)
        spread_max  = max(float(np.nanpercentile(spread, 97)), 1e-3)
        anom_scale  = max(float(np.nanpercentile(np.abs(all_arrs - emean), 97)), 1e-3)

        vmin, vmax   = meta["vmin"], meta["vmax"]
        interval     = meta["contour_interval"]
        unit         = meta["unit"]
        name_en      = meta["full_name_en"]
        cmap_abs     = meta["cmap"]
        cmap_anom    = meta["cmap_anom"]
        sci_notation = meta.get("sci_notation", False)

        abs_levels    = np.arange(vmin, vmax + interval * 0.5, interval)
        anom_interval = max(anom_scale / 3.0, interval * 0.1)
        anom_levels   = np.arange(-anom_scale, anom_scale + anom_interval * 0.5, anom_interval)
        anom_levels   = anom_levels[anom_levels != 0.0]
        spread_levels = np.linspace(0, spread_max, 5)[1:]   # 4 isopleth lines

        # per-model absolute fields
        # for m, arr in arrays.items():
        #     tasks.append(_RenderTask(
        #         data=arr,
        #         fpath=str(case_img_dir / f"{var}_{m}.png"),
        #         cmap=cmap_abs, vmin=vmin, vmax=vmax,
        #         title=f"{name_en} — {m}", cb_label=unit,
        #         contour_levels=abs_levels, zero_contour=False,
        #         image_key=f"{var}/{m}",
        #         sci_notation=sci_notation,
        #     ))

        # ensemble mean
        tasks.append(_RenderTask(
            data=emean,
            fpath=str(case_img_dir / f"{var}_emean.png"),
            cmap=cmap_abs, vmin=vmin, vmax=vmax,
            title=f"{name_en} — Ensemble Mean", cb_label=unit,
            contour_levels=abs_levels, zero_contour=False,
            image_key=f"{var}/emean",
            sci_notation=sci_notation,
        ))

        # spread
        tasks.append(_RenderTask(
            data=spread,
            fpath=str(case_img_dir / f"{var}_spread.png"),
            cmap="YlOrRd", vmin=0.0, vmax=spread_max,
            title=f"{name_en} — Ensemble Spread (std)", cb_label=unit,
            contour_levels=spread_levels, zero_contour=False,
            image_key=f"{var}/spread",
        ))

        # per-model anomaly
        for m, arr in arrays.items():
            tasks.append(_RenderTask(
                data=arr - emean,
                fpath=str(case_img_dir / f"{var}_{m}_anom.png"),
                cmap=cmap_anom, vmin=-anom_scale, vmax=anom_scale,
                title=f"{name_en} — {m} Deviation from Ensemble Mean", cb_label=unit,
                contour_levels=anom_levels, zero_contour=True,
                image_key=f"{var}/{m}_anom",
            ))

    if not tasks:
        return {}

    if n_workers == 0:
        n_workers = min(8, os.cpu_count() or 1)

    # ── 2. Skip already-rendered files; only dispatch tasks that need work ──────
    # Pre-populate raw with existing PNGs; dispatch only missing ones.
    # Final dict is rebuilt from tasks in canonical order (variable definition
    # order, per var: abs → emean → spread → anoms) regardless of dispatch timing.
    raw: Dict[str, str] = {}
    pending: List[_RenderTask] = []
    for t in tasks:
        # import pdb
        # pdb.set_trace()
        if Path(t.fpath).exists():
            raw[t.image_key] = t.fpath   # already on disk — reuse
        else:
            pending.append(t)

    if pending:
        if n_workers <= 1 or len(pending) == 1:
            for t in pending:
                key, path = _execute_render_task(t)
                if key:
                    raw[key] = path
                else:
                    logger.debug("render worker error: %s", path)
        else:
            actual = min(n_workers, len(pending))
            with ProcessPoolExecutor(max_workers=actual) as executor:
                futs = {executor.submit(_execute_render_task, t): t for t in pending}
                for fut in as_completed(futs):
                    try:
                        key, path = fut.result()
                        if key:
                            raw[key] = path
                        else:
                            logger.debug("render worker error: %s", path)
                    except Exception as exc:
                        logger.debug("render worker exception: %s", exc)

    image_paths: Dict[str, str] = {}
    for t in tasks:
        if t.image_key in raw:
            image_paths[t.image_key] = raw[t.image_key]

    return image_paths


# ─── Optimal weight computation (directly minimise ensemble WRMSE) ──────────

def _load_era5_native_from_nas(valid_time: datetime) -> Dict[str, np.ndarray]:
    """Read ERA5 from NAS at native 0.25° resolution (721, 1440). Internal helper."""
    grids: Dict[str, np.ndarray] = {}
    for var in ERA5_RMSE_VARS:
        f = load_era5_field(valid_time, var)
        if f is not None:
            grids[var] = f.astype(np.float32)
    for var in ERA5_SINGLE_VARS:
        f = load_era5_surface_field(valid_time, var)
        if f is not None:
            grids[var] = f.astype(np.float32)
    return grids


def load_era5_stat_grids(valid_time: datetime) -> Dict[str, np.ndarray]:
    """
    Load ERA5 from NAS and downsample to the 0.5° statistics grid (361, 720).
    Returns {var → (361, 720) float32}, or empty dict if files are missing.
    """
    native = _load_era5_native_from_nas(valid_time)
    return {var: regrid_era5_to_stat(arr) for var, arr in native.items()}


def load_era5_stat_grids_cached(valid_time: datetime) -> Dict[str, np.ndarray]:
    """
    ERA5 on 0.5° stat grid — checks native-resolution NPZ cache before reading from NAS.

    Cache path: precomputed/era5/{YYYYMMDDHH}.npz  (stores native 0.25°, 721×1440)
    Falls back to NAS on cache miss, then saves native data.
    Returns {var → (361, 720) float32} after downsampling, or empty dict if unavailable.
    """
    npz_path = _ERA5_CACHE_ROOT / f"{valid_time.strftime('%Y%m%d%H')}.npz"

    # ── Cache hit: load native (721, 1440), downsample to stats grid ─────────
    if npz_path.exists():
        try:
            data = np.load(str(npz_path), allow_pickle=False)
            result = {k: regrid_era5_to_stat(data[k]) for k in data.files}
            if result:
                return result
        except Exception as e:
            logger.debug("ERA5 cache load failed %s: %s", npz_path, e)

    # ── Cache miss: read native from NAS ─────────────────────────────────────
    native_grids = _load_era5_native_from_nas(valid_time)

    # ── Write-through: persist native (721, 1440) for future reads ───────────
    if native_grids:
        try:
            _ERA5_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(str(npz_path), **native_grids)
            logger.debug("ERA5 cached: %s", npz_path)
        except Exception as e:
            logger.debug("ERA5 cache save failed: %s", e)

    return {var: regrid_era5_to_stat(arr) for var, arr in native_grids.items()}


def build_forecast_stat_grids(
    forecasts: Dict[str, "ForecastData"],
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Interpolate each model's forecast to the 0.5° statistics grid (361, 720).
    Covers all 10 optimisation variables (pressure-level + surface).
    Returns {model → {var → (361, 720)}}.
    """
    from env.forecast_cache import ForecastData  # noqa: F401

    # Sanity bounds on the global mean: values outside this range suggest a
    # unit mismatch (e.g. gpm vs m²/s², hPa vs Pa)
    _EXPECTED_MEAN: Dict[str, tuple] = {
        "z500": (45000, 60000),   # m²/s²; ~5000 would indicate gpm
        "z250": (90000, 120000),
        "t850": (220, 310),       # K
        "t500": (210, 280),
        "t2m":  (200, 330),
        "msl":  (90000, 108000),  # Pa; ~1000 would indicate hPa
        "u500": (-60, 60),        # m/s
        "v500": (-60, 60),
        "u10":  (-60, 60),
        "v10":  (-60, 60),
    }

    grids: Dict[str, Dict[str, np.ndarray]] = {}
    for model, fc in forecasts.items():
        model_grids: Dict[str, np.ndarray] = {}
        for var in KEY_VARS:
            if not fc.has(var):
                continue
            arr = fc.get(var)
            stat = regrid_to_stat(arr, fc.lat, fc.lon)
            if stat is None or not np.isfinite(stat).any():
                continue
            # Sanity-check physical value range
            if var in _EXPECTED_MEAN:
                lo, hi = _EXPECTED_MEAN[var]
                arr_mean = float(np.nanmean(stat))
                if not (lo <= arr_mean <= hi):
                    logger.warning(
                        "  [%s/%s] post-regrid mean=%.2f outside expected range [%.0f, %.0f]"
                        " — possible unit mismatch (e.g. gpm vs m2/s2, hPa vs Pa)",
                        model, var, arr_mean, lo, hi,
                    )
            model_grids[var] = stat
        if model_grids:
            grids[model] = model_grids
    return grids


def find_optimal_weights_per_var(
    forecast_stat: Dict[str, Dict[str, np.ndarray]],
    era5_stat: Dict[str, np.ndarray],
    n_restarts: int = 3,
    min_weight: float = 0.03,
) -> Dict[str, Dict[str, float]]:
    """
    Run SLSQP independently for each variable to find the ensemble weights
    that minimise the area-weighted RMSE for that variable.

    - Variables with ERA5 ground truth (pressure-level z/t/u/v + surface t2m/u10/v10/msl):
      SLSQP optimisation
    - Variables without ERA5 ground truth (missing from era5_stat): equal-weight fallback

    Returns: {var: {model: weight}} — weights per variable sum to 1 independently.
    """
    from scipy.optimize import minimize

    models = sorted(forecast_stat.keys())
    n = len(models)
    equal_w = {m: round(1.0 / n, 4) for m in models}

    if n == 0:
        return {}, {}
    if n == 1:
        return {var: {models[0]: 1.0} for var in KEY_VARS}, {}

    lat_w = _LAT_W[:, np.newaxis]
    lat_w_norm = lat_w / float(lat_w.sum()) * lat_w.shape[0]  + 1e-12

    per_var_weights: Dict[str, Dict[str, float]] = {}
    improvement_stats: Dict[str, float] = {}

    for var in KEY_VARS:
        # No ERA5 ground truth: fall back to equal weights
        if var not in era5_stat:
            per_var_weights[var] = equal_w.copy()
            continue

        e5 = era5_stat[var].astype(np.float64)

        # Optimise only over models that have forecast data for this variable
        opt_models = [m for m in models if var in forecast_stat.get(m, {})]
        if not opt_models:
            per_var_weights[var] = equal_w.copy()
            continue
        if len(opt_models) == 1:
            v = {m: 0.0 for m in models}
            v[opt_models[0]] = 1.0
            per_var_weights[var] = v
            continue

        n_opt = len(opt_models)
        fc_arrays = [forecast_stat[m][var].astype(np.float64) for m in opt_models]

        def objective(w: np.ndarray, _fc=fc_arrays, _e5=e5) -> float:
            blended = sum(w[i] * _fc[i] for i in range(len(_fc)))
            return float(np.sqrt(np.mean(lat_w_norm * (blended - _e5) ** 2)))

        # ── Pre-optimisation: equal-weight RMSE (needed for improvement stat) ─
        single_rmse = {}
        for _i, _m in enumerate(opt_models):
            _w = np.zeros(n_opt); _w[_i] = 1.0
            single_rmse[_m] = objective(_w)
        equal_rmse = objective(np.ones(n_opt) / n_opt)
        sorted_rmse = sorted(single_rmse.items(), key=lambda x: x[1])
        logger.debug(
            "  %-6s per-model WRMSE (low→high): %s  | equal-weight=%.2f",
            var,
            "  ".join(f"{m}:{r:.2f}" for m, r in sorted_rmse),
            equal_rmse,
        )

        constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
        bounds = [(0.0, 1.0)] * n_opt
        seed_offset = sum((idx + 1) * ord(ch) for idx, ch in enumerate(var)) % 1000
        rng = np.random.default_rng(42 + seed_offset)

        best_val, best_w = np.inf, np.ones(n_opt) / n_opt
        for restart in range(n_restarts):
            w0 = np.ones(n_opt) / n_opt if restart == 0 else rng.dirichlet(np.ones(n_opt))
            res = minimize(
                objective, w0,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"ftol": 1e-9, "maxiter": 300},
            )
            # success=False can be triggered when a weight hits the bound (=0), but fun is still meaningful
            if np.isfinite(res.fun) and res.fun < best_val:
                best_val = res.fun
                best_w = res.x.copy()

        # ── Post-optimisation: record improvement for all ERA5 variables ───
        improvement = (equal_rmse - best_val) / equal_rmse * 100
        improvement_stats[var] = improvement
        logger.debug(
            "  %-6s WRMSE: opt=%.2f  equal=%.2f  impr=%.2f%%  weights=%s",
            var, best_val, equal_rmse, improvement,
            {m: f"{best_w[i]:.3f}" for i, m in enumerate(opt_models)},
        )

        # Threshold out noise-level small weights and renormalise
        best_w[best_w < min_weight] = 0.0
        total = best_w.sum()
        if total < 1e-9:
            best_w = np.ones(n_opt) / n_opt
        else:
            best_w /= total

        # Map back to the full model list (models not in opt_models get weight 0)
        var_w = {m: 0.0 for m in models}
        for i, m in enumerate(opt_models):
            var_w[m] = round(float(best_w[i]), 4)
        per_var_weights[var] = var_w

    return per_var_weights, improvement_stats


# ─── Observable prompt construction ─────────────────────────────────────

def build_observable_prompt(
    models: List[str],
    init_time: datetime,
    lead_h: int,
    diag_result,          # DiagnosticResult from EnsembleDiagnostics
    summary_regions: List[str] = None,
) -> str:
    """
    Build a prompt containing only observable features.
    No ERA5 WRMSE or any future ground-truth information is included.
    """
    from env.ensemble_diagnostics import REGIONS

    summary_regions = summary_regions or ["Global", "NH", "EU", "EA"]
    valid_time = init_time + timedelta(hours=lead_h)
    n_models = len(models)

    season_map = {12: "Winter (DJF)", 1: "Winter (DJF)", 2: "Winter (DJF)",
                  3: "Spring (MAM)", 4: "Spring (MAM)", 5: "Spring (MAM)",
                  6: "Summer (JJA)", 7: "Summer (JJA)", 8: "Summer (JJA)",
                  9: "Autumn (SON)", 10: "Autumn (SON)", 11: "Autumn (SON)"}
    season = season_map[init_time.month]

    if lead_h <= 48:
        lead_phase = "Short-range"
    elif lead_h <= 120:
        lead_phase = "Medium-range"
    else:
        lead_phase = "Long-range (>5d)"

    lines = [
        "Current forecast state:",
        "",
        "=== Forecast Task ===",
        f"Init time:    {init_time.strftime('%Y-%m-%d %H:00 UTC')}  (init_time: {init_time.strftime('%Y%m%d%H')})",
        f"Lead time:    +{lead_h}h ({lead_phase})",
        f"Valid time:   {valid_time.strftime('%Y-%m-%d %H:00 UTC')}",
        f"Season:       {season}",
        f"Models:       {', '.join(models)} ({n_models} total)",
        f"Target vars:  {', '.join(KEY_VARS)}  (assign weights for ALL {len(KEY_VARS)} variables)",
        "",
    ]

    # ── Ensemble diagnostic statistics ────────────────────
    lines.append("=== Ensemble Diagnostic Statistics (observable, ERA5-free) ===")

    key_vars_order = KEY_VARS
    vars_available = [v for v in key_vars_order if v in diag_result.vars_computed]

    if n_models >= 2:
        # Multi-model: show spread + per-model deviations
        for var in vars_available:
            unit = VAR_UNIT.get(var, "")
            lines.append(f"\n[{var}]  unit: {unit}")
            lines.append(
                f"  {'Region':<10} {'Ens. Mean':>12} {'Spread (std)':>14} "
                f"  {'Model Deviations (vs. ens. mean)'}"
            )
            for reg in summary_regions:
                rs = diag_result.region_stats.get(var, {}).get(reg)
                if rs is None:
                    continue
                emean_s = f"{rs.emean_areal:+.1f}"
                spread_s = f"{rs.spread_areal:.1f}"
                dev_parts = []
                for m in sorted(rs.model_dev_areal.keys()):
                    dev = rs.model_dev_areal[m]
                    dev_parts.append(f"{m}:{dev:+.1f}")
                dev_str = "  " + "  ".join(dev_parts)
                lines.append(
                    f"  {reg:<10} {emean_s:>12}  {spread_s:>14}  {dev_str}"
                )

            # Global outlier diagnostic
            global_rs = diag_result.region_stats.get(var, {}).get("Global")
            if global_rs and global_rs.outlier_model:
                spread_mean = global_rs.spread_areal
                if spread_mean > 0:
                    rel = abs(global_rs.outlier_dev) / (spread_mean + 1e-9)
                    lines.append(
                        f"  ⚠ Outlier warning: {global_rs.outlier_model} global deviation "
                        f"{global_rs.outlier_dev:+.1f}{unit}"
                        f" ({rel:.1f}× spread)"
                    )
    else:
        # Single model: show mean only (no spread)
        lines.append("  (Only 1 model available — no ensemble spread statistics)")
        for var in vars_available:
            unit = VAR_UNIT.get(var, "")
            lines.append(f"\n[{var}]  unit: {unit}")
            for reg in summary_regions:
                rs = diag_result.region_stats.get(var, {}).get(reg)
                if rs is None:
                    continue
                lines.append(
                    f"  {reg:<10} forecast mean: {rs.emean_areal:+.1f}{unit}"
                )

    lines.append("")

    # ── Model consistency summary (multi-model only) ───────
    if n_models >= 2:
        lines.append("=== Model Consistency Summary ===")
        high_spread_vars = []
        low_spread_vars = []
        for var in vars_available:
            global_rs = diag_result.region_stats.get(var, {}).get("Global")
            if global_rs is None:
                continue
            emean = abs(global_rs.emean_areal)
            spread = global_rs.spread_areal
            if emean > 1e-3:
                rel_spread = spread / emean
                if rel_spread > 0.03:   # >3% relative spread → high disagreement
                    high_spread_vars.append(f"{var}({rel_spread:.1%})")
                elif rel_spread < 0.01:
                    low_spread_vars.append(f"{var}({rel_spread:.1%})")
        if high_spread_vars:
            lines.append(f"  High-spread variables: {', '.join(high_spread_vars)} → ensemble mean likely more robust than any single model")
        if low_spread_vars:
            lines.append(f"  Low-spread variables: {', '.join(low_spread_vars)} → models largely agree")
        lines.append("")

    # ── Current ensemble state ─────────────────────────────
    lines.append("=== Current Ensemble State ===")
    eq_w = round(1.0 / n_models, 4)
    lines.append(f"Current weights: equal (1/{n_models} = {eq_w:.4f})  Steps executed: 0/4")

    return "\n".join(lines)


# ─── Response text construction (<think> references observables; tool_call uses ERA5-derived weights) ─

def build_response(
    models: List[str],
    lead_h: int,
    per_var_weights: Dict[str, Dict[str, float]],
    synoptic_narrative: Optional[str] = None,
) -> str:
    """
    Build a <think>...</think><tool_call>...</tool_call> response.
    <think> contains the synoptic-pattern diagnostic narrative (synoptic_narrative).
    tool_call uses per_var_weights format: {var: {model: weight}}.
    """
    n = len(models)
    lead_phase = "Short-range" if lead_h <= 48 else ("Medium-range" if lead_h <= 120 else "Long-range (>5d)")

    # ── Think reasoning ───────────────────────────────────
    think_parts = [f"Lead time: +{lead_h}h ({lead_phase}), models: {', '.join(sorted(models))}"]
    think_parts.append("")

    # ── Synoptic pattern diagnosis (Approach A: programmatic feature extraction) ──
    if synoptic_narrative:
        think_parts.append(synoptic_narrative)
        think_parts.append("")

    if n == 1:
        only_model = models[0]
        think_parts.append(f"Only one model available ({only_model}); ensemble weighting not applicable. Using this model with weight = 1.0.")

    # ── Weight summary table (final bridge from reasoning to decision) ────
    think_parts.append("")
    think_parts.append("=== Ensemble Weight Summary ===")
    for var in KEY_VARS:
        vw = per_var_weights.get(var, {})
        w_str = "  ".join(f"{m}:{w:.3f}" for m, w in sorted(vw.items(), key=lambda x: -x[1]))
        think_parts.append(f"  {var:<6}: {w_str}")

    think_text = "\n".join(think_parts)

    # per_var_weights JSON
    compact_weights = {}
    for var in KEY_VARS:
        vw = per_var_weights.get(var, {})
        compact_weights[var] = {m: round(w, 4) for m, w in sorted(vw.items(), key=lambda x: -x[1])}

    weights_json = json.dumps(compact_weights, ensure_ascii=False)

    return (
        f"<think>\n{think_text}\n</think>\n"
        f"<tool_call>\n"
        f'{{\"name\": \"finalize_ensemble\", \"arguments\": {{\"per_var_weights\": {weights_json}}}}}\n'
        f"</tool_call>"
    )


# ─── VLM response construction (Qwen3.5-VL specific) ───────────────────────

def build_vl_response(
    models: List[str],
    lead_h: int,
    per_var_weights: Dict[str, Dict[str, float]],
    image_paths: Dict[str, str],
    synoptic_narrative: Optional[str] = None,
) -> str:
    """
    Build a Qwen3.5-VL-format <think>...</think><tool_call>...</tool_call> response.
    <think> contains the synoptic-pattern diagnostic narrative (synoptic_narrative).
    The tool call includes all models (including zero-weight ones), identical format to the LLM version.
    """
    n = len(models)
    lead_phase = "Short-range" if lead_h <= 48 else ("Medium-range" if lead_h <= 120 else "Long-range (>5d)")

    think_parts = [
        f"Lead time: +{lead_h}h ({lead_phase}), models: {', '.join(models)}",
        "",
    ]

    # ── Synoptic pattern diagnosis (Approach A) ────────────
    if synoptic_narrative:
        think_parts.append(synoptic_narrative)
        think_parts.append("")

    if n == 1:
        only_model = models[0]
        think_parts.append(f"Only one model available ({only_model}); ensemble weighting not applicable. Using this model with weight = 1.0.")

    # ── Weight summary table ──────────────────────────────────
    think_parts.append("")
    think_parts.append("=== Ensemble Weight Summary ===")
    for var in KEY_VARS:
        vw = per_var_weights.get(var, {})
        w_str = "  ".join(f"{m}:{w:.3f}" for m, w in sorted(vw.items(), key=lambda x: -x[1]))
        think_parts.append(f"  {var:<6}: {w_str}")

    think_text = "\n".join(think_parts)

    # Tool call: includes all models (zero-weight included), sorted by weight descending
    full_weights = {}
    for var in KEY_VARS:
        vw = per_var_weights.get(var, {})
        full_weights[var] = {m: round(w, 4) for m, w in sorted(vw.items(), key=lambda x: -x[1])}

    weights_json = json.dumps(full_weights, ensure_ascii=False)

    return (
        f"<think>\n{think_text}\n</think>\n"
        f"<tool_call>\n"
        f'{{\"name\": \"finalize_ensemble\", \"arguments\": {{\"per_var_weights\": {weights_json}}}}}\n'
        f"</tool_call>"
    )


# ─── LLM-based weight narrative generation ────────────────────────────────

_NARRATIVE_VARS: List[str] = KEY_VARS
_NARRATIVE_VARS_SET: set = set(_NARRATIVE_VARS)


def _select_narrative_images(image_paths: Dict[str, str]) -> List[Tuple[str, str]]:
    """
    Filter image_paths to narrative-relevant entries: emean, spread, and per-model
    deviation (_anom) maps for variables in _NARRATIVE_VARS.

    Order is inherited from image_paths, which render_var_images builds in
    canonical variable-definition order (z500 → t850 → … → msl, per variable:
    abs fields → emean → spread → anoms).  After filtering out the abs fields,
    the effective order is emean → spread → anoms for each variable.
    """
    return [
        (k, v) for k, v in image_paths.items()
        if k.split("/")[0] in _NARRATIVE_VARS_SET
        and (k.endswith("/emean") or k.endswith("/spread") or k.endswith("_anom"))
    ]


def _build_narrative_prompt(
    observation_text: str,
    per_var_weights: Dict[str, Dict[str, float]],
) -> str:
    """
    Append the ERA5-optimal weights and task instruction to the pre-built observation text.
    observation_text is the output of build_observable_prompt (already built by the caller).
    """
    weight_lines = ["", "=== ERA5-Optimal Ensemble Weights (the decision to explain) ==="]
    for var in KEY_VARS:
        vw = per_var_weights.get(var, {})
        if not vw:
            continue
        w_str = "  ".join(
            f"{m}:{w:.3f}" for m, w in sorted(vw.items(), key=lambda x: -x[1]) if w >= 0.01
        )
        weight_lines.append(f"  {var:<6}: {w_str}")

    weight_lines += [
        "",
        "The images attached show the ensemble mean field, spread map, and per-model deviation "
        "maps for each variable.",
        "Please write the meteorological reasoning narrative as instructed.",
    ]

    return observation_text + "\n".join(weight_lines)


def _is_readable_narrative(text: str) -> bool:
    """Return True if text looks like human-readable prose (not base64/binary garbage)."""
    if not text or len(text) < 30:
        return False
    # Must be mostly printable
    printable = sum(1 for c in text if c.isprintable() or c in "\n\t")
    if printable / len(text) < 0.92:
        return False
    # Prose should have a reasonable share of alphabetic characters (letters)
    alpha = sum(1 for c in text if c.isalpha())
    if alpha / len(text) < 0.25:
        return False
    # Prose should contain spaces (base64 typically doesn't)
    if text.count(" ") < max(5, len(text) // 20):
        return False
    return True


_NARRATIVE_SYSTEM_PROMPT = """\
You are a senior medium-range weather forecasting scientist writing expert reasoning traces \
for an AI ensemble forecasting agent.

You will receive:
  (A) Pre-computed ERA5-optimal ensemble weights per variable — the verified correct answer.
  (B) Ensemble diagnostic statistics: spread and per-model deviations from the ensemble mean, \
by variable and by region (Global / NH / EU / EA / Tropics).
  (C) Forecast field images: ensemble mean, spread map, and per-model deviation maps \
for z500, t850, t500, u500, v500, t2m, u10, v10, msl.

Your task: Write a 200–300 word meteorological reasoning narrative that reconstructs how a \
skilled forecaster would arrive at the given weights by reading the observable diagnostics — \
not the other way around.

[Reasoning direction — strictly enforced]
The narrative must flow: observable signal → forecast interpretation → weight justification.
NEVER write: "model X receives weight W, therefore its deviation map shows Y."
ALWAYS write: "model X's deviation map shows Y [describe the signal], which indicates Z \
[meteorological interpretation], justifying its weight of W."

[Meteorological knowledge to apply]
1. Spread-skill: large ensemble spread signals low predictability → distribute weights more \
evenly. Tight spread (high model agreement) → it is safer to concentrate weight on the \
apparently best member, but remain cautious.
2. Lead-time regime:
   - Short-range (≤3 days): individual model deviations matter; weight toward models with \
small, spatially coherent deviations close to the ensemble mean.
   - Medium-range (4–10 days): ensemble mean consistently outperforms any single member; \
moderate weight concentration is acceptable only for models with coherent large-scale structure.
   - Long-range (>10 days): all models lose skill; near-equal weights preserve diversity and \
reduce error.
3. Outlier treatment: a model with deviation > 1× spread should be down-weighted; a model \
with spatially coherent (structured) deviation — even if large in amplitude — may still \
contribute skill and should not be zeroed out.
4. Variable-specific reasoning: weight vectors for z500, t2m, msl, u/v wind need not agree; \
explain any notable cross-variable differences using the relevant deviation patterns.

[Style rules]
- Quote key weight values explicitly: "graphcast receives 0.35 for z500."
- Reference specific spatial signals: name the region and describe the pattern \
(e.g., "a coherent positive anomaly over the North Pacific storm track").
- Cite statistics when helpful: spread magnitude, deviation size relative to spread.
- Write in plain paragraphs — no bullet lists, no headers.
- Do NOT mention ERA5, RMSE, verification scores, or any ground-truth metric.
- Reason only from the images and ensemble statistics provided.
- Be direct and quantitative; do not hedge about whether the weights are correct.
"""


def generate_weight_narrative_via_llm(
    models: List[str],
    lead_h: int,
    init_time: datetime,
    per_var_weights: Dict[str, Dict[str, float]],
    observation_text: str,
    image_paths: Dict[str, str],
    api_base_url: str = NARRATIVE_API_URL,
    api_key: str = "EMPTY",
    llm_model: str = NARRATIVE_DEFAULT_MODEL,
    max_tokens: int = 100000,
    timeout: float = 1200.0,
    use_vision: bool = True,
) -> Optional[str]:
    """
    Call an LLM (OpenAI-compatible API) with optimal weights + ensemble
    statistics + (optionally) forecast images, and return a meteorological
    narrative explaining why those weights are justified from observable evidence.

    Models available at NARRATIVE_API_URL (http://localhost:18080/v1):
      Vision-capable : qwen3.5-397b, kimi-k2.5, glm-5, minimax2.5
      Text-only      : deepseek-v3.2, intern-s1, intern-s1-pro
                       → pass use_vision=False for text-only models

    Returns the narrative string, or None on failure.
    """
    import time as _time

    try:
        from openai import OpenAI as _OpenAI
    except ImportError:
        logger.error("narrative LLM: 'openai' package required — pip install openai")
        return None

    # ── 1. Select images ────────────────────────────────────────────────────
    selected_imgs = _select_narrative_images(image_paths) if use_vision else []
    if use_vision and not selected_imgs:
        logger.debug("generate_weight_narrative: no images available, falling back to text-only")

    # ── 2. Build vision content blocks (base64) ──────────────────────────────
    # The proxy (llm_server.py on intranet) must have Message.content typed as
    # str | list — once that fix is applied, base64 data-URIs work end-to-end.
    # http://127.0.0.1 URLs are NOT usable here: the intranet model server
    # would try to fetch them from its own localhost, not this machine.
    vision_content = []
    if use_vision and selected_imgs:
        import base64
        import io as _io
        from PIL import Image as _PIL_Image

        for img_key, img_path in selected_imgs:
            if not os.path.isfile(img_path):
                logger.debug("narrative: image not found, skipping: %s", img_path)
                continue
            try:
                img = _PIL_Image.open(img_path).convert("RGB")
                # Resize to 480 px wide and encode as JPEG q=75 to keep each image ~40-60 KB
                # (vs ~200 KB PNG), so 8 images ≈ 500 KB base64 payload total.
                if img.width > 480:
                    img = img.resize((480, int(img.height * 480 / img.width)), _PIL_Image.LANCZOS)
                buf = _io.BytesIO()
                img.save(buf, format="JPEG", quality=75, optimize=True)
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                vision_content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                })
                vision_content.append({"type": "text", "text": f"[Image: {img_key.replace('/', ' — ')}]"})
            except Exception as e:
                logger.debug("narrative: could not encode image %s: %s", img_path, e)

    text_prompt = _build_narrative_prompt(
        observation_text=observation_text,
        per_var_weights=per_var_weights,
    )

    # ── 4. Call API (exponential-backoff retry); shut down HTTP server after ─
    client = _OpenAI(
        api_key=api_key,
        base_url=api_base_url.rstrip("/"),
        timeout=timeout,
        max_retries=0,
    )

    MAX_RETRIES = 5
    BACKOFF = [0, 5, 10, 15, 20]
    # Whether to try multimodal (array) content format on next attempt
    _try_vision = bool(vision_content)
    _skip_next_wait = False  # set True after instant fallback to avoid unnecessary backoff

    for attempt in range(1, MAX_RETRIES + 1):
        wait = BACKOFF[attempt - 1]
        if wait and not _skip_next_wait:
            logger.info("narrative LLM: waiting %ds before attempt %d/%d…", wait, attempt, MAX_RETRIES)
            _time.sleep(wait)
        _skip_next_wait = False

        # Build user content: multimodal list when vision is active, plain string otherwise.
        # Proxy rejects array format if Message.content is typed as str — fallback handles this.
        if _try_vision:
            user_content = vision_content + [{"type": "text", "text": text_prompt}]
        else:
            user_content = text_prompt

        messages = [
            {"role": "system", "content": _NARRATIVE_SYSTEM_PROMPT},
            {"role": "user",   "content": user_content},
        ]
        _payload_kb = len(json.dumps(messages, ensure_ascii=False)) / 1024
        logger.debug("narrative LLM payload: %.0f KB, model=%s, vision=%s",
                     _payload_kb, llm_model, _try_vision)

        temperature = 0.3 + 0.1 * (attempt - 1)  # 0.3 → 0.7 across retries
        try:
            resp = client.chat.completions.create(
                model=llm_model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            raw = resp.choices[0].message.content.strip()

            if "</think>" in raw:
                narrative = raw.split("</think>", 1)[1].strip()
            elif raw.startswith("<think>"):
                logger.warning(
                    "narrative LLM attempt %d/%d: hit max_tokens inside <think>; retrying",
                    attempt, MAX_RETRIES,
                )
                continue
            else:
                narrative = raw

            if not narrative:
                logger.warning(
                    "narrative LLM attempt %d/%d: empty answer; retrying",
                    attempt, MAX_RETRIES,
                )
                continue

            if not _is_readable_narrative(narrative):
                logger.warning(
                    "narrative LLM attempt %d/%d: garbage response "
                    "(alpha=%.2f spaces=%d len=%d); retrying",
                    attempt, MAX_RETRIES,
                    sum(c.isalpha() for c in narrative) / max(len(narrative), 1),
                    narrative.count(" "), len(narrative),
                )
                continue

            if attempt > 1:
                logger.info("narrative LLM ok on attempt %d/%d (%d chars)", attempt, MAX_RETRIES, len(narrative))
            else:
                logger.debug("narrative generated (%d chars)", len(narrative))
            return narrative

        except Exception as e:
            err_str = str(e)
            # Proxy rejected multimodal array format (422 "Input should be a valid string").
            # Fall back to text-only for subsequent attempts instead of giving up.
            if _try_vision and ("422" in err_str or "string_type" in err_str or
                                "valid string" in err_str.lower()):
                logger.warning(
                    "narrative LLM: proxy rejected multimodal content (422); "
                    "falling back to text-only for remaining attempts"
                )
                _try_vision = False
                _skip_next_wait = True
                continue
            logger.warning("narrative LLM attempt %d/%d failed: %s: %s",
                           attempt, MAX_RETRIES, type(e).__name__, e)
            if attempt == MAX_RETRIES:
                return None

    logger.warning("narrative LLM gave no final answer after %d attempts; skipping", MAX_RETRIES)
    return None


# ─── Main pipeline ────────────────────────────────────────────────────────
def build_system_prompt() -> str:
    """Return the system prompt identical to SYSTEM_PROMPT in agents/planner.py."""
    from agents.planner import SYSTEM_PROMPT
    return SYSTEM_PROMPT


def main():
    parser = argparse.ArgumentParser(description="Generate SFT data from real NWP forecasts")
    parser.add_argument(
        "--forecast-root", default=str(FORECAST_ROOT),
        help="Root directory containing forecast NC files",
    )
    parser.add_argument(
        "--output", default=str(_REPO_ROOT / "data/sft_real_forecasts.jsonl"),
        help="Output JSONL file path",
    )
    parser.add_argument(
        "--lead-times", nargs="+", type=int,
        default=[i for i in range(6, 240, 6)],
        help="List of forecast lead times to process (hours)",
    )
    parser.add_argument(
        "--models", nargs="+", default=None,
        metavar="MODEL",
        help=f"Model(s) to use (default: {' '.join(ALL_MODELS)}). "
             "The actually available models at each init_time are determined by load results; "
             "models missing for a given time step are silently skipped.",
    )
    parser.add_argument(
        "--min-models", type=int, default=1,
        help="Minimum number of participating models (default 1; single-model cases produce format examples)",
    )
    parser.add_argument(
        "--min-weight", type=float, default=0.03,
        help="Threshold below which small weights are zeroed after SLSQP optimisation (default 0.03)",
    )
    parser.add_argument(
        "--opt-restarts", type=int, default=3,
        help="Number of random restarts for SLSQP optimisation (default 3; more restarts avoid local optima)",
    )
    parser.add_argument(
        "--max-samples", type=int, default=500,
        help="Maximum number of output samples",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print statistics only; do not write any files",
    )
    parser.add_argument(
        "--multimodal", action="store_true",
        help="Generate multimodal SFT data: render ensemble spread/deviation maps, save PNGs, include image paths in messages",
    )
    parser.add_argument(
        "--image-dir", default=str(_REPO_ROOT / "data/sft_images"),
        help="(--multimodal mode) Directory for PNG image output",
    )
    parser.add_argument(
        "--vl-output", default=str(_REPO_ROOT / "data/sft_real_forecasts_vl.jsonl"),
        help="(--multimodal mode) Qwen3.5-VL-format output JSONL path",
    )
    parser.add_argument(
        "--render-workers", type=int, default=0,
        help="(--multimodal mode) Parallel workers for image rendering; 0=auto (min(8, cpu_count)), 1=serial (default 0)",
    )
    parser.add_argument(
        "--mode", choices=["images", "text", "both"], default="both",
        help=(
            "images=render images to --image-dir only (skip ERA5/text; supports resume); "
            "text=generate text only (use images already in --image-dir, skip re-rendering); "
            "both=full pipeline, equivalent to original --multimodal behaviour (default)"
        ),
    )
    # ── Narrative LLM options ─────────────────────────────────────────────
    _model_list = "  |  ".join(
        f"{m} ({v['desc']})" for m, v in NARRATIVE_MODELS.items()
    )
    parser.add_argument(
        "--narrative-llm-url", default=NARRATIVE_API_URL,
        metavar="URL",
        help=(
            f"OpenAI-compatible API base URL for narrative generation "
            f"(default: {NARRATIVE_API_URL}). "
            "Set to empty string to disable narrative generation."
        ),
    )
    parser.add_argument(
        "--narrative-llm-key", default=None,
        metavar="KEY",
        help="API key for the narrative LLM (default: env var NARRATIVE_LLM_API_KEY, or 'EMPTY')",
    )
    parser.add_argument(
        "--narrative-llm-model",
        default=NARRATIVE_DEFAULT_MODEL,
        metavar="MODEL",
        help=(
            f"Model name for narrative generation (default: {NARRATIVE_DEFAULT_MODEL}). "
            f"Available: {_model_list}"
        ),
    )
    parser.add_argument(
        "--narrative-no-vision", action="store_true",
        help=(
            "Disable image input for narrative LLM (text-only mode). "
            "Required for: deepseek-v3.2, intern-s1, intern-s1-pro."
        ),
    )
    parser.add_argument(
        "--narrative-max-tokens", type=int, default=4096,
        help="Max tokens for narrative generation (default: 4096)",
    )
    parser.add_argument(
        "--init-start", default=None, metavar="YYYYMMDDHH",
        help="Keep only init_times >= this value (inclusive), e.g. 2025060100",
    )
    parser.add_argument(
        "--init-end", default=None, metavar="YYYYMMDDHH",
        help="Keep only init_times <= this value (inclusive), e.g. 2025083118",
    )
    parser.add_argument(
        "--no-resume", action="store_true",
        help="Overwrite output JSONL from scratch instead of appending to existing records",
    )
    args = parser.parse_args()

    from env.forecast_cache import ForecastCache
    from env.ensemble_diagnostics import EnsembleDiagnostics

    # images/text modes force use of image_dir; both mode follows --multimodal flag
    use_images = args.multimodal or args.mode in ("images", "text")
    image_dir = Path(args.image_dir) if use_images else None
    # images mode does not write text JSONL; text/both(multimodal) writes VL JSONL
    use_vl_output = use_images and args.mode != "images"
    vl_output_path = Path(args.vl_output) if use_vl_output else None
    if image_dir:
        image_dir.mkdir(parents=True, exist_ok=True)
        if args.mode == "images":
            logger.info("images mode: rendering images only → %s", image_dir)
        elif args.mode == "text":
            logger.info("text mode: scanning existing images @ %s, generating text only", image_dir)
        else:
            logger.info("multimodal mode: images will be saved to %s", image_dir)
    if vl_output_path:
        vl_output_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info("VLM JSONL output: %s", vl_output_path)

    # ── Narrative LLM setup ──────────────────────────────────────────────
    narrative_api_url: Optional[str] = args.narrative_llm_url or os.environ.get("NARRATIVE_LLM_URL") or None
    # treat empty string as "disabled"
    if narrative_api_url == "":
        narrative_api_url = None
    narrative_api_key: str = (
        args.narrative_llm_key
        or os.environ.get("NARRATIVE_LLM_API_KEY", "EMPTY")
    )
    narrative_model: str = args.narrative_llm_model
    narrative_use_vision: bool = not args.narrative_no_vision
    # auto-disable vision for known text-only models
    if narrative_model in NARRATIVE_MODELS and not NARRATIVE_MODELS[narrative_model]["vision"]:
        narrative_use_vision = False
    use_narrative_llm = narrative_api_url is not None
    if use_narrative_llm:
        logger.info(
            "Narrative LLM: %s @ %s  vision=%s  max_tokens=%d",
            narrative_model, narrative_api_url, narrative_use_vision, args.narrative_max_tokens,
        )
    else:
        logger.info(
            "Narrative LLM not configured — <think> will contain weight summary only. "
            "Pass --narrative-llm-url to enable (or set NARRATIVE_LLM_URL)."
        )

    # ── File log handler ─────────────────────────────────────────────────────
    _log_dir = _REPO_ROOT / "logs"
    _log_dir.mkdir(parents=True, exist_ok=True)
    _log_filename = _log_dir / f"sft_data_{time.strftime('%Y%m%d_%H%M%S')}.log"
    _file_handler = logging.FileHandler(str(_log_filename), mode="w", encoding="utf-8")
    _file_handler.setLevel(logging.INFO)
    _file_handler.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    ))
    logger.addHandler(_file_handler)
    logger.info("Log file: %s", _log_filename)

    forecast_root = Path(args.forecast_root)
    if not forecast_root.exists():
        logger.error("forecast_root does not exist: %s", forecast_root)
        sys.exit(1)

    cache = ForecastCache(
        outputs_root=forecast_root,
    )
    diag_engine = EnsembleDiagnostics()

    # Determine model list: CLI-specified > module-level ALL_MODELS
    # Filter out models absent from the cache entirely (avoid pointless iteration)
    requested_models: List[str] = args.models if args.models else ALL_MODELS
    active_models: List[str] = [m for m in requested_models if m in cache.models]
    ignored = [m for m in requested_models if m not in cache.models]
    if ignored:
        logger.warning("The following models were not found in forecast_root and will be ignored: %s", ignored)
    logger.info("Active model list (%d models): %s", len(active_models), active_models)

    # Discover all available init_times (scan within active_models only)
    all_init_times = set()
    for model in active_models:
        for it in cache.get_available_init_times(model):
            all_init_times.add(it)
    all_init_times = sorted(all_init_times)

    if args.init_start or args.init_end:
        t_start = datetime.strptime(args.init_start, "%Y%m%d%H") if args.init_start else None
        t_end   = datetime.strptime(args.init_end,   "%Y%m%d%H") if args.init_end   else None
        before  = len(all_init_times)
        all_init_times = [
            t for t in all_init_times
            if (t_start is None or t >= t_start) and (t_end is None or t <= t_end)
        ]
        logger.info(
            "Time filter [%s, %s]: %d → %d init_times",
            args.init_start or "-∞", args.init_end or "+∞",
            before, len(all_init_times),
        )

    logger.info("Found %d init_times", len(all_init_times))

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Resume: pre-load existing records ────────────────────────────────────
    # Key: (init_time_str, lead_h)  →  n_models recorded in that sample.
    # A sample is skipped if its key exists here AND the model count hasn't changed.
    def _has_good_think(record: dict) -> bool:
        """Return True if the assistant message contains a non-trivial <think> narrative.

        A sample is considered 'bad' (needs re-generation) when the LLM narrative call
        failed and only the bare weight-summary skeleton was written into <think>.
        We detect this by checking that the text between <think> and the weight-summary
        marker is long enough to contain real meteorological prose.
        """
        import re as _re
        msgs = record.get("messages", [])
        asst = next((m for m in msgs if m.get("role") == "assistant"), None)
        if asst is None:
            return False
        content = asst.get("content", "")
        if isinstance(content, list):
            # VL format: list of dicts with "type"/"text"
            content = " ".join(
                c.get("text", "") if isinstance(c, dict) else str(c)
                for c in content
            )
        # Extract text inside <think>…</think>
        m = _re.search(r"<think>(.*?)</think>", content, _re.DOTALL)
        if not m:
            return False
        think_body = m.group(1)
        # Split off the weight-summary section; the narrative lives before it
        narrative_part = think_body.split("=== Ensemble Weight Summary ===")[0]
        # Remove the first line (lead-time / models header) and blank lines
        lines = [l for l in narrative_part.splitlines() if l.strip()][1:]
        narrative_text = " ".join(lines).strip()
        return _is_readable_narrative(narrative_text)

    def _load_done_keys(path: Path) -> Dict[Tuple[str, int], int]:
        """Load (init_time, lead_h) → n_models for records that have good think content.

        Records whose <think> block lacks a LLM-generated narrative are excluded so
        that the resume loop re-generates them instead of skipping them.
        Prints a grouped summary of any remaining bad records (should be empty after compact).
        """
        keys: Dict[Tuple[str, int], int] = {}
        bad_by_init: Dict[str, list] = {}
        if not path.exists():
            return keys
        with open(path, encoding="utf-8") as _rf:
            for _line in _rf:
                _line = _line.strip()
                if not _line:
                    continue
                try:
                    _rec  = json.loads(_line)
                    _meta = _rec.get("meta", {})
                    _it   = _meta.get("init_time", "")
                    _lh   = int(_meta.get("lead_h", 0))
                    _nm   = len(_meta.get("models", []))
                    if _it and _lh and _nm:
                        if _has_good_think(_rec):
                            keys[(_it, _lh)] = _nm
                        else:
                            bad_by_init.setdefault(_it, []).append(_lh)
                except Exception:
                    pass
        if bad_by_init:
            n_bad = sum(len(v) for v in bad_by_init.values())
            logger.info(
                "[resume] %s: %d record(s) still missing narrative after compact — will re-generate:",
                path.name, n_bad,
            )
            for _it in sorted(bad_by_init):
                _leads = sorted(set(bad_by_init[_it]))
                logger.info("  %s  leads=%s", _it, _leads)
        return keys

    _resume = not args.no_resume and not args.dry_run
    done_keys:    Dict[Tuple[str, int], int] = {}
    done_keys_vl: Dict[Tuple[str, int], int] = {}
    def _compact_file(path: Path) -> int:
        """Rewrite *path* keeping only records with good think content.

        Returns the number of bad records that were removed.  The file is
        left unchanged if it does not exist or if nothing needs to be removed.
        Prints a grouped summary of all bad (init_time, lead_h) pairs.
        """
        if not path.exists():
            return 0
        good: list = []
        bad_count = 0
        seen_keys: set = set()
        # init_time_str -> sorted list of bad lead_h
        bad_by_init: Dict[str, list] = {}
        with open(path, encoding="utf-8") as _f:
            for _line in _f:
                _line = _line.strip()
                if not _line:
                    continue
                try:
                    _rec = json.loads(_line)
                except Exception:
                    continue
                _meta = _rec.get("meta", {})
                _it   = _meta.get("init_time", "")
                _lh   = int(_meta.get("lead_h", 0))
                _key  = (_it, _lh)
                if _has_good_think(_rec):
                    if _key not in seen_keys:
                        good.append(_line)
                        seen_keys.add(_key)
                    # else: duplicate good record — skip silently
                else:
                    bad_count += 1
                    if _it:
                        bad_by_init.setdefault(_it, []).append(_lh)
        if bad_count == 0:
            return 0
        # Atomically replace with compacted version
        tmp = path.with_suffix(".tmp_compact")
        with open(tmp, "w", encoding="utf-8") as _f:
            for _line in good:
                _f.write(_line + "\n")
        tmp.replace(path)
        logger.info(
            "[resume] compacted %s: removed %d bad record(s) (no narrative), kept %d",
            path.name, bad_count, len(good),
        )
        # Print grouped summary sorted by init_time
        logger.info("[resume] bad init_times in %s (%d unique):", path.name, len(bad_by_init))
        for _it in sorted(bad_by_init):
            _leads = sorted(set(bad_by_init[_it]))
            logger.info("  %s  leads=%s", _it, _leads)
        return bad_count

    if _resume:
        # Compact files first: remove records with missing narrative so they
        # will be re-generated rather than skipped.
        if not args.dry_run:
            if vl_output_path:
                # When VL output is present, compact only the VL file — it is the
                # authoritative source for resume; the text file is a by-product.
                _compact_file(vl_output_path)
            else:
                _compact_file(output_path)
        # When VL output is present use it exclusively for resume tracking.
        # done_keys (text file) is intentionally left empty so it never blocks
        # the skip check; the text file is still opened in append mode below.
        if vl_output_path:
            done_keys_vl = _load_done_keys(vl_output_path)
            if done_keys_vl:
                logger.info("[resume] %d existing VL records in %s (text file not used for resume)",
                            len(done_keys_vl), vl_output_path)
        else:
            done_keys = _load_done_keys(output_path)
            if done_keys:
                logger.info("[resume] %d existing text records in %s", len(done_keys), output_path)
    # File open mode: append when resuming and the file already has content.
    # For the text file: use done_keys_vl as proxy when VL is the resume source,
    # so we don't accidentally overwrite existing text records.
    _fout_mode = "a" if (_resume and (done_keys or done_keys_vl)) else "w"
    _fvl_mode  = "a" if (_resume and done_keys_vl)                 else "w"

    count = 0
    skipped_no_era5 = 0
    skipped_no_fc = 0
    skipped_resumed = 0

    readable_path = output_path.with_suffix(".readable.txt")
    vl_readable_path = vl_output_path.with_suffix(".readable.txt") if vl_output_path else None
    VL_READABLE_MAX = 50
    system_prompt = build_system_prompt()

    # ── Pipeline: overlap LLM inference with next-sample preparation ─────────
    # While the remote LLM generates a narrative for sample N (network-bound,
    # ~60-120s), the main thread prepares sample N+1 (CPU/IO, ~30-60s).
    # A single-worker ThreadPoolExecutor serialises LLM calls so the remote
    # server never receives concurrent requests from this process.
    from concurrent.futures import ThreadPoolExecutor
    from concurrent.futures import Future as _Future

    def _flush_pending(pending: Optional[dict], fut: Optional[_Future]) -> None:
        """Wait for narrative future, build records, write to all output files, log."""
        nonlocal count
        if pending is None:
            return
        narrative: Optional[str] = None
        if fut is not None:
            try:
                narrative = fut.result()  # blocks until LLM done (or raises)
            except Exception as _e:
                logger.warning("narrative future error: %s: %s", type(_e).__name__, _e)

        # Narrative is required: skip this sample if LLM failed so it will be
        # retried in a future run rather than saved as a record without <think> text.
        if use_narrative_llm and narrative is None:
            p = pending
            logger.warning(
                "── SKIP (no narrative)  %s +%dh  %.0fs — will retry next run",
                p["init_time"].strftime("%Y%m%d%H"), p["lead_h"],
                time.time() - p["t0"],
            )
            return

        p = pending
        response = build_response(
            models=p["model_list"], lead_h=p["lead_h"],
            per_var_weights=p["optimal_per_var"], synoptic_narrative=narrative,
        )
        meta_base = {
            "init_time":   p["init_time"].strftime("%Y%m%d%H"),
            "lead_h":      p["lead_h"],
            "valid_time":  p["valid_time"].strftime("%Y%m%d%H"),
            "models":      p["model_list"],
            "per_var_weights": p["optimal_per_var"],
            "era5_vars":   p["era5_vars"],
        }
        record = {
            "messages": [
                {"role": "system",    "content": system_prompt},
                {"role": "user",      "content": p["observation"]},
                {"role": "assistant", "content": response},
            ],
            "meta": meta_base,
        }

        vl_record = None
        if image_dir and p["image_paths"]:
            vl_response = build_vl_response(
                models=p["model_list"], lead_h=p["lead_h"],
                per_var_weights=p["optimal_per_var"], image_paths=p["image_paths"],
                synoptic_narrative=narrative,
            )
            user_content_vl = []
            for _img_key, img_path in p["image_paths"].items():
                user_content_vl.append({"type": "image", "image": f"file://{img_path}"})
            user_content_vl.append({"type": "text", "text": p["observation"]})
            vl_record = {
                "messages": [
                    {"role": "system",    "content": system_prompt},
                    {"role": "user",      "content": user_content_vl},
                    {"role": "assistant", "content": vl_response},
                ],
                "image_paths": p["image_paths"],
                "meta": {**meta_base, "n_images": len(p["image_paths"])},
            }

        if not args.dry_run:
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            fout.flush()
            if vl_record is not None:
                fvl.write(json.dumps(vl_record, ensure_ascii=False) + "\n")
                fvl.flush()
                if count < VL_READABLE_MAX:
                    fvl_read.write(f"{'='*70}\n")
                    fvl_read.write(f"# Sample {count+1:03d}  {p['init_time'].strftime('%Y%m%d%H')} +{p['lead_h']}h\n")
                    fvl_read.write(f"{'='*70}\n")
                    fvl_read.write(json.dumps(vl_record, ensure_ascii=False, indent=2))
                    fvl_read.write("\n\n")
                    fvl_read.flush()
            fread.write(f"{'='*70}\n")
            fread.write(f"Sample #{count+1:03d}  {p['init_time'].strftime('%Y%m%d%H')} +{p['lead_h']}h\n")
            fread.write(f"Models: {p['model_list']}  z500 weights: {p['optimal_per_var'].get('z500', {})}\n")
            fread.write(f"{'='*70}\n")
            fread.write(f"[USER]\n{p['observation']}\n\n")
            fread.write(f"[ASSISTANT]\n{response}\n\n")
            fread.flush()

        _narr_tag = f"  narrative={len(narrative)}c" if narrative else ""
        logger.info(
            "── Sample %3d/%-3d  %s +%dh  %d models%s  %.0fs",
            count + 1, args.max_samples,
            p["init_time"].strftime("%Y%m%d%H"), p["lead_h"],
            len(p["model_list"]), _narr_tag,
            time.time() - p["t0"],
        )
        for _var in KEY_VARS:
            _vw = p["optimal_per_var"].get(_var, {})
            _top = sorted(((m, w) for m, w in _vw.items()), key=lambda x: -x[1])
            _w_str = "  ".join(f"{m}={w:.2f}" for m, w in _top)
            _impr = f"  Δ={p['wrmse_impr'][_var]:+.1f}%" if _var in p["wrmse_impr"] else ""
            logger.info("   %-5s  %s%s", _var, _w_str or "—", _impr)

        count += 1

    # ─────────────────────────────────────────────────────────────────────────

    vl_fout_cm = (
        open(vl_output_path, _fvl_mode, encoding="utf-8")
        if (not args.dry_run and vl_output_path)
        else open("/dev/null", "w")
    )
    vl_fread_cm = (
        open(vl_readable_path, "w", encoding="utf-8")
        if (not args.dry_run and vl_readable_path)
        else open("/dev/null", "w")
    )

    with open(output_path, _fout_mode, encoding="utf-8") if not args.dry_run else open("/dev/null", "w") as fout, \
         open(readable_path, "w", encoding="utf-8") if not args.dry_run else open("/dev/null", "w") as fread, \
         vl_fout_cm as fvl, \
         vl_fread_cm as fvl_read, \
         ThreadPoolExecutor(max_workers=1) as llm_pool:

        _pending: Optional[dict] = None        # last fully-prepared sample not yet written
        _pending_future: Optional[_Future] = None  # its narrative LLM future

        for init_time in all_init_times:
            if count >= args.max_samples:
                break

            for lead_h in args.lead_times:
                t0 = time.time()
                if count >= args.max_samples:
                    break

                valid_time = init_time + timedelta(hours=lead_h)

                # ── Resume: skip if this (init_time, lead_h) is already in the output
                #    with the same number of models that are available now.
                #    Uses cache index only (no NC loading) for the model count check.
                if done_keys or done_keys_vl:
                    _key = (init_time.strftime("%Y%m%d%H"), lead_h)
                    if _key in done_keys or _key in done_keys_vl:
                        _n_avail = sum(
                            1 for m in active_models
                            if lead_h in cache.get_lead_times(m, init_time)
                        )
                        # only tracked output files participate in this check:
                        # - done_keys is emptyDescriptionthis run does not generate a text file, so text completion is not required
                        # - done_keys_vl is emptysame logic
                        # this prevents VL-only resumes from regenerating every time just because the text file is missing
                        # Use >= so that a record generated with more models than are
                        # currently available is still considered complete (avoids
                        # re-generation when a model is temporarily absent from cache).
                        _text_ok = (not done_keys) or (done_keys.get(_key, 0) >= _n_avail)
                        _vl_ok   = (vl_output_path is None) or (not done_keys_vl) or (done_keys_vl.get(_key, 0) >= _n_avail)
                        if _text_ok and _vl_ok:
                            skipped_resumed += 1
                            count += 1
                            continue

                # load all model NC files in parallel; on NAS this can reduce ~15s serial I/O to ~3s
                forecasts = cache.load_all_models(init_time, lead_h, n_workers=len(active_models))

                if len(forecasts) < args.min_models:
                    skipped_no_fc += 1
                    continue

                model_list = [m for m in active_models if m in forecasts]

                # ── images mode: render images (NC must be loaded at this point) ──
                if args.mode == "images":
                    assert image_dir is not None
                    case_key = f"{init_time.strftime('%Y%m%d%H')}_{lead_h:03d}"
                    case_img_dir = image_dir / case_key
                    case_img_dir.mkdir(parents=True, exist_ok=True)
                    fc_grids_img = build_forecast_stat_grids(forecasts)
                    try:
                        render_var_images(
                            fc_grids=fc_grids_img,
                            case_img_dir=case_img_dir,
                            render_vars=KEY_VARS,
                            n_workers=args.render_workers,
                        )
                    except Exception as e:
                        logger.warning("image render failed %s +%dh: %s", init_time.strftime("%Y%m%d%H"), lead_h, e)
                    count += 1
                    logger.info("── Image  %3d  %s +%dh  rendered  %.0fs", count, init_time.strftime("%Y%m%d%H"), lead_h, time.time() - t0)
                    continue

                # Compute ensemble diagnostics (observable features)
                try:
                    diag_result = diag_engine.compute(forecasts, lead_h=lead_h)
                except Exception as e:
                    logger.warning("ensemble diagnostics failed %s +%dh: %s", init_time, lead_h, e)
                    continue

                # Load ERA5 ground truth (offline annotation — does not enter the prompt)
                era5_grids = load_era5_stat_grids_cached(valid_time)
                if not era5_grids and len(forecasts) > 1:
                    skipped_no_era5 += 1
                    logger.debug("no ERA5 @ %s, skipping", valid_time)
                    continue

                # Find per-variable optimal ensemble weights
                fc_grids = build_forecast_stat_grids(forecasts)
                optimal_per_var, _wrmse_impr = find_optimal_weights_per_var(
                    fc_grids, era5_grids,
                    n_restarts=args.opt_restarts,
                    min_weight=args.min_weight,
                )

                # ── Render images ────────────────────────────────────────────
                image_paths: Dict[str, str] = {}
                if image_dir:
                    case_key = f"{init_time.strftime('%Y%m%d%H')}_{lead_h:03d}"
                    case_img_dir = image_dir / case_key
                    case_img_dir.mkdir(parents=True, exist_ok=True)
                    try:
                        image_paths = render_var_images(
                            fc_grids=fc_grids,
                            case_img_dir=case_img_dir,
                            render_vars=KEY_VARS,
                            n_workers=args.render_workers,
                        )
                    except Exception as e:
                        logger.warning("image render failed %s +%dh: %s", init_time, lead_h, e)
                # import pdb
                # pdb.set_trace()
                # ── Build observation prompt ──────────────────────────────────
                observation = build_observable_prompt(
                    models=model_list,
                    init_time=init_time,
                    lead_h=lead_h,
                    diag_result=diag_result,
                )

                # ── Submit narrative LLM call for THIS sample (non-blocking) ──
                # LLM(N) runs in the background while the main thread flushes
                # sample N-1 and then prepares sample N+1.
                _cur_future: Optional[_Future] = None
                if use_narrative_llm:
                    _cur_future = llm_pool.submit(
                        generate_weight_narrative_via_llm,
                        models=model_list,
                        lead_h=lead_h,
                        init_time=init_time,
                        per_var_weights=optimal_per_var,
                        observation_text=observation,
                        image_paths=image_paths,
                        api_base_url=narrative_api_url,
                        api_key=narrative_api_key,
                        llm_model=narrative_model,
                        max_tokens=args.narrative_max_tokens,
                        use_vision=narrative_use_vision,
                    )

                # ── Flush PREVIOUS sample now ────────────────────────────────
                # By the time we reach here for sample N+1, sample N's LLM
                # has had at least T_prep seconds to run in the background.
                _flush_pending(_pending, _pending_future)

                # Store current sample as the next pending
                _pending = {
                    "init_time":      init_time,
                    "lead_h":         lead_h,
                    "valid_time":     valid_time,
                    "model_list":     model_list,
                    "optimal_per_var": optimal_per_var,
                    "wrmse_impr":     _wrmse_impr,
                    "era5_vars":      list(era5_grids.keys()),
                    "observation":    observation,
                    "image_paths":    image_paths,
                    "t0":             t0,
                }
                _pending_future = _cur_future

        # ── Flush the final pending sample ───────────────────────────────────
        if _pending is not None and count < args.max_samples:
            _flush_pending(_pending, _pending_future)

    logger.info("=" * 60)
    logger.info("Done: %d samples → %s", count, output_path)
    if vl_output_path and not args.dry_run:
        logger.info("VLM corpus → %s", vl_output_path)
        logger.info("VLM readable (first %d) → %s", VL_READABLE_MAX, vl_readable_path)
    logger.info("Skipped (no forecast): %d", skipped_no_fc)
    logger.info("Skipped (no ERA5): %d", skipped_no_era5)
    logger.info("Skipped (resumed, already done): %d", skipped_resumed)
    if args.dry_run:
        logger.info("(dry-run mode — no files written)")

    logger.removeHandler(_file_handler)
    _file_handler.close()
    logger.info("Log saved → %s", _log_filename)


if __name__ == "__main__":
    main()
