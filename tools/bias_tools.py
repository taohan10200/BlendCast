"""
tools/bias_tools.py
===================
Python implementation of the bias correction tools.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]

logger = logging.getLogger(__name__)


def _load_regions(cfg_root: Path) -> dict:
    with open(cfg_root / "configs" / "regions.yaml") as f:
        return yaml.safe_load(f)["regions"]


def _make_region_mask(
    lat: np.ndarray,
    lon: np.ndarray,
    region_cfg: dict,
) -> np.ndarray:
    """Return a boolean mask of shape (H, W)."""
    lat2d = lat[:, None] * np.ones((1, len(lon)))
    lon2d = np.ones((len(lat), 1)) * lon[None, :]

    lat_ok = (lat2d >= region_cfg["lat_min"]) & (lat2d <= region_cfg["lat_max"])
    if region_cfg.get("wrap_lon", False):
        lon_ok = (lon2d >= region_cfg["lon_min"]) | (lon2d <= region_cfg["lon_max"])
    else:
        lon_ok = (lon2d >= region_cfg["lon_min"]) & (lon2d <= region_cfg["lon_max"])

    return lat_ok & lon_ok


def apply_regional_bias_correction(
    state: "EpisodeState",  # type: ignore[name-defined]
    variable: str,
    region: str,
    delta: float,
    rationale: Optional[str] = None,
) -> dict:
    """
    Apply an additive bias of delta to variable within region in the blended ensemble forecast.

    Modifies the pixels inside region for state.blended_forecast[variable].
    """
    if variable not in state.blended_forecast:
        return {"status": "error", "message": f"Variable {variable} is not in the current blended forecast"}

    regions_cfg = _load_regions(_REPO_ROOT)
    if region not in regions_cfg:
        return {"status": "error", "message": f"Unknown region: {region}"}

    rcfg = regions_cfg[region]
    lat = state.std_lat   # (H,)
    lon = state.std_lon   # (W,)
    mask = _make_region_mask(lat, lon, rcfg)

    arr = state.blended_forecast[variable].copy().astype(np.float32)
    n_pixels = int(mask.sum())
    if n_pixels == 0:
        return {"status": "warning", "message": "Region mask is empty; no pixels were modified"}

    arr[mask] += float(delta)
    state.blended_forecast[variable] = arr

    result = {
        "status": "ok",
        "variable": variable,
        "region": region,
        "delta_applied": float(delta),
        "pixels_modified": n_pixels,
        "rationale": rationale or "",
    }
    logger.debug(f"[apply_regional_bias_correction] {variable} in {region}: delta={delta:.4f}, pixels={n_pixels}")
    return result


def nudge_toward_climatology(
    state: "EpisodeState",  # type: ignore[name-defined]
    variable: str,
    alpha: float,
) -> dict:
    """
    Linearly blend the ensemble forecast with the ERA5 climatological mean:
        blended = (1 - alpha) * blended + alpha * climatology

    Useful for suppressing extreme biases in long-range forecasts.
    """
    if alpha < 0.0 or alpha > 1.0:
        return {"status": "error", "message": f"alpha={alpha} is outside the valid range [0, 1]"}

    if not hasattr(state, "climatology") or state.climatology is None:
        return {"status": "warning", "message": "Climatology data is not available; operation skipped"}

    target_vars = (
        list(state.blended_forecast.keys())
        if variable == "all"
        else [variable]
    )

    modified = []
    for var in target_vars:
        if var not in state.blended_forecast:
            continue
        if var not in state.climatology:
            logger.warning(f"[nudge_toward_climatology] No climatology for {var}, skipping")
            continue

        arr = state.blended_forecast[var].astype(np.float32)
        clim = state.climatology[var].astype(np.float32)

        if arr.shape != clim.shape:
            logger.warning(f"[nudge_toward_climatology] Shape mismatch for {var}: {arr.shape} vs {clim.shape}, skipping")
            continue

        state.blended_forecast[var] = ((1.0 - alpha) * arr + alpha * clim).astype(np.float32)
        modified.append(var)

    if not modified:
        return {"status": "warning", "message": "No variables were modified (climatology missing)"}

    result = {
        "status": "ok",
        "variables_nudged": modified,
        "alpha": float(alpha),
        "interpretation": f"Blended {alpha*100:.0f}% climatology + {(1-alpha)*100:.0f}% model forecast",
    }
    logger.debug(f"[nudge_toward_climatology] {modified}, alpha={alpha:.3f}")
    return result
