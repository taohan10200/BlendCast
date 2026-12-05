"""
serve/weather_tools.py
=======================
Weather input preparation, ensemble diagnostics, and verification tools for the dashboard.

Core principles: 
  - all compute functions use the exact same code paths used during training
    (render_var_images, build_observable_prompt, build_forecast_stat_grids ...)
  - ensure inference input format exactly matches SFT training data
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")          # set at module level , avoid resetting it on every function call
import matplotlib.pyplot as plt
import numpy as np

# ── Project paths (the parent of serve/ is the repo root)────────────────────────────────────
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

logger = logging.getLogger("agentcast.weather_tools")

# ── variable metadata (read centrally from env/config.py , not hard-coded here)────────────────────
from env.config import KEY_VARS, VAR_META, VAR_UNIT

# ── Path constants (read centrally from configs/path_config , only this file changes when migrating)─────────────
from configs.path_config import (
    FORECAST_ROOT,
    IMG_CACHE_DIR,
    FC_INDEX_CACHE as _FC_INDEX_CACHE_CFG,
)


# ── ForecastCache singleton ───────────────────────────────────────────────────────

_fc_instance: Optional[object] = None

# ── tool_scan_cases result cache (avoid rescanning directories on every page load)─────────────────────────
import time as _time_module
_cases_cache: Optional[List[Dict]] = None
_cases_cache_ts: float = 0.0
_CASES_CACHE_TTL: float = 120.0   # seconds; "Refresh"button passes force=True to bypass it

# ── raw forecast cache (load_all_models results , shared by _get_fc_grids and tool_build_observation)
# key: (init_str, lead_h) , value: {model → ForecastData}
_forecasts_cache: Dict[tuple, object] = {}
_FORECASTS_MAX_ENTRIES = 4

# ── fc_grids memory cache (avoid repeated disk reads during blend rendering)────────────────────────
# key: (init_str, lead_h) , value: {model → {var → np.ndarray}}
_fc_grids_cache: Dict[tuple, object] = {}
_FC_GRIDS_MAX_ENTRIES = 4     # cache at most 4 cases , prevent unbounded memory growth

# ── cartopy feature objects (lazy-loaded and reused , avoid downloading them for every image)────────────────────────
_cfeature_coastline = None
_cfeature_borders   = None


_FC_INDEX_CACHE = _FC_INDEX_CACHE_CFG

def get_forecast_cache():
    """lazy-load and cache ForecastCache singleton."""
    global _fc_instance
    if _fc_instance is None:
        from env.forecast_cache import ForecastCache
        _fc_instance = ForecastCache(
            outputs_root=FORECAST_ROOT,
            index_cache_path=_FC_INDEX_CACHE,
        )
        logger.info(
            "[weather_tools] ForecastCache initialization: %d models @ %s",
            len(_fc_instance.models), FORECAST_ROOT,
        )
    return _fc_instance


def _get_forecasts_cached(init_time: datetime, lead_h: int) -> Dict:
    """load and cache raw forecasts , avoid duplicate NPZ I/O in tool_render_maps and tool_build_observation."""
    key = (init_time.strftime("%Y%m%d%H"), lead_h)
    if key in _forecasts_cache:
        return _forecasts_cache[key]
    fc = get_forecast_cache()
    forecasts = fc.load_all_models(init_time, lead_h)
    if len(_forecasts_cache) >= _FORECASTS_MAX_ENTRIES:
        del _forecasts_cache[next(iter(_forecasts_cache))]
    _forecasts_cache[key] = forecasts or {}
    return _forecasts_cache[key]


def _get_fc_grids(init_time: datetime, lead_h: int) -> Dict:
    """load fc_grids and cache them in memory , avoid repeated disk I/O."""
    from scripts.prepare_sft_from_real_forecasts import build_forecast_stat_grids
    key = (init_time.strftime("%Y%m%d%H"), lead_h)
    if key in _fc_grids_cache:
        return _fc_grids_cache[key]
    forecasts = _get_forecasts_cached(init_time, lead_h)
    if not forecasts:
        return {}
    grids = build_forecast_stat_grids(forecasts)
    if len(_fc_grids_cache) >= _FC_GRIDS_MAX_ENTRIES:
        oldest = next(iter(_fc_grids_cache))
        del _fc_grids_cache[oldest]
    _fc_grids_cache[key] = grids
    logger.info("[_get_fc_grids] cache fc_grids: %s +%dh (%d model)", key[0], lead_h, len(grids))
    return grids


def _get_cartopy_features():
    """lazy-load cartopy features and reuse them globally (first use may download them , later calls return cached objects)."""
    global _cfeature_coastline, _cfeature_borders
    if _cfeature_coastline is None:
        import cartopy.feature as cfeature
        _cfeature_coastline = cfeature.COASTLINE
        _cfeature_borders   = cfeature.BORDERS
    return _cfeature_coastline, _cfeature_borders


# ─────────────────────────────────────────────────────────────────────────────
# 1. Scan available cases
# ─────────────────────────────────────────────────────────────────────────────

def tool_scan_cases(force_refresh: bool = False) -> List[Dict]:
    """
    scan FORECAST_ROOT under FORECAST_ROOT , return the available case list.
    Each case = {init_time, init_time_display, models, lead_times}.
    sorted by init_time descending (newest first).

    results are cached in memory _CASES_CACHE_TTL seconds; force_refresh=True forces a rebuild.
    """
    global _cases_cache, _cases_cache_ts

    now = _time_module.monotonic()
    if (
        not force_refresh
        and _cases_cache is not None
        and (now - _cases_cache_ts) < _CASES_CACHE_TTL
    ):
        logger.debug("[tool_scan_cases] return cache (%.1fs ago)", now - _cases_cache_ts)
        return _cases_cache

    fc = get_forecast_cache()
    if force_refresh:
        fc.rebuild_index()   # also rebuild the directory index

    # ForecastCache._index already contains all information , summarize directly from the index , no extra I/O is needed
    all_init_times: set = set()
    for model in fc.models:
        for it in fc.get_available_init_times(model):
            all_init_times.add(it)

    cases = []
    for it in sorted(all_init_times, reverse=True):
        avail_models = fc.get_available_models(it)
        if not avail_models:
            continue
        # leave lead_times empty , the frontend lazy-loads them through /api/cases/{it}/leads lazy-load
        cases.append({
            "init_time":         it.strftime("%Y%m%d%H"),
            "init_time_display": it.strftime("%Y-%m-%d %H:00 UTC"),
            "models":            avail_models,
            "lead_times":        [],
        })

    logger.info("[tool_scan_cases] found %d available cases", len(cases))
    _cases_cache    = cases
    _cases_cache_ts = now
    return cases


# ─────────────────────────────────────────────────────────────────────────────
# 2. renderforecast maps
# ─────────────────────────────────────────────────────────────────────────────

def tool_render_maps(
    init_time: datetime,
    lead_h: int,
    render_vars: Optional[List[str]] = None,
    force_rerender: bool = False,
) -> Dict[str, str]:
    """
    read pre-rendered training PNGs from data/sft_images; on cache missvia render_var_images render.
    render_var_images internally skips existing files , returns the canonical ordered dictionary matching SFT training.

    image_key format: "{var}/{model}" | "{var}/emean" | "{var}/spread" | "{var}/{model}_anom"
    """
    from scripts.prepare_sft_from_real_forecasts import render_var_images

    render_vars = render_vars or KEY_VARS
    init_str = init_time.strftime("%Y%m%d%H")
    case_img_dir = IMG_CACHE_DIR / f"{init_str}_{lead_h:03d}"
    case_img_dir.mkdir(parents=True, exist_ok=True)

    if force_rerender:
        for png in case_img_dir.glob("*.png"):
            png.unlink()

    # Reconstruct paths through the training renderer, which preserves its
    # variable/mean/spread/member ordering even when images already exist.
    fc_grids = _get_fc_grids(init_time, lead_h)
    if not fc_grids:
        return {}

    image_paths = render_var_images(
        fc_grids=fc_grids,
        case_img_dir=case_img_dir,
        render_vars=render_vars,
        n_workers=4,
    )
    logger.info("[tool_render_maps] %d images ready: %s +%dh", len(image_paths), init_str, lead_h)
    return image_paths


# ─────────────────────────────────────────────────────────────────────────────
# 3. build observable text (LLM prompt partial)
# ─────────────────────────────────────────────────────────────────────────────

def tool_build_observation(
    init_time: datetime,
    lead_h: int,
) -> Tuple[str, List[str]]:
    """
    load forecasts → EnsembleDiagnostics.compute → build_observable_prompt.
    Return (observation_text, sorted_models_list).
    uses exactly the same function-call chain as SFT training data.
    """
    from scripts.prepare_sft_from_real_forecasts import build_observable_prompt
    from env.ensemble_diagnostics import EnsembleDiagnostics

    forecasts = _get_forecasts_cached(init_time, lead_h)
    if not forecasts:
        return "", []

    # keep ALL_MODELS predefined order (matching SFT data)
    from env.config import ALL_MODELS
    model_list = [m for m in ALL_MODELS if m in forecasts]
    # append models that have actual data but are not in ALL_MODELS
    for m in sorted(forecasts.keys()):
        if m not in model_list:
            model_list.append(m)

    diag_engine = EnsembleDiagnostics()
    diag_result = diag_engine.compute(forecasts, lead_h=lead_h)

    obs_text = build_observable_prompt(model_list, init_time, lead_h, diag_result)
    return obs_text, model_list


# ─────────────────────────────────────────────────────────────────────────────
# 4. Build VL-format inference messages (exactly aligned with SFT training data)
# ─────────────────────────────────────────────────────────────────────────────

def tool_build_vl_messages(
    image_paths: Dict[str, str],
    obs_text: str,
) -> List[Dict]:
    """
    Build the messages required for Qwen3.5-VL inference (system + user).

    Image order: matches image_paths insertion order (render_var_images canonical order) , 
    exactly aligned with SFT training data , do not reorder image_paths.
    """
    from scripts.prepare_sft_from_real_forecasts import build_system_prompt

    system_prompt = build_system_prompt()

    user_content = []
    for _key, img_path in image_paths.items():
        user_content.append({"type": "image", "image": f"file://{img_path}"})
    user_content.append({"type": "text", "text": obs_text})

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_content},
    ]


# ─────────────────────────────────────────────────────────────────────────────
# 5. compute ERA5 oracle weights (requires ERA5 truth)
# ─────────────────────────────────────────────────────────────────────────────

def tool_compute_optimal_weights(
    init_time: datetime,
    lead_h: int,
) -> Optional[Dict[str, Dict[str, float]]]:
    """
    load forecasts plus ERA5 → find_optimal_weights_per_var.
    Return {var → {model → weight}} , or no (ERA5 when unavailable).
    """
    from scripts.prepare_sft_from_real_forecasts import (
        build_forecast_stat_grids,
        find_optimal_weights_per_var,
        load_era5_stat_grids,
    )

    fc = get_forecast_cache()
    forecasts = fc.load_all_models(init_time, lead_h)
    if not forecasts:
        return None

    fc_grids = build_forecast_stat_grids(forecasts)
    if not fc_grids:
        return None

    valid_time = init_time + timedelta(hours=lead_h)
    era5_grids = load_era5_stat_grids(valid_time)
    if not era5_grids:
        logger.warning(
            "[tool_compute_optimal_weights] ERA5 not available: valid_time=%s",
            valid_time.strftime("%Y%m%d%H"),
        )
        return None

    per_var_weights, _ = find_optimal_weights_per_var(fc_grids, era5_grids)
    return per_var_weights


# ─────────────────────────────────────────────────────────────────────────────
# 6. evaluation WRMSE for each method
# ─────────────────────────────────────────────────────────────────────────────

def tool_evaluate(
    init_time: datetime,
    lead_h: int,
    inferred_weights: Optional[Dict[str, Dict[str, float]]] = None,
    optimal_weights:  Optional[Dict[str, Dict[str, float]]] = None,
) -> Optional[Dict]:
    """
    compute equal-weight baseline, individual models, inferred weights (inferred), oracle weights (optimal)WRMSE.
    Return {method → {var → wrmse}} , or no (ERA5 when unavailable).

    Parameters:
        inferred_weights : VLM inferencefrom per-var weights
        optimal_weights  : ERA5 offline oracle weights (avoid recomputing when already available)
    """
    from env.config import KEY_VARS
    from scripts.prepare_sft_from_real_forecasts import (
        build_forecast_stat_grids,
        load_era5_stat_grids,
        area_weighted_rmse,
    )

    fc = get_forecast_cache()
    forecasts = fc.load_all_models(init_time, lead_h)
    if not forecasts:
        return None

    fc_grids = build_forecast_stat_grids(forecasts)
    if not fc_grids:
        return None

    valid_time = init_time + timedelta(hours=lead_h)
    era5_grids = load_era5_stat_grids(valid_time)
    if not era5_grids:
        logger.warning(
            "[tool_evaluate] ERA5 all missing: valid_time=%s (init=%s +%dh) — "
            "pressure-level file does not exist under era5_np.25/2025/%s/",
            valid_time.strftime("%Y-%m-%d %H UTC"),
            init_time.strftime("%Y%m%d%H"), lead_h,
            valid_time.strftime("%Y-%m-%d"),
        )
        return None

    models = sorted(fc_grids.keys())
    n = len(models)

    def blend_per_var(weights_by_var: Dict[str, Dict[str, float]]) -> Dict[str, np.ndarray]:
        """Blend forecasts with per-variable weights."""
        blended = {}
        for var in KEY_VARS:
            var_w = weights_by_var.get(var, {m: 1.0 / n for m in models})
            arrays = [(var_w.get(m, 0.0), fc_grids[m][var])
                      for m in models if var in fc_grids.get(m, {})]
            if not arrays:
                continue
            total_w = sum(w for w, _ in arrays)
            if total_w < 1e-9:
                continue
            blended[var] = sum(w / total_w * a for w, a in arrays)
        return blended

    def blend_uniform(weight_dict: Dict[str, float]) -> Dict[str, np.ndarray]:
        """Blend all variables with the same weights (for single-model or equal-weight cases)."""
        per_var = {var: weight_dict for var in KEY_VARS}
        return blend_per_var(per_var)

    def rmse_dict(blended: Dict[str, np.ndarray]) -> Dict[str, float]:
        return {
            var: float(area_weighted_rmse(blended[var], era5_grids[var]))
            for var in KEY_VARS
            if var in blended and var in era5_grids
        }

    results = {}

    # equal-weight ensemble mean
    eq_blend = blend_uniform({m: 1.0 / n for m in models})
    results["equal_weight"] = rmse_dict(eq_blend)

    # individual model forecasts
    for model in models:
        single_blend = blend_uniform({model: 1.0})
        results[f"single_{model}"] = rmse_dict(single_blend)

    # VLM inferred weights
    if inferred_weights:
        inf_blend = blend_per_var(inferred_weights)
        results["inferred"] = rmse_dict(inf_blend)

    # ERA5 oracle weights
    if optimal_weights is None and inferred_weights is not None:
        optimal_weights = tool_compute_optimal_weights(init_time, lead_h)
    if optimal_weights:
        opt_blend = blend_per_var(optimal_weights)
        results["optimal"] = rmse_dict(opt_blend)

    return results


# ─────────────────────────────────────────────────────────────────────────────
# 7. Parse weights from VLM inference output
# ─────────────────────────────────────────────────────────────────────────────

def parse_inferred_weights(response_text: str) -> Optional[Dict[str, Dict[str, float]]]:
    """
    Parse from VLM output per_var_weights.
    try several extraction strategies in order , improve tolerance to format variants and mild truncation.
    Return {var → {model → weight}} or no (when all strategies fail).

    Handled tool_call formats: 
      A. finalize_ensemble  + per_var_weights  → return directly
      B. finalize_ensemble  + weights          → expand to per-variable weights (backward compat)
      C. set_ensemble_weights + weights        → expand to per-variable weights (fallback output before the model has converged)
    """
    import json, re

    _ALL_VARS = list(KEY_VARS)   # read centrally from env/config.py , not hard-coded here

    def _global_to_per_var(global_w: Dict) -> Dict:
        """Convert global weights {model: w} expand to {var: {model: w}} (all variables use the same weights)."""
        return {var: dict(global_w) for var in _ALL_VARS}

    def _try_parse_weights(raw: str) -> Optional[Dict]:
        try:
            obj = json.loads(raw.strip())
            args = obj.get("arguments", obj)   # compatible with present or absent arguments layer

            # format A: per_var_weights (standard training format)
            w = args.get("per_var_weights")
            if isinstance(w, dict) and w:
                return w

            # format B/C: global weights (set_ensemble_weights or finalize_ensemble fallback)
            w = args.get("weights")
            if isinstance(w, dict) and w:
                logger.debug(
                    "[parse_inferred_weights] model outputglobal weights (tool=%r) , expand to per-variable weights",
                    obj.get("name", "unknown"),
                )
                return _global_to_per_var(w)
        except Exception:
            pass
        return None

    # strategy 1: standard <tool_call>...</tool_call>
    m = re.search(r"<tool_call>(.*?)</tool_call>", response_text, re.DOTALL)
    if m:
        result = _try_parse_weights(m.group(1))
        if result is not None:
            return result

    # strategy 2: tool_call block is truncated (only the opening tag is present)
    m = re.search(r"<tool_call>(.*?)$", response_text, re.DOTALL)
    if m:
        fragment = m.group(1).strip()
        # try adding closing braces to repair truncated JSON
        for suffix in ["}", "}}", "}}}", "}}}}"]:
            result = _try_parse_weights(fragment + suffix)
            if result is not None:
                logger.debug("[parse_inferred_weights] truncation repair succeeded (suffix=%r)", suffix)
                return result

    # strategy 3: search directly in the text for "per_var_weights" key
    m = re.search(r'"per_var_weights"\s*:\s*(\{)', response_text)
    if m:
        start = m.start(1)
        # manually match paired braces
        depth, end = 0, start
        for i, ch in enumerate(response_text[start:], start):
            if ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        if end > start:
            try:
                w = json.loads(response_text[start:end])
                if isinstance(w, dict) and w:
                    return w
            except Exception:
                pass

    logger.debug("[parse_inferred_weights] all strategies failed , text tail: %r", response_text[-150:])
    return None


# ─────────────────────────────────────────────────────────────────────────────
# 8. Render weighted blended forecast maps
# ─────────────────────────────────────────────────────────────────────────────

_VAR_CMAPS = {k: v["cmap"] for k, v in VAR_META.items()}   # maintained centrally by env/config.py
_VAR_UNITS = VAR_UNIT                                        # {var: unit_str}


def _render_blend_png(data: np.ndarray, var: str, output_path: Path, title: str = "") -> None:
    """Render a single 2D forecast field to PNG (global plate-carree projection , dark theme).
    uses the matplotlib OO API (Figure/FigureCanvasAgg) , thread-safe , safe to call in parallel in ThreadPoolExecutor.
    """
    import cartopy.crs as ccrs
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    coast, borders = _get_cartopy_features()   # reuse cached cartopy features

    lats = np.linspace(90, -90, data.shape[0])
    lons = np.linspace(0, 360, data.shape[1], endpoint=False)

    wind_vars = {"u500", "v500", "u10", "v10"}
    if var in wind_vars:
        abs_max = max(abs(float(np.nanpercentile(data, 2))),
                      abs(float(np.nanpercentile(data, 98))))
        vmin, vmax = -abs_max, abs_max
    else:
        vmin, vmax = float(np.nanpercentile(data, 2)), float(np.nanpercentile(data, 98))

    cmap  = _VAR_CMAPS.get(var, "viridis")
    units = _VAR_UNITS.get(var, "")

    # OO API: do not use any plt.* global-state functions
    fig = Figure(figsize=(10, 5), facecolor="#07090f")
    FigureCanvasAgg(fig)   # attach an Agg canvas , no pyplot global state
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    ax.set_facecolor("#07090f")

    pcm = ax.pcolormesh(
        lons, lats, data,
        cmap=cmap, vmin=vmin, vmax=vmax,
        transform=ccrs.PlateCarree(), shading="auto",
    )
    ax.add_feature(coast,   linewidth=0.5, edgecolor="#94a3b8")
    ax.add_feature(borders, linewidth=0.3, edgecolor="#475569")
    ax.gridlines(draw_labels=False, linewidth=0.3, color="#1a2540", alpha=0.8)
    ax.set_global()

    cb = fig.colorbar(pcm, ax=ax, orientation="horizontal", pad=0.04,
                      shrink=0.85, aspect=40)
    cb.ax.tick_params(labelsize=7, colors="#94a3b8")
    cb.ax.xaxis.set_tick_params(color="#94a3b8")
    for spine in cb.ax.spines.values():
        spine.set_edgecolor("#1a2540")

    var_label = f"{var.upper()} ({units})" if units else var.upper()
    ax.set_title(f"{var_label}  {title}", fontsize=9, color="#e2e8f0", pad=4)

    fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.1)
    fig.savefig(str(output_path), dpi=90, facecolor="#07090f", edgecolor="none")


def _render_blend_png_task(args: tuple) -> tuple[str, str]:
    """wrapper function for parallel execution , Return (image_key, str_path) or (image_key, "")."""
    blend, var, out_path, title_str, label = args
    try:
        _render_blend_png(blend, var, out_path, title_str)
        return (f"{var}/{label}", str(out_path))
    except Exception as exc:
        logger.warning("[render_blend_task] render failed var=%s: %s", var, exc)
        return (f"{var}/{label}", "")


def tool_render_blend_map(
    init_time: datetime,
    lead_h: int,
    weights_by_var: Dict[str, Dict[str, float]],
    label: str,
    render_vars: Optional[List[str]] = None,
    n_workers: int = 4,
) -> Dict[str, str]:
    """
    compute weighted blended forecast fields , render PNGs for each variable in parallel.
    Return {image_key → absolute path string} , image_key = "{var}/{label}".
    reuse fc_grids from memory cache , avoid repeated disk I/O.
    """
    from concurrent.futures import ThreadPoolExecutor

    render_vars = render_vars or KEY_VARS
    fc_grids = _get_fc_grids(init_time, lead_h)   # read cache , avoid repeated loading
    if not fc_grids:
        logger.warning("[tool_render_blend_map] No available forecast: %s +%dh", init_time, lead_h)
        return {}

    models = sorted(fc_grids.keys())
    n = len(models)
    logger.info(
        "[tool_render_blend_map] startrender label=%s, %d models, %d variables",
        label, n, len(render_vars),
    )
    init_str = init_time.strftime("%Y%m%d%H")
    case_img_dir = IMG_CACHE_DIR / f"{init_str}_{lead_h:03d}"
    case_img_dir.mkdir(parents=True, exist_ok=True)

    valid_time = init_time + timedelta(hours=lead_h)
    title_str = (
        f"{label}  init:{init_time.strftime('%Y-%m-%d %H UTC')}"
        f"  +{lead_h}h  valid:{valid_time.strftime('%Y-%m-%d %H UTC')}"
    )

    # precompute blended fields for all variables
    tasks = []
    for var in render_vars:
        out_path = case_img_dir / f"{var}_{label}.png"
        var_w = weights_by_var.get(var, {m: 1.0 / n for m in models})
        arrays = [
            (var_w.get(m, 0.0), fc_grids[m][var])
            for m in models
            if m in fc_grids and var in fc_grids[m]
        ]
        if not arrays:
            continue
        total_w = sum(w for w, _ in arrays)
        if total_w < 1e-9:
            continue
        blend = sum(w / total_w * a for w, a in arrays)
        tasks.append((blend, var, out_path, title_str, label))

    logger.info("[tool_render_blend_map] built %d render tasks label=%s", len(tasks), label)
    if not tasks:
        return {}

    # parallel rendering (OO API is thread-safe , no plt.* global-state contention)
    result = {}
    with ThreadPoolExecutor(max_workers=min(n_workers, len(tasks))) as pool:
        for key, path in pool.map(_render_blend_png_task, tasks):
            if path:
                result[key] = path

    logger.info("[tool_render_blend_map] render done %d images label=%s", len(result), label)
    return result
