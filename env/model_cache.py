"""
env/model_cache.py
==================
NWP model forecast cache layer.

Responsibilities:
1. Wrap the 7 NWP-Benchmark model runners behind a unified interface
2. Load forecasts from pre-computed NPZ cache (or run inference on demand when cache is missing)
3. Extract key variable slices from raw (V,H,W) arrays and return a standardised
   Dict[var_name → np.ndarray(H,W)]

Key design choices:
- All forecasts are stored as float16 to save space (converted to float32 on load)
- Key variable indexing is driven by channel_map in configs/variables.yaml
- StormerRunner's 128×256 grid and Aurora's 720×1440 grid are bilinearly interpolated
  to the standard 721×1440 grid (used only for state-encoder statistics;
  reward computation is performed on each model's native grid)
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

logger = logging.getLogger(__name__)

# NWP-Benchmark path
_BENCH_ROOT = Path(__file__).resolve().parents[2] / "NWP-Benchmark"

# Standard grid (721×1440, 0.25°)
_STD_H, _STD_W = 721, 1440
_STD_LAT = np.linspace(90.0, -90.0, _STD_H, dtype=np.float64)
_STD_LON = np.linspace(0.0, 360.0 - 360.0 / _STD_W, _STD_W, dtype=np.float64)

MODEL_NAMES = ["pangu", "stormer", "fengwu", "fuxi", "graphcast", "aurora", "neuralgcm"]


def _ensure_bench_on_path() -> None:
    bench_str = str(_BENCH_ROOT)
    if bench_str not in sys.path:
        sys.path.insert(0, bench_str)


def _load_channel_map(cfg_root: Path) -> dict:
    with open(cfg_root / "configs" / "variables.yaml", "r") as f:
        cfg = yaml.safe_load(f)
    return cfg["channel_map"]


def _regrid_to_721(arr: np.ndarray, src_lat: np.ndarray, src_lon: np.ndarray) -> np.ndarray:
    """
    Bilinear interpolation: resample an arbitrary (H,W) array to the standard 721×1440 grid.

    Longitude periodicity: if src_lon does not reach 360°, append a column for lon[0]+360
    to eliminate boundary NaN values.
    """
    from scipy.interpolate import RegularGridInterpolator

    arr = arr.astype(np.float32)
    lon = np.asarray(src_lon, dtype=np.float64)
    lat = np.asarray(src_lat, dtype=np.float64)

    # Handle longitude periodicity: append lon[0]+360 column so the interpolator covers [0°,360°]
    if lon[-1] < 359.75:
        lon = np.append(lon, lon[0] + 360.0)
        arr = np.concatenate([arr, arr[:, :1]], axis=1)

    interp = RegularGridInterpolator(
        (lat, lon), arr,
        method="linear", bounds_error=False, fill_value=None,  # None = extrapolate instead of NaN
    )
    lon2d, lat2d = np.meshgrid(_STD_LON, _STD_LAT)
    pts = np.stack([lat2d.ravel(), lon2d.ravel()], axis=-1)
    return interp(pts).reshape(_STD_H, _STD_W)


class ModelForecast:
    """Forecast data container for a single model, init time, and lead time."""

    def __init__(
        self,
        model_name: str,
        init_time: datetime,
        lead_h: int,
        arrays: Dict[str, np.ndarray],   # var_name (canonical) → (H,W) float32
        lat: np.ndarray,                   # (H,) native grid latitudes
        lon: np.ndarray,                   # (W,) native grid longitudes
    ):
        self.model_name = model_name
        self.init_time = init_time
        self.lead_h = lead_h
        self.arrays = arrays   # key variable slices on the native grid
        self.lat = lat
        self.lon = lon
        self._regridded: Optional[Dict[str, np.ndarray]] = None  # lazy resampling cache

    def get_std_grid(self, var: str) -> Optional[np.ndarray]:
        """Return the variable interpolated to the 721×1440 standard grid, for cross-model statistics."""
        if var not in self.arrays or self.arrays[var] is None:
            return None
        if self.lat.shape[0] == _STD_H and self.lon.shape[0] == _STD_W:
            return self.arrays[var]
        if self._regridded is None:
            self._regridded = {}
        if var not in self._regridded:
            self._regridded[var] = _regrid_to_721(self.arrays[var], self.lat, self.lon)
        return self._regridded[var]


class ModelCache:
    """
    NWP model forecast cache manager.

    Preferentially loads from on-disk NPZ cache; falls back to online inference via
    NWP-Benchmark runners when the cache is absent.
    """

    def __init__(
        self,
        cfg_root: Path,
        cache_root: Path,
        era5_root: Optional[Path] = None,
        bench_root: Optional[Path] = None,
        models: Optional[List[str]] = None,
    ):
        self.cfg_root = cfg_root
        self.cache_root = Path(cache_root)
        self.era5_root = Path(era5_root) if era5_root else Path("data/era5")
        self.bench_root = Path(bench_root) if bench_root else _BENCH_ROOT
        self.models = models or MODEL_NAMES
        self.channel_map = _load_channel_map(cfg_root)
        self._runner_cache: dict = {}  # lazily loaded model runners

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def load_forecasts(
        self,
        init_time: datetime,
        lead_h: int,
        models: Optional[List[str]] = None,
    ) -> Dict[str, ModelForecast]:
        """
        Load forecasts for all (or specified) models at (init_time, lead_h).

        Returns: Dict[model_name → ModelForecast]
        """
        target_models = models or self.models
        result: Dict[str, ModelForecast] = {}
        for model in target_models:
            try:
                fc = self._load_single(model, init_time, lead_h)
                if fc is not None:
                    result[model] = fc
            except Exception as e:
                logger.warning(f"[ModelCache] {model} @ {init_time} +{lead_h}h load failed: {e}")
        return result

    def blend(
        self,
        forecasts: Dict[str, ModelForecast],
        weights: Dict[str, float],
        variable: str,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """
        Blend multiple model forecasts by weight; return (blended_721, lat_721) on the standard grid.

        Only blends the specified variable. Weights are automatically normalised to the subset
        of models that support this variable.
        """
        valid_models = {
            m: w for m, w in weights.items()
            if m in forecasts and forecasts[m].get_std_grid(variable) is not None
        }
        if not valid_models:
            return None

        total = sum(valid_models.values())
        if total < 1e-9:
            return None

        blended = np.zeros((_STD_H, _STD_W), dtype=np.float64)
        for m, w in valid_models.items():
            arr = forecasts[m].get_std_grid(variable)
            blended += (w / total) * arr.astype(np.float64)
        return blended.astype(np.float32), _STD_LAT

    # ------------------------------------------------------------------
    # Internal loading logic
    # ------------------------------------------------------------------

    def _cache_path(self, model: str, init_time: datetime, lead_h: int) -> Path:
        ts = init_time.strftime("%Y%m%d%H")
        return self.cache_root / ts / f"{model}_lead{lead_h:03d}.npz"

    def _load_single(
        self, model: str, init_time: datetime, lead_h: int
    ) -> Optional[ModelForecast]:
        cache_path = self._cache_path(model, init_time, lead_h)

        if cache_path.exists():
            return self._load_from_cache(model, init_time, lead_h, cache_path)

        # Cache absent -> online inference
        logger.info(f"[ModelCache] cache missing, running online inference: {model} @ {init_time} +{lead_h}h")
        return self._run_inference(model, init_time, lead_h)

    def _load_from_cache(
        self, model: str, init_time: datetime, lead_h: int, path: Path
    ) -> ModelForecast:
        data = np.load(path, allow_pickle=False)
        arrays: Dict[str, np.ndarray] = {}
        cmap = self.channel_map.get(model, {})
        for var_name in cmap:
            # Try canonical key (var_z_500), then compact key (var_z500)
            key = f"var_{var_name}"
            key_alt = f"var_{var_name.replace('_', '')}"
            if key in data:
                arr = data[key].astype(np.float32)
            elif key_alt in data:
                arr = data[key_alt].astype(np.float32)
            else:
                arrays[var_name] = None
                continue
            # Apply quantization offset if present (e.g. offset_z250, offset_msl)
            # Stored as float16 relative to a large offset for vars that exceed float16 range
            offset_key = f"offset_{var_name.replace('_', '')}"
            if offset_key in data:
                arr = arr + float(data[offset_key])
            arrays[var_name] = arr

        lat = data["lat"] if "lat" in data else _STD_LAT
        lon = data["lon"] if "lon" in data else _STD_LON
        return ModelForecast(model, init_time, lead_h, arrays, lat, lon)

    def _run_inference(
        self, model: str, init_time: datetime, lead_h: int
    ) -> Optional[ModelForecast]:
        """Call an NWP-Benchmark runner for online inference and cache the result to disk."""
        _ensure_bench_on_path()
        try:
            runner_fn = self._get_runner(model)
            raw: Dict[int, np.ndarray] = runner_fn(
                init_time, [lead_h], era5_root=self.era5_root
            )
        except Exception as e:
            logger.error(f"[ModelCache] inference failed {model}: {e}")
            return None

        if lead_h not in raw:
            return None

        full_arr = raw[lead_h]  # (V, H, W)
        lat, lon = self._get_model_latlon(model, full_arr.shape[1], full_arr.shape[2])
        arrays = self._extract_key_vars(model, full_arr)

        # Save to on-disk cache
        self._save_to_cache(model, init_time, lead_h, arrays, lat, lon)
        return ModelForecast(model, init_time, lead_h, arrays, lat, lon)

    def _get_runner(self, model: str):
        if model in self._runner_cache:
            return self._runner_cache[model]

        _ensure_bench_on_path()
        if model == "pangu":
            from src.models.pangu_runner import run_pangu_forecast
            fn = run_pangu_forecast
        elif model == "stormer":
            from src.models.stormer_runner import run_stormer_forecast
            fn = run_stormer_forecast
        elif model == "fengwu":
            from src.models.fengwu_runner import run_fengwu_forecast
            fn = run_fengwu_forecast
        elif model == "fuxi":
            from src.models.fuxi_runner import run_fuxi_forecast
            fn = run_fuxi_forecast
        elif model == "graphcast":
            from src.models.graphcast_runner import run_graphcast_forecast
            fn = run_graphcast_forecast
        elif model == "aurora":
            from src.models.aurora_runner import run_aurora_forecast
            fn = run_aurora_forecast
        elif model == "neuralgcm":
            from src.models.neuralgcm_runner import run_neuralgcm_forecast
            fn = run_neuralgcm_forecast
        else:
            raise ValueError(f"unknown model: {model}")

        self._runner_cache[model] = fn
        return fn

    def _get_model_latlon(
        self, model: str, H: int, W: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return the native grid latitude and longitude arrays for each model."""
        if model == "stormer":
            lat = np.linspace(90.0, -90.0, 128, dtype=np.float64)
            lon = np.linspace(0.0, 360.0 - 360.0 / 256, 256, dtype=np.float64)
        elif model == "aurora":
            lat = np.linspace(90.0, -90.0, 721, dtype=np.float64)[:-1]  # 720 rows
            lon = np.linspace(0.0, 360.0 - 0.25, 1440, dtype=np.float64)
        elif model == "neuralgcm":
            lat = np.linspace(90.0, -90.0, H, dtype=np.float64)
            lon = np.linspace(0.0, 360.0 - 360.0 / W, W, dtype=np.float64)
        else:
            lat = np.linspace(90.0, -90.0, 721, dtype=np.float64)
            lon = np.linspace(0.0, 360.0 - 0.25, 1440, dtype=np.float64)
        return lat, lon

    def _extract_key_vars(
        self, model: str, full_arr: np.ndarray
    ) -> Dict[str, Optional[np.ndarray]]:
        """
        Extract key variable slices from the full (V,H,W) array.

        Simplified implementation: looks up indices based on the model's channel_names.
        In production, channel_names must be obtained from each runner.
        """
        cmap = self.channel_map.get(model, {})
        arrays: Dict[str, Optional[np.ndarray]] = {}
        for var_name in cmap:
            # Placeholder: actual indexing requires the channel_names from each model's runner
            arrays[var_name] = None
        return arrays

    def _save_to_cache(
        self,
        model: str,
        init_time: datetime,
        lead_h: int,
        arrays: Dict[str, Optional[np.ndarray]],
        lat: np.ndarray,
        lon: np.ndarray,
    ) -> None:
        path = self._cache_path(model, init_time, lead_h)
        path.parent.mkdir(parents=True, exist_ok=True)
        save_dict = {"lat": lat.astype(np.float32), "lon": lon.astype(np.float32)}
        for var_name, arr in arrays.items():
            if arr is not None:
                save_dict[f"var_{var_name}"] = arr.astype(np.float16)
        np.savez_compressed(path, **save_dict)
        logger.debug(f"[ModelCache] cache saved: {path}")

    @staticmethod
    def equal_weights(models: List[str]) -> Dict[str, float]:
        """Return an equal-weight dictionary."""
        w = 1.0 / len(models)
        return {m: w for m in models}

    @staticmethod
    def skill_weights(
        models: List[str],
        wrmse_history: Dict[str, float],
    ) -> Dict[str, float]:
        """
        Skill-based weighting: weights proportional to 1/WRMSE_historical.
        wrmse_history: {model_name → historical mean WRMSE}
        """
        inv = {m: 1.0 / max(wrmse_history.get(m, 1.0), 1e-6) for m in models}
        total = sum(inv.values())
        return {m: v / total for m, v in inv.items()}
