"""
env/ensemble_diagnostics.py
============================
Feature extraction layer sub-module 2: ensemble diagnostic statistics.

Based on cached model forecast fields, computes the following statistics
(ERA5 ground truth is NOT required at inference time):

1. Ensemble mean field (H_stat, W_stat)
2. Ensemble spread field = inter-model standard deviation (H_stat, W_stat)
3. Deviation field for each model relative to the ensemble mean
4. Inter-model correlation matrix
5. Area-weighted statistics per region

All fields are first interpolated to a common statistics grid (2° = 91×180)
for comparison, to remove the influence of each model's native resolution
(0.25° vs 1.4°).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .config import KEY_VARS
from .forecast_cache import ForecastData, ALL_KEY_VARS

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Common statistics grid (2° resolution, 91×180)
# ---------------------------------------------------------------------------
STAT_RES = 2.0
STAT_LAT = np.linspace(90.0, -90.0, 91, dtype=np.float32)    # 90°N … -90°S
STAT_LON = np.linspace(0.0, 360.0 - STAT_RES, 180, dtype=np.float32)  # 0° … 358°E

# Latitude weights (cos(lat), for area weighting)
_LAT_W_1D = np.cos(np.deg2rad(STAT_LAT)).astype(np.float32)  # (91,)
_LAT_W_1D = np.maximum(_LAT_W_1D, 0.0)

# ---------------------------------------------------------------------------
# Region definitions {name: (lat_min, lat_max, lon_min, lon_max)}
# lon range is [0, 360); the Europe region crosses the 0° meridian and needs
# special handling
# ---------------------------------------------------------------------------
REGIONS: Dict[str, Tuple[float, float, float, float]] = {
    "Global":  (-90.0,  90.0,   0.0, 360.0),
    "NH":      ( 20.0,  90.0,   0.0, 360.0),
    "SH":      (-90.0, -20.0,   0.0, 360.0),
    "Tropics": (-20.0,  20.0,   0.0, 360.0),
    "EU":      ( 35.0,  75.0, 350.0, 400.0),  # -10°…40°E (allow >360 to handle wrap)
    "NA":      ( 25.0,  75.0, 230.0, 300.0),  # 130°W…60°W
    "EA":      ( 25.0,  65.0, 100.0, 150.0),  # 100°E…150°E
}


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------

@dataclass
class RegionStats:
    """Ensemble statistics summary for a single region × variable."""
    region: str
    variable: str
    n_models: int
    # Area-weighted mean of the ensemble mean field
    emean_areal: float
    # Area-weighted mean of the ensemble spread (std)
    spread_areal: float
    # Area-weighted mean value per model {model → scalar}
    model_areal: Dict[str, float] = field(default_factory=dict)
    # Area-weighted mean deviation from ensemble mean per model {model → scalar}
    model_dev_areal: Dict[str, float] = field(default_factory=dict)
    # Model with the largest deviation (potential outlier)
    outlier_model: Optional[str] = None
    outlier_dev: float = 0.0


@dataclass
class DiagnosticResult:
    """
    Complete ensemble diagnostic result.

    Fields:
      fields      {var → {model → (91,180) float32}}   interpolated forecast fields per model
      emean       {var → (91,180) float32}               ensemble mean field
      spread      {var → (91,180) float32}               ensemble spread field
      deviation   {var → {model → (91,180) float32}}    each model minus ensemble mean
      correlation {var → (N_models, N_models) float32}  inter-model correlation matrix
      region_stats{var → {region → RegionStats}}         per-region statistics
      models      sorted list of models included in the statistics
      lead_h      forecast lead time (hours)
    """
    models: List[str]
    lead_h: int
    vars_computed: List[str]

    fields:      Dict[str, Dict[str, np.ndarray]] = field(default_factory=dict)
    emean:       Dict[str, np.ndarray]             = field(default_factory=dict)
    spread:      Dict[str, np.ndarray]             = field(default_factory=dict)
    deviation:   Dict[str, Dict[str, np.ndarray]]  = field(default_factory=dict)
    correlation: Dict[str, np.ndarray]             = field(default_factory=dict)
    region_stats: Dict[str, Dict[str, RegionStats]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Main computation class
# ---------------------------------------------------------------------------

class EnsembleDiagnostics:
    """
    Ensemble diagnostic statistics calculator.

    Usage::

        diag = EnsembleDiagnostics()
        result = diag.compute(forecasts)   # forecasts: Dict[model → ForecastData]
        text = diag.to_text(result)
    """

    def __init__(
        self,
        stat_lat: np.ndarray = STAT_LAT,
        stat_lon: np.ndarray = STAT_LON,
        vars_to_compute: Optional[List[str]] = None,
    ):
        self.stat_lat = stat_lat
        self.stat_lon = stat_lon
        self.vars = vars_to_compute or KEY_VARS
        self._stat_lon_grid, self._stat_lat_grid = np.meshgrid(
            self.stat_lon, self.stat_lat
        )

    # ------------------------------------------------------------------
    # Primary interface
    # ------------------------------------------------------------------

    def compute(
        self,
        forecasts: Dict[str, ForecastData],
        lead_h: Optional[int] = None,
    ) -> DiagnosticResult:
        """
        Compute ensemble diagnostic statistics.

        Parameters:
            forecasts: {model_name → ForecastData}, must contain at least 2 models
            lead_h:    forecast lead time (inferred automatically from forecasts if omitted)
        """
        if len(forecasts) < 2:
            logger.warning("[EnsembleDiag] fewer than 2 models; diagnostic results have limited meaning")

        models = sorted(forecasts.keys())
        if lead_h is None:
            lead_h = next(iter(forecasts.values())).lead_h

        # Find variables available in all models
        vars_available = [
            v for v in self.vars
            if all(fc.has(v) for fc in forecasts.values())
        ]
        if not vars_available:
            logger.warning("[EnsembleDiag] no variable is available in all models")
            vars_available = self.vars  # fallback: allow some models to be missing

        result = DiagnosticResult(
            models=models,
            lead_h=lead_h,
            vars_computed=vars_available,
        )

        for var in vars_available:
            # 1. Interpolate to the common statistics grid
            interp_fields = {}
            for model in models:
                fc = forecasts[model]
                if not fc.has(var):
                    continue
                arr_stat = self._regrid(fc.get(var), fc.lat, fc.lon)
                if arr_stat is not None:
                    interp_fields[model] = arr_stat

            if len(interp_fields) < 1:
                continue

            result.fields[var] = interp_fields
            active_models = list(interp_fields.keys())
            stack = np.stack(
                [interp_fields[m] for m in active_models], axis=0
            )  # (N, 91, 180)

            # 2. Ensemble mean and spread
            emean = stack.mean(axis=0)
            spread = stack.std(axis=0, ddof=0)
            result.emean[var] = emean.astype(np.float32)
            result.spread[var] = spread.astype(np.float32)

            # 3. Per-model deviation
            result.deviation[var] = {
                m: (interp_fields[m] - emean).astype(np.float32)
                for m in active_models
            }

            # 4. Inter-model correlation matrix (computed on the flattened stats grid)
            flat = stack.reshape(len(active_models), -1).astype(np.float64)
            flat -= flat.mean(axis=1, keepdims=True)
            norms = np.linalg.norm(flat, axis=1, keepdims=True)
            norms = np.maximum(norms, 1e-12)
            flat_norm = flat / norms
            result.correlation[var] = (flat_norm @ flat_norm.T).astype(np.float32)

            # 5. Per-region statistics
            result.region_stats[var] = self._compute_region_stats(
                var=var,
                active_models=active_models,
                interp_fields=interp_fields,
                emean=emean,
                spread=spread,
            )

        return result

    # ------------------------------------------------------------------
    # Text summary (for use in Qwen prompts)
    # ------------------------------------------------------------------

    def to_text(
        self,
        result: DiagnosticResult,
        regions: Optional[List[str]] = None,
    ) -> str:
        """Format diagnostic results as structured text readable by Qwen (~800-1200 tokens)."""
        regions = regions or ["Global", "NH", "Tropics", "EU", "NA", "EA"]
        lines = []

        # Header
        lines.append(
            f"[EnsembleDiag] lead_h={result.lead_h}h  models={result.n_models}"
        )
        lines.append("")

        for var in result.vars_computed:
            if var not in result.region_stats:
                continue
            lines.append(f"## {var.upper()}")

            for reg_name in regions:
                if reg_name not in result.region_stats[var]:
                    continue
                rs = result.region_stats[var][reg_name]
                lines.append(
                    f"  [{reg_name}] "
                    f"emean={rs.emean_areal:.2f}  "
                    f"spread={rs.spread_areal:.2f}  "
                    f"spread/|emean|={rs.spread_areal / max(abs(rs.emean_areal), 1e-6):.3f}"
                )
                # Per-model deviations
                devs = sorted(
                    rs.model_dev_areal.items(),
                    key=lambda kv: abs(kv[1]),
                    reverse=True,
                )
                for m, dev in devs:
                    marker = " <- outlier" if m == rs.outlier_model else ""
                    lines.append(
                        f"    {m:12s}: val={rs.model_areal.get(m, float('nan')):.2f}  "
                        f"dev={dev:+.2f}{marker}"
                    )
            lines.append("")

        # Outlier model summary
        outliers = self._summarize_outliers(result, regions)
        if outliers:
            lines.append("## Outlier Model Diagnostics")
            for item in outliers:
                lines.append(f"  {item}")
            lines.append("")

        # Model consistency summary
        consistency = self._summarize_consistency(result)
        if consistency:
            lines.append("## Model Consistency")
            for item in consistency:
                lines.append(f"  {item}")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Internal methods
    # ------------------------------------------------------------------

    def _regrid(
        self,
        arr: np.ndarray,
        src_lat: np.ndarray,
        src_lon: np.ndarray,
    ) -> Optional[np.ndarray]:
        """
        Bilinearly interpolate a (H, W) array to the common statistics grid (91, 180).

        Handles two common source resolutions:
        - 721×1440 (0.25°): downsampling
        - 128×256  (1.4°):  close to target resolution, direct interpolation
        """
        # If the grid already matches the target (tolerance ±0.01°), return as-is
        if (
            arr.shape == (len(self.stat_lat), len(self.stat_lon))
            and abs(src_lat[0] - self.stat_lat[0]) < 0.1
        ):
            return arr.astype(np.float32)

        # Ensure latitude is descending (required by RegularGridInterpolator)
        if src_lat[0] < src_lat[-1]:
            src_lat = src_lat[::-1]
            arr = arr[::-1, :]

        # Clip latitude to valid range [-90, 90]
        src_lat = np.clip(src_lat.astype(np.float64), -90.0, 90.0)
        src_lon = src_lon.astype(np.float64)

        try:
            interp = RegularGridInterpolator(
                (src_lat, src_lon),
                arr.astype(np.float64),
                method="linear",
                bounds_error=False,
                fill_value=None,  # extrapolate using nearest value
            )
            pts_lat = self.stat_lat.astype(np.float64)
            pts_lon = self.stat_lon.astype(np.float64)
            lon2d, lat2d = np.meshgrid(pts_lon, pts_lat)
            pts = np.column_stack([lat2d.ravel(), lon2d.ravel()])
            return interp(pts).reshape(len(self.stat_lat), len(self.stat_lon)).astype(np.float32)
        except Exception as e:
            logger.error("[EnsembleDiag] interpolation failed: %s", e)
            return None

    def _compute_region_stats(
        self,
        var: str,
        active_models: List[str],
        interp_fields: Dict[str, np.ndarray],
        emean: np.ndarray,
        spread: np.ndarray,
    ) -> Dict[str, RegionStats]:
        """Compute area-weighted statistics for each region."""
        stats: Dict[str, RegionStats] = {}

        for reg_name, (lat_min, lat_max, lon_min, lon_max) in REGIONS.items():
            mask = self._region_mask(lat_min, lat_max, lon_min, lon_max)
            w = _LAT_W_1D[:, None] * mask  # (91, 180) weighted mask
            w_sum = w.sum()
            if w_sum < 1e-9:
                continue

            def wavg(field: np.ndarray) -> float:
                return float((field * w).sum() / w_sum)

            emean_val = wavg(emean)
            spread_val = wavg(spread)

            model_areal = {m: wavg(interp_fields[m]) for m in active_models}
            model_dev = {
                m: wavg(interp_fields[m] - emean)
                for m in active_models
            }

            # Find the model with the largest deviation (outlier)
            outlier = max(model_dev, key=lambda m: abs(model_dev[m]))
            outlier_dev = model_dev[outlier]

            stats[reg_name] = RegionStats(
                region=reg_name,
                variable=var,
                n_models=len(active_models),
                emean_areal=emean_val,
                spread_areal=spread_val,
                model_areal=model_areal,
                model_dev_areal=model_dev,
                outlier_model=outlier if abs(outlier_dev) > 1e-6 else None,
                outlier_dev=outlier_dev,
            )

        return stats

    def _region_mask(
        self,
        lat_min: float, lat_max: float,
        lon_min: float, lon_max: float,
    ) -> np.ndarray:
        """Return a (91, 180) boolean mask, handling longitude wrap-around at 360°."""
        lat_mask = (self.stat_lat >= lat_min) & (self.stat_lat <= lat_max)  # (91,)

        # Normalize lon_min/lon_max to [0, 360)
        lon_min_n = lon_min % 360.0
        lon_max_n = lon_max % 360.0

        if lon_max - lon_min >= 359.9:
            # Full longitude band
            lon_mask = np.ones(len(self.stat_lon), dtype=bool)
        elif lon_max_n > lon_min_n:
            lon_mask = (self.stat_lon >= lon_min_n) & (self.stat_lon <= lon_max_n)
        else:
            # Crosses the 0°/360° boundary
            lon_mask = (self.stat_lon >= lon_min_n) | (self.stat_lon <= lon_max_n)

        return lat_mask[:, None] & lon_mask[None, :]  # (91, 180)

    def _summarize_outliers(
        self,
        result: DiagnosticResult,
        regions: List[str],
    ) -> List[str]:
        """Extract a cross-variable summary of outlier models."""
        # Count how many var×region combinations each model is the outlier in
        from collections import defaultdict
        counts: Dict[str, int] = defaultdict(int)
        details: Dict[str, List[str]] = defaultdict(list)

        for var in result.vars_computed:
            if var not in result.region_stats:
                continue
            for reg in regions:
                rs = result.region_stats[var].get(reg)
                if rs is None or rs.outlier_model is None:
                    continue
                if abs(rs.outlier_dev) > 0.05 * max(abs(rs.emean_areal), 1.0):
                    counts[rs.outlier_model] += 1
                    details[rs.outlier_model].append(
                        f"{var}/{reg}(dev={rs.outlier_dev:+.2f})"
                    )

        lines = []
        for model, cnt in sorted(counts.items(), key=lambda x: -x[1]):
            if cnt >= 2:
                lines.append(
                    f"{model}: largest deviation in {cnt} var×region combinations "
                    f"— {', '.join(details[model][:3])}"
                    + ("..." if cnt > 3 else "")
                )
        return lines

    def _summarize_consistency(
        self,
        result: DiagnosticResult,
    ) -> List[str]:
        """Provide a brief description of inter-model consistency."""
        lines = []
        for var in result.vars_computed:
            if var not in result.correlation:
                continue
            corr = result.correlation[var]
            n = len(result.models)
            # Average off-diagonal correlation
            if n < 2:
                continue
            off_diag = corr[np.triu_indices(n, k=1)]
            avg_corr = float(off_diag.mean())
            lines.append(
                f"{var.upper()}: mean inter-model correlation r={avg_corr:.3f}"
                + (" (highly consistent)" if avg_corr > 0.95 else
                   " (moderately consistent)" if avg_corr > 0.80 else
                   " (low consistency / high uncertainty)")
            )
        return lines


# ---------------------------------------------------------------------------
# DiagnosticResult helper property
# ---------------------------------------------------------------------------

@property
def _n_models(self: DiagnosticResult) -> int:
    return len(self.models)

DiagnosticResult.n_models = property(lambda self: len(self.models))
