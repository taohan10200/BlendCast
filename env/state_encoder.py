"""
env/state_encoder.py
====================
Compresses forecast grid data from 7 models into structured text observations
readable by an LLM.

Output format (~2500–4000 tokens):
  A. Forecast context header
  B. Variable statistics table (key variables × regions × models)
  C. Vertical profile summary
  D. Model consistency diagnostics
  E. Historical skill hints

Design principles:
- Maximise information density; minimise redundancy
- All numbers rounded to 2 decimal places
- Handles missing variables (some models do not output t2m/msl)
"""

from __future__ import annotations

import math
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

from .model_cache import ModelForecast, _STD_LAT, _STD_LON, _STD_H, _STD_W

logger = logging.getLogger(__name__)

_SEASONS = {
    (12, 1, 2):  "DJF (NH winter)",
    (3, 4, 5):   "MAM (NH spring)",
    (6, 7, 8):   "JJA (NH summer)",
    (9, 10, 11): "SON (NH autumn)",
}


def _get_season(dt: datetime) -> str:
    m = dt.month
    for months, label in _SEASONS.items():
        if m in months:
            return label
    return "unknown"


def _lat_weights_1d(lat: np.ndarray) -> np.ndarray:
    w = np.cos(np.deg2rad(lat))
    w = np.clip(w, 0.0, None)
    return w / (w.mean() + 1e-12)


def _weighted_mean(arr: np.ndarray, w2d: np.ndarray) -> float:
    return float(np.sum(w2d * arr) / np.sum(w2d))


def _weighted_std(arr: np.ndarray, w2d: np.ndarray) -> float:
    mu = _weighted_mean(arr, w2d)
    var = _weighted_mean((arr - mu) ** 2, w2d)
    return float(math.sqrt(max(var, 0.0)))


def _extract_region_mask(lat: np.ndarray, lon: np.ndarray, region_cfg: dict) -> np.ndarray:
    """Return an (H,W) boolean mask; True where the grid point lies inside the region."""
    lat2d = lat[:, None] * np.ones((1, len(lon)))
    lon2d = np.ones((len(lat), 1)) * lon[None, :]

    lat_ok = (lat2d >= region_cfg["lat_min"]) & (lat2d <= region_cfg["lat_max"])

    if region_cfg.get("wrap_lon", False):
        lon_ok = (lon2d >= region_cfg["lon_min"]) | (lon2d <= region_cfg["lon_max"])
    else:
        lon_ok = (lon2d >= region_cfg["lon_min"]) & (lon2d <= region_cfg["lon_max"])

    return lat_ok & lon_ok


# Coastline overlay cache (keyed by target_size) to avoid re-running cartopy for every image
_COASTLINE_OVERLAY_CACHE: Dict[Tuple[int, int], "PIL.Image.Image"] = {}


def _build_coastline_overlay(target_size: Tuple[int, int]) -> "PIL.Image.Image":
    """
    Render a one-time coastline + graticule overlay (RGBA, transparent background) using cartopy.

    Generated only on the first call; subsequent calls return from _COASTLINE_OVERLAY_CACHE.
    """
    if target_size in _COASTLINE_OVERLAY_CACHE:
        return _COASTLINE_OVERLAY_CACHE[target_size]

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as _plt
        import cartopy.crs as _ccrs
        import cartopy.feature as _cfeature
        from PIL import Image as _PIL_Image
        import io as _io

        w_out, h_out = target_size
        dpi = 80
        fig = _plt.figure(figsize=(w_out / dpi, h_out / dpi), dpi=dpi)
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], projection=_ccrs.PlateCarree())
        ax.set_global()

        # Transparent background
        fig.patch.set_alpha(0.0)
        ax.patch.set_alpha(0.0)

        # Coastlines: white thin lines, 0.6pt, 0.8 opacity
        ax.add_feature(
            _cfeature.COASTLINE,
            linewidth=0.6,
            edgecolor="white",
            alpha=0.8,
            zorder=10,
        )
        # 60°/30° graticule: light white dotted lines
        ax.gridlines(
            xlocs=range(-180, 181, 60),
            ylocs=range(-90, 91, 30),
            linewidth=0.3,
            color="white",
            alpha=0.35,
            draw_labels=False,
            zorder=9,
        )
        ax.axis("off")

        buf = _io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, transparent=True)
        _plt.close(fig)
        buf.seek(0)
        overlay = _PIL_Image.open(buf).convert("RGBA")
        if overlay.size != (w_out, h_out):
            overlay = overlay.resize((w_out, h_out), _PIL_Image.BILINEAR)

        _COASTLINE_OVERLAY_CACHE[target_size] = overlay
        logger.info(
            "coastline overlay generated: size=%s, mode=%s", overlay.size, overlay.mode
        )
        return overlay

    except Exception as exc:  # silently skip if cartopy/proj is unavailable
        logger.warning("cartopy coastline generation failed (overlay will be skipped): %s", exc)
        from PIL import Image as _PIL_Image
        empty = _PIL_Image.new("RGBA", target_size, (0, 0, 0, 0))
        _COASTLINE_OVERLAY_CACHE[target_size] = empty
        return empty


class StateEncoder:
    """
    Converts multi-model forecasts into structured text observations.

    Usage::

        encoder = StateEncoder(cfg_root=Path("..."))
        obs_text = encoder.encode(
            init_time=datetime(2025, 8, 20, 12),
            lead_h=120,
            forecasts=model_cache.load_forecasts(init_time, lead_h),
            current_weights={"pangu": 0.2, ...},   # current ensemble weights
        )
    """

    KEY_VARS = ["z_500", "z_250", "t_850", "t_500", "u_500", "v_500", "t2m", "msl"]
    PROFILE_VARS = ["z", "t"]
    PROFILE_LEVELS = [50, 200, 500, 850, 1000]

    def __init__(self, cfg_root: Path, max_tokens: int = 4000):
        self.cfg_root = cfg_root
        self.max_tokens = max_tokens
        self._load_configs()

    def _load_configs(self) -> None:
        with open(self.cfg_root / "configs" / "regions.yaml") as f:
            self.regions_cfg: dict = yaml.safe_load(f)["regions"]

        with open(self.cfg_root / "configs" / "model_metadata.yaml") as f:
            meta = yaml.safe_load(f)
        self.skill_rank: dict = meta.get("skill_rank", {})
        self.known_biases: dict = meta.get("known_biases", {})
        self.var_support: dict = meta.get("variable_support", {})

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def encode(
        self,
        init_time: datetime,
        lead_h: int,
        forecasts: Dict[str, ModelForecast],
        current_weights: Optional[Dict[str, float]] = None,
        step_history: Optional[List[dict]] = None,
    ) -> str:
        """
        Generate the complete LLM observation text.

        Parameters
        ----------
        init_time      : initialisation time
        lead_h         : forecast lead time (hours)
        forecasts      : {model_name → ModelForecast} (standard-grid data)
        current_weights: current ensemble weights (from the previous tool call)
        step_history   : history of tool calls (for multi-turn dialogue)
        """
        valid_time = init_time + timedelta(hours=lead_h)
        season = _get_season(valid_time)
        model_list = sorted(forecasts.keys())

        sections = []

        # A. Header
        sections.append(self._section_header(init_time, lead_h, valid_time, season, model_list))

        # B. Variable statistics table
        sections.append(self._section_stats_table(forecasts, model_list))

        # C. Model consistency diagnostics
        sections.append(self._section_consensus(forecasts, model_list))

        # D. Historical skill hints
        sections.append(self._section_skill_hints(lead_h, model_list))

        # E. Current state (if step history exists)
        if current_weights:
            sections.append(self._section_current_state(current_weights, step_history or []))

        obs = "\n\n".join(s for s in sections if s)
        return obs

    # ------------------------------------------------------------------
    # A. Forecast context header
    # ------------------------------------------------------------------

    def _section_header(
        self,
        init_time: datetime,
        lead_h: int,
        valid_time: datetime,
        season: str,
        model_list: List[str],
    ) -> str:
        return (
            "=== Forecast Context ===\n"
            f"Init time:    {init_time.strftime('%Y-%m-%d %H:00 UTC')}\n"
            f"Lead time:    +{lead_h}h ({lead_h//24}d {lead_h%24}h)\n"
            f"Valid time:   {valid_time.strftime('%Y-%m-%d %H:00 UTC')}\n"
            f"Season:       {season}\n"
            f"Models:       {', '.join(model_list)}"
        )

    # ------------------------------------------------------------------
    # B. Variable statistics table
    # ------------------------------------------------------------------

    def _section_stats_table(
        self,
        forecasts: Dict[str, ModelForecast],
        model_list: List[str],
    ) -> str:
        lines = ["=== Ensemble Statistics (key variables x regions) ==="]

        w1d = _lat_weights_1d(_STD_LAT)
        w2d = w1d[:, None] * np.ones((1, _STD_W), dtype=np.float64)

        for var in self.KEY_VARS:
            # Collect arrays for each model on the standard grid
            model_arrays: Dict[str, np.ndarray] = {}
            for m in model_list:
                arr = forecasts[m].get_std_grid(var) if m in forecasts else None
                if arr is not None:
                    model_arrays[m] = arr.astype(np.float64)

            if not model_arrays:
                lines.append(f"\n  {var}: no model has this variable, skipping")
                continue

            lines.append(f"\n  [{var}]")
            lines.append(f"  {'region':<16} {'ens_mean':>10} {'ens_spread':>12} " +
                         " ".join(f"{m[:8]:>10}" for m in sorted(model_arrays.keys())))

            # Compute ensemble mean field
            arr_stack = np.stack(list(model_arrays.values()), axis=0)  # (N,H,W)
            emean = arr_stack.mean(axis=0)

            for rname, rcfg in self.regions_cfg.items():
                mask = _extract_region_mask(_STD_LAT, _STD_LON, rcfg)
                if mask.sum() == 0:
                    continue

                # Area-weighted statistics within the region
                rw2d = w2d * mask
                rw_total = rw2d.sum()
                if rw_total < 1e-9:
                    continue

                emean_val = float(np.sum(rw2d * emean) / rw_total)
                # Ensemble spread (inter-model standard deviation relative to ensemble mean)
                espread = float(np.sqrt(
                    np.mean([(np.sum(rw2d * (model_arrays[m] - emean)**2) / rw_total)
                             for m in model_arrays])
                ))

                # Per-model deviation (relative to ensemble mean)
                model_biases = {}
                for m in sorted(model_arrays.keys()):
                    b = float(np.sum(rw2d * (model_arrays[m] - emean)) / rw_total)
                    model_biases[m] = b

                bias_str = " ".join(f"{model_biases[m]:>+10.2f}" for m in sorted(model_arrays.keys()))
                lines.append(
                    f"  {rname:<16} {emean_val:>10.2f} {espread:>12.2f} {bias_str}"
                )

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # C. Model consistency diagnostics
    # ------------------------------------------------------------------

    def _section_consensus(
        self,
        forecasts: Dict[str, ModelForecast],
        model_list: List[str],
    ) -> str:
        lines = ["=== Model Consistency Diagnostics ==="]

        w1d = _lat_weights_1d(_STD_LAT)
        w2d = w1d[:, None] * np.ones((1, _STD_W), dtype=np.float64)

        max_spread_info = []  # [(spread, var, region, top2_pair, outlier)]

        for var in ["z_500", "t_850", "t2m"]:
            model_arrays: Dict[str, np.ndarray] = {
                m: forecasts[m].get_std_grid(var).astype(np.float64)
                for m in model_list
                if m in forecasts and forecasts[m].get_std_grid(var) is not None
            }
            if len(model_arrays) < 2:
                continue

            arr_stack = np.stack(list(model_arrays.values()), axis=0)
            emean = arr_stack.mean(axis=0)

            for rname, rcfg in self.regions_cfg.items():
                mask = _extract_region_mask(_STD_LAT, _STD_LON, rcfg)
                rw2d = w2d * mask
                rw_total = rw2d.sum()
                if rw_total < 1e-9:
                    continue

                # Absolute deviation of each model from the ensemble mean (area-averaged)
                model_dev = {
                    m: float(np.sqrt(np.sum(rw2d * (arr - emean)**2) / rw_total))
                    for m, arr in model_arrays.items()
                }
                spread = float(np.sqrt(np.mean([d**2 for d in model_dev.values()])))

                # Outlier model (largest deviation)
                outlier = max(model_dev.items(), key=lambda x: x[1])

                # Consensus pair (the two models with the highest mutual correlation)
                best_pair = None
                best_corr = -1.0
                mnames = sorted(model_arrays.keys())
                for i in range(len(mnames)):
                    for j in range(i + 1, len(mnames)):
                        a = model_arrays[mnames[i]].ravel()
                        b = model_arrays[mnames[j]].ravel()
                        corr = float(np.corrcoef(a, b)[0, 1])
                        if corr > best_corr:
                            best_corr = corr
                            best_pair = (mnames[i], mnames[j])

                max_spread_info.append((spread, var, rname, best_pair, outlier, best_corr))

        if not max_spread_info:
            lines.append("  (insufficient model data for consistency analysis)")
            return "\n".join(lines)

        # Sort by spread, output Top-5
        max_spread_info.sort(key=lambda x: -x[0])
        lines.append(f"  {'variable':<10} {'region':<18} {'ens_spread':>12} {'consensus_pair':<22} {'outlier':<12} {'consensus_corr'}")
        for spread, var, rname, pair, outlier, corr in max_spread_info[:5]:
            pair_str = f"{pair[0]}+{pair[1]}" if pair else "N/A"
            lines.append(
                f"  {var:<10} {rname:<18} {spread:>12.2f} "
                f"{pair_str:<22} {outlier[0]:<12} r={corr:.3f}"
            )

        # Largest-spread summary (for Planner attention)
        top = max_spread_info[0]
        lines.append(
            f"\n  * Largest spread: {top[1]} in {top[2]} "
            f"(std={top[0]:.2f}), outlier: {top[4][0]} (dev+{top[4][1]:.2f}sigma)"
        )

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # D. Historical skill hints
    # ------------------------------------------------------------------

    def _section_skill_hints(self, lead_h: int, model_list: List[str]) -> str:
        lines = ["=== Historical Skill Ranking Hints ==="]

        # Find the nearest lead-time bracket
        lead_keys = {24: "lead_24h", 48: "lead_48h", 72: "lead_72h",
                     120: "lead_120h", 168: "lead_168h", 240: "lead_240h"}
        candidates = [(abs(lead_h - k), v) for k, v in lead_keys.items()]
        lead_key = min(candidates, key=lambda x: x[0])[1]

        for var in ["z_500", "t_850", "t2m"]:
            rank_data = self.skill_rank.get(var, {}).get(lead_key, {})
            if not rank_data:
                continue
            # Filter and sort
            ranked = [(m, r) for m, r in rank_data.items() if r is not None and m in model_list]
            ranked.sort(key=lambda x: x[1])
            rank_str = "  >  ".join(f"{m}({r})" for m, r in ranked)
            lines.append(f"  {var} @+{lead_h}h: {rank_str}")

        lines.append("")
        lines.append("  Known systematic biases (for bias-correction reference):")
        for m in model_list:
            biases = self.known_biases.get(m, {})
            if biases:
                bias_items = [f"{k}:{v}" for k, v in biases.items() if v and v != "near_neutral"]
                if bias_items:
                    lines.append(f"    {m}: {', '.join(bias_items)}")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Image rendering (for multimodal SFT / GRPO)
    # ------------------------------------------------------------------

    @staticmethod
    def render_to_images(
        model_arrays: Dict[str, Dict[str, np.ndarray]],
        target_size: Tuple[int, int] = (240, 121),
        key_vars: Optional[List[str]] = None,
    ) -> Dict[str, Dict[str, "PIL.Image.Image"]]:
        """
        Convert multi-model forecast fields to a collection of PIL images for multimodal LLM input.

        **Numerical normalisation rationale**:
        NWP forecast field values are not in [0, 255] (e.g. z_500 ≈ 55000 m²/s²);
        direct conversion would lose all information. The correct approach is to
        normalise to relative anomalies (in sigma units):

            anomaly_sigma = (model_field - ensemble_mean) / ensemble_std

        Clipped to [-3sigma, +3sigma] and mapped to the RdBu_r colormap (red = positive anomaly,
        blue = negative anomaly). Benefits:
        - Unit-free; comparable across different variables
        - Spatial structure fully preserved (where anomalies are large/small)
        - 3sigma covers >99.7% of the true anomaly range

        For the ensemble spread (spread) image:
            spread_norm = ensemble_std / max(ensemble_std) in [0, 1]
        mapped to the hot colormap (bright = high-spread regions).

        Parameters
        ----------
        model_arrays : {model → {var → (H,W) float32 numpy array}}
        target_size  : (width, height), default (240, 121) ≈ 1.5° resolution
        key_vars     : list of variables to render, default ["z_500","t_850","t2m","msl"]
                       also accepts underscore-free form ["z500","t850","t2m","msl"]

        Returns
        -------
        {var → {"spread": PIL.Image, "{model}_anom": PIL.Image, ...}}
        """
        key_vars = key_vars or ["z_500", "t_850", "t2m", "msl"]
        result: Dict[str, Dict[str, "PIL.Image.Image"]] = {}

        for var in key_vars:
            # Support both "z500" and "z_500" naming conventions
            var_alt = var.replace("_", "")

            # Collect model arrays that have this variable (avoids numpy array truth-value ambiguity)
            arrays: Dict[str, np.ndarray] = {}
            for m, vardict in model_arrays.items():
                arr = vardict.get(var)
                if arr is None:
                    arr = vardict.get(var_alt)
                if arr is not None:
                    arrays[m] = arr.astype(np.float32)

            if len(arrays) < 2:
                continue

            # Different models may have different resolutions (e.g. pangu=1440×721, stormer=other)
            # -> resize everything to target_size before stacking
            from PIL import Image as _PIL_for_resize
            w_ref, h_ref = target_size
            arrays_resized: Dict[str, np.ndarray] = {}
            for m, arr in arrays.items():
                if arr.shape != (h_ref, w_ref):
                    # Normalise to [0,255], PIL bilinear resize, then restore float32 values
                    a_min, a_max = float(arr.min()), float(arr.max())
                    if a_max > a_min:
                        tmp = ((arr - a_min) / (a_max - a_min) * 255).astype(np.uint8)
                        tmp_pil = _PIL_for_resize.fromarray(tmp, mode="L")
                        tmp_pil = tmp_pil.resize((w_ref, h_ref), _PIL_for_resize.BILINEAR)
                        arr = np.array(tmp_pil, dtype=np.float32) / 255.0 * (a_max - a_min) + a_min
                    else:
                        arr = np.full((h_ref, w_ref), a_min, dtype=np.float32)
                arrays_resized[m] = arr

            arr_stack = np.stack(list(arrays_resized.values()), axis=0)   # (N, H, W)
            ens_mean = arr_stack.mean(axis=0)
            ens_std  = arr_stack.std(axis=0)

            # Avoid division by zero: fill zero-variance regions with the global mean std
            global_std = float(ens_std.mean()) or 1.0
            ens_std_safe = np.where(ens_std < 1e-6, global_std, ens_std)

            var_images: Dict[str, "PIL.Image.Image"] = {}

            # 1. Ensemble mean field (emean): shows large-scale circulation background (ridges/troughs)
            #    Normalisation: subtract global mean, divide by spatial std -> [-3, 3], RdBu_r
            #    Physical meaning: red = ridge/warm centre, blue = trough/cold centre; unit-free
            emean_centered = ens_mean - float(ens_mean.mean())
            emean_spatial_std = float(ens_mean.std()) or 1.0
            emean_norm = np.clip(emean_centered / emean_spatial_std, -3.0, 3.0)
            var_images["emean"] = StateEncoder._array_to_image(
                emean_norm, -3.0, 3.0, "RdBu_r", target_size
            )

            # 2. Ensemble spread image: ens_std normalised to [0, 1], hot colormap
            #    Physical meaning: bright = regions of high model disagreement, guides weight assignment
            spread_norm = ens_std / (ens_std.max() + 1e-9)   # [0, 1]
            var_images["spread"] = StateEncoder._array_to_image(
                spread_norm, 0.0, 1.0, "hot", target_size
            )

            # 3. Per-model anomaly images: (model - mean) / std -> [-3sigma, 3sigma], RdBu_r colormap
            #    Physical meaning: deviation from ensemble mean; same colour scale as emean for comparison
            for m, arr in arrays_resized.items():   # use arrays already at uniform resolution
                anom = np.clip((arr - ens_mean) / ens_std_safe, -3.0, 3.0)
                var_images[f"{m}_anom"] = StateEncoder._array_to_image(
                    anom, -3.0, 3.0, "RdBu_r", target_size
                )

            result[var] = var_images

        return result

    @staticmethod
    def _array_to_image(
        data: np.ndarray,
        vmin: float,
        vmax: float,
        cmap_name: str,
        target_size: Tuple[int, int],
    ) -> "PIL.Image.Image":
        """
        Convert a 2D numpy array to a georeferenced colour PIL Image.

        Pipeline:
          1. PIL bilinear downsample to target_size (W, H)
          2. Normalise to [0, 1], apply matplotlib colormap -> RGB uint8
          3. Alpha-composite the pre-rendered coastline + graticule overlay
             (overlay generated by _build_coastline_overlay; cartopy called only once)
        """
        from PIL import Image as _PIL_Image
        import matplotlib.pyplot as _plt
        import matplotlib.colors as _mcolors

        w_out, h_out = target_size

        # --- Step 1: PIL downsampling ---
        scaled = np.clip((data - vmin) / (vmax - vmin + 1e-12), 0.0, 1.0)
        if scaled.shape != (h_out, w_out):
            tmp = _PIL_Image.fromarray((scaled * 255).astype(np.uint8), mode="L")
            tmp = tmp.resize((w_out, h_out), _PIL_Image.BILINEAR)
            scaled = np.array(tmp, dtype=np.float32) / 255.0

        # --- Step 1.5: longitude coordinate shift [0°,360°) -> [-180°,180°) ---
        # NWP native grid:  col 0 = 0°E,   col W//2 = 180°E
        # cartopy PlateCarree extent=[-180,180]: col 0 = -180°W, col W//2 = 0°E
        # np.roll forward by W//2: move 180°E to the leftmost column, aligning with cartopy
        scaled = np.roll(scaled, w_out // 2, axis=1)

        # --- Step 2: colormap mapping ---
        norm     = _mcolors.Normalize(vmin=0.0, vmax=1.0, clip=True)
        colormap = _plt.get_cmap(cmap_name)
        rgba     = colormap(norm(scaled))            # (H, W, 4) float64 [0,1]
        rgb      = (rgba[:, :, :3] * 255).astype(np.uint8)
        base     = _PIL_Image.fromarray(rgb).convert("RGBA")

        # --- Step 3: composite coastlines (cartopy, cached after first call) ---
        overlay = _build_coastline_overlay(target_size)
        base.alpha_composite(overlay)

        return base.convert("RGB")

    # ------------------------------------------------------------------
    # E. Current ensemble state (multi-turn dialogue)
    # ------------------------------------------------------------------

    def _section_current_state(
        self, current_weights: Dict[str, float], step_history: List[dict]
    ) -> str:
        lines = ["=== Current Ensemble State ==="]

        lines.append("  Current ensemble weights:")
        for m, w in sorted(current_weights.items(), key=lambda x: -x[1]):
            bar = "█" * int(w * 20)
            lines.append(f"    {m:<12} {w:.3f}  {bar}")

        if step_history:
            lines.append(f"\n  Steps completed: {len(step_history)}")
            last = step_history[-1]
            lines.append(f"  Last action: {last.get('tool', 'N/A')}")
            if "intermediate_skill" in last:
                lines.append(f"  Last step skill score: {last['intermediate_skill']:+.4f}")

        return "\n".join(lines)
