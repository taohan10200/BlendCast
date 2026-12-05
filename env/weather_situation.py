"""
env/weather_situation.py
=========================
Feature extraction layer sub-module 4: weather situation summary.

Automatically converts the ERA5 initial-condition field into structured text
directly usable by Qwen for inference (plus optional meteorological images).

Contains three components:

1. ClimateIndexComputer — compute climate circulation indices from the ERA5 t₀ field
   Index list: AO, NAO, PNA, Nino3.4, jet-stream axis position/intensity, blocking index
   Computation uses only the ERA5 analysis field at t₀ (no future information needed)

2. SynopticTextGenerator — rule-based template approach (scheme A, baseline)
   Fills indices into conditional templates to produce ~100-200-word situation descriptions

3. ContextImageRenderer — optional meteorological plots (scheme C, requires matplotlib)
   Generates Z500 ensemble overlay + ensemble spread heatmap, 512×256 pixels

Design principles:
- All computations use only the ERA5 analysis field at t₀ (available at inference time)
- Results can be cached offline as JSON (~50 KB/sample for 60,000 samples)
- Image generation is independent of text generation and can be disabled
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Climate index result container
# ---------------------------------------------------------------------------

@dataclass
class ClimateIndices:
    """Climate circulation indices computed from the ERA5 t₀ field."""

    # Circulation indices
    ao: float = float("nan")          # Arctic Oscillation (normalised)
    nao: float = float("nan")         # North Atlantic Oscillation (normalised)
    pna: float = float("nan")         # Pacific-North America pattern (normalised)
    nino34: float = float("nan")      # Nino3.4 SST anomaly (K)

    # Jet stream (per region)
    jet_lat_nh: float = float("nan")  # NH jet-stream axis latitude (latitude of max U200)
    jet_spd_nh: float = float("nan")  # NH jet-stream intensity (m/s)
    jet_lat_eu: float = float("nan")  # European region jet axis latitude
    jet_spd_eu: float = float("nan")  # European region jet intensity
    jet_lat_na: float = float("nan")  # North American region jet axis latitude
    jet_spd_na: float = float("nan")  # North American region jet intensity

    # Blocking
    blocking_idx: float = float("nan")  # Global blocking intensity (normalised)
    blocking_loc: str = "unknown"        # Primary blocking high location description

    # Baroclinicity
    eady_growth: float = float("nan")  # 850-500 hPa meridional temperature gradient (K/1000km)

    # Additional information
    season: str = ""
    hemisphere_flag: str = "NH"  # primary hemisphere of interest

    def is_valid(self) -> bool:
        return not np.isnan(self.ao)

    def to_dict(self) -> Dict[str, float | str]:
        return {
            "AO": self.ao, "NAO": self.nao, "PNA": self.pna,
            "Nino34": self.nino34,
            "jet_lat_NH": self.jet_lat_nh, "jet_spd_NH": self.jet_spd_nh,
            "jet_lat_EU": self.jet_lat_eu, "jet_spd_EU": self.jet_spd_eu,
            "jet_lat_NA": self.jet_lat_na, "jet_spd_NA": self.jet_spd_na,
            "blocking_idx": self.blocking_idx, "blocking_loc": self.blocking_loc,
            "eady_growth": self.eady_growth,
            "season": self.season,
        }


# ---------------------------------------------------------------------------
# Climate index calculator
# ---------------------------------------------------------------------------

class ClimateIndexComputer:
    """
    Compute circulation indices directly from the ERA5 initial-condition field.

    At inference time only the t₀ analysis field is used (no future ERA5 required).
    Climatological means / EOF vectors are computed offline on the training set and
    stored as NPZ files.

    Usage::

        comp = ClimateIndexComputer()
        comp.load_climatology("precomputed/climate_eof.npz")  # optional; improves accuracy
        indices = comp.compute(z500, t850, u200, sst, lat, lon, t0)
    """

    def __init__(self):
        # Offline-computed climatology (optional); simplified methods are used when not loaded
        self._z500_clim: Optional[np.ndarray] = None   # (H, W) monthly climatological mean
        self._ao_eof: Optional[np.ndarray] = None      # (H, W) AO EOF vector
        self._nao_eof: Optional[np.ndarray] = None     # (H, W) NAO EOF vector
        self._pna_eof: Optional[np.ndarray] = None     # (H, W) PNA EOF vector
        self._sst_clim: Optional[np.ndarray] = None    # (H_sst, W_sst) SST climatology

    def load_climatology(self, npz_path: str | Path) -> None:
        """Load pre-computed climatology and EOF modes."""
        data = np.load(npz_path, allow_pickle=False)
        if "z500_clim" in data:
            self._z500_clim = data["z500_clim"]
        if "ao_eof" in data:
            self._ao_eof = data["ao_eof"]
        if "nao_eof" in data:
            self._nao_eof = data["nao_eof"]
        if "pna_eof" in data:
            self._pna_eof = data["pna_eof"]
        if "sst_clim" in data:
            self._sst_clim = data["sst_clim"]
        logger.info("[ClimateIdx] climatology loaded: %s", npz_path)

    def compute(
        self,
        z500: np.ndarray,            # (H, W) Z500 field (m²/s²)
        t850: Optional[np.ndarray],  # (H, W) T850 field (K), may be None
        u200: Optional[np.ndarray],  # (H, W) U200 field (m/s), may be None
        sst: Optional[np.ndarray],   # (H, W) SST field (K), may be None
        lat: np.ndarray,             # (H,) descending
        lon: np.ndarray,             # (W,) [0,360)
        t0: Optional[datetime] = None,
    ) -> ClimateIndices:
        """
        Compute all indices. Missing input fields produce NaN for the corresponding index
        without affecting other calculations.
        """
        idx = ClimateIndices()
        if t0:
            idx.season = self._season(t0)

        # --- Z500 anomaly ---
        z500_anom = self._compute_anomaly(z500, self._z500_clim, lat, lon, t0)

        # --- Circulation indices ---
        if z500_anom is not None:
            idx.ao = self._compute_ao(z500_anom, lat, lon)
            idx.nao = self._compute_nao(z500_anom, lat, lon)
            idx.pna = self._compute_pna(z500_anom, lat, lon)
            idx.blocking_idx, idx.blocking_loc = self._compute_blocking(
                z500_anom, lat, lon
            )

        # --- Jet-stream indices ---
        if u200 is not None:
            idx.jet_lat_nh, idx.jet_spd_nh = self._jet_axis(
                u200, lat, lon, lon_min=0, lon_max=360
            )
            idx.jet_lat_eu, idx.jet_spd_eu = self._jet_axis(
                u200, lat, lon, lon_min=350, lon_max=400
            )
            idx.jet_lat_na, idx.jet_spd_na = self._jet_axis(
                u200, lat, lon, lon_min=230, lon_max=300
            )

        # --- ENSO ---
        if sst is not None:
            idx.nino34 = self._compute_nino34(sst, lat, lon)

        # --- Baroclinicity ---
        if t850 is not None:
            idx.eady_growth = self._compute_eady(t850, lat, lon)

        return idx

    # ------------------------------------------------------------------
    # Individual index computations
    # ------------------------------------------------------------------

    def _compute_anomaly(
        self,
        field: np.ndarray,
        clim: Optional[np.ndarray],
        lat: np.ndarray,
        lon: np.ndarray,
        t0: Optional[datetime],
    ) -> Optional[np.ndarray]:
        """Subtract climatology to obtain the anomaly field. Returns None when no climatology is available."""
        if clim is None:
            # Fallback: subtract the global area-weighted mean (rough anomalisation)
            w = np.cos(np.deg2rad(lat)).clip(0)
            wmean = (field * w[:, None]).sum() / (w.sum() * field.shape[1])
            return field - wmean
        if clim.shape == field.shape:
            return field - clim
        logger.debug("[ClimateIdx] climatology size mismatch, skipping anomalisation")
        return None

    def _compute_ao(
        self, z500_anom: np.ndarray, lat: np.ndarray, lon: np.ndarray
    ) -> float:
        """
        AO index: projection of the Z1000 anomaly field onto the AO EOF.
        Here approximated as the area-weighted mean of Z500 over the Arctic (>60°N).
        If an AO EOF vector is available, the projection method is used instead.
        """
        if self._ao_eof is not None and self._ao_eof.shape == z500_anom.shape:
            w = np.cos(np.deg2rad(lat)).clip(0)
            weighted = z500_anom * w[:, None]
            proj = float((weighted * self._ao_eof).sum())
            return proj / max(abs(proj), 1.0) * np.sign(proj)  # normalise to [-∞, ∞]

        # Simplified approximation: polar region (>65°N) minus mid-latitude (45-60°N) Z500 anomaly mean
        mask_polar = lat >= 65.0
        mask_midlat = (lat >= 45.0) & (lat < 60.0)
        if mask_polar.sum() == 0 or mask_midlat.sum() == 0:
            return float("nan")
        polar_mean = self._area_mean(z500_anom, lat, lon, mask_polar)
        mid_mean = self._area_mean(z500_anom, lat, lon, mask_midlat)
        # AO+ -> polar negative anomaly (strong polar vortex); sign is consistent with classic definition
        raw = (mid_mean - polar_mean) / 100.0  # rough normalisation (1 ≈ 1sigma ~ 100 m²/s²)
        return float(np.clip(raw, -5.0, 5.0))

    def _compute_nao(
        self, z500_anom: np.ndarray, lat: np.ndarray, lon: np.ndarray
    ) -> float:
        """
        NAO index: north-south Z500 gradient over the North Atlantic region.
        High-pressure node (Iceland, ~65°N, 340-360°E) vs low-pressure node (Azores, ~40°N, 330-350°E).
        """
        if self._nao_eof is not None and self._nao_eof.shape == z500_anom.shape:
            w = np.cos(np.deg2rad(lat)).clip(0)
            proj = float((z500_anom * w[:, None] * self._nao_eof).sum())
            return float(np.clip(proj / 300.0, -5.0, 5.0))

        # Simplified: Iceland region vs Azores region Z500 anomaly mean difference
        node_n = self._box_mean(z500_anom, lat, lon, 60.0, 70.0, 340.0, 380.0)
        node_s = self._box_mean(z500_anom, lat, lon, 35.0, 45.0, 320.0, 360.0)
        raw = (node_s - node_n) / 150.0
        return float(np.clip(raw, -5.0, 5.0))

    def _compute_pna(
        self, z500_anom: np.ndarray, lat: np.ndarray, lon: np.ndarray
    ) -> float:
        """PNA index: 4-node teleconnection pattern (Wallace & Gutzler 1981)."""
        if self._pna_eof is not None and self._pna_eof.shape == z500_anom.shape:
            w = np.cos(np.deg2rad(lat)).clip(0)
            proj = float((z500_anom * w[:, None] * self._pna_eof).sum())
            return float(np.clip(proj / 300.0, -5.0, 5.0))

        # 4 PNA nodes (approximate locations)
        n1 = self._box_mean(z500_anom, lat, lon, 15, 25, 170, 200)  # western Pacific
        n2 = self._box_mean(z500_anom, lat, lon, 40, 50, 180, 220)  # eastern Pacific
        n3 = self._box_mean(z500_anom, lat, lon, 45, 60, 235, 255)  # western North America
        n4 = self._box_mean(z500_anom, lat, lon, 25, 35, 270, 290)  # southeastern United States
        raw = (-n1 + n2 - n3 + n4) / 200.0
        return float(np.clip(raw, -5.0, 5.0))

    def _compute_blocking(
        self, z500_anom: np.ndarray, lat: np.ndarray, lon: np.ndarray
    ) -> Tuple[float, str]:
        """
        Blocking index: maximum intensity and location of the positive Z500 anomaly pole (blocking high).

        Uses a simplified Tibaldi-Molteni method:
        in the NH 50-80°N, find longitude bands where the Z500 meridional gradient reverses
        (higher to the north than to the south).
        """
        # Consider only the NH 30-80°N
        lat_mask = (lat >= 30.0) & (lat <= 80.0)
        if lat_mask.sum() < 5:
            return float("nan"), "unknown"

        z_nh = z500_anom[lat_mask, :]
        lat_nh = lat[lat_mask]

        # Find longitude bands near 60°N where the meridional gradient (d Z500 / d lat) reverses
        idx_60 = np.argmin(abs(lat_nh - 60.0))
        idx_40 = np.argmin(abs(lat_nh - 40.0))
        idx_70 = np.argmin(abs(lat_nh - 70.0))

        if idx_60 <= idx_40 or idx_60 >= len(lat_nh) - 1:
            return float("nan"), "unknown"

        ghgn = z_nh[idx_70, :]  # Z500 @ 70°N
        ghgs = z_nh[idx_40, :]  # Z500 @ 40°N
        # Blocking criterion: GHGN > GHGS (contour reversal)
        blocking_mask = (ghgn - ghgs) > 0  # (W,)
        blocking_intensity = float((ghgn - ghgs)[blocking_mask].max()) if blocking_mask.any() else 0.0

        # Find the strongest blocking location
        if not blocking_mask.any():
            return 0.0, "no significant blocking"

        block_strength = (ghgn - ghgs)
        max_lon_idx = int(np.argmax(block_strength))
        max_lon = float(lon[max_lon_idx])

        # Determine the region
        if 350 <= max_lon or max_lon <= 40:
            loc = "Europe/North Atlantic"
        elif 40 < max_lon <= 130:
            loc = "Urals/Siberia"
        elif 130 < max_lon <= 200:
            loc = "East Asia/western Pacific"
        else:
            loc = "Pacific"

        # Normalise intensity (200 m²/s² = 1sigma)
        idx_normalized = float(np.clip(blocking_intensity / 200.0, 0.0, 5.0))
        return idx_normalized, loc

    def _compute_nino34(
        self, sst: np.ndarray, lat: np.ndarray, lon: np.ndarray
    ) -> float:
        """Nino3.4 index: SST anomaly over the tropical Pacific 5°S-5°N, 170°W-120°W."""
        val = self._box_mean(sst, lat, lon, -5.0, 5.0, 190.0, 240.0)
        if self._sst_clim is not None and self._sst_clim.shape == sst.shape:
            clim_val = self._box_mean(
                self._sst_clim, lat, lon, -5.0, 5.0, 190.0, 240.0
            )
            return float(val - clim_val)
        # No climatology available: subtract tropical mean as a rough anomalisation
        trop_mask = (lat >= -20.0) & (lat <= 20.0)
        if trop_mask.sum() == 0:
            return float("nan")
        trop_mean = self._area_mean(sst, lat, lon, trop_mask)
        return float(val - trop_mean)

    def _compute_eady(
        self, t850: np.ndarray, lat: np.ndarray, lon: np.ndarray
    ) -> float:
        """
        Approximate baroclinic growth rate: meridional temperature gradient at 850 hPa,
        30°N-70°N (K/1000km).
        """
        mask_n = (lat >= 50.0) & (lat <= 70.0)
        mask_s = (lat >= 30.0) & (lat <= 50.0)
        if mask_n.sum() == 0 or mask_s.sum() == 0:
            return float("nan")
        t_n = float(t850[mask_n, :].mean())
        t_s = float(t850[mask_s, :].mean())
        # Approximate meridional distance (20° latitude ~ 2220 km)
        dt_dy = (t_n - t_s) / 2220.0 * 1000.0  # K/1000km
        return float(dt_dy)

    # ------------------------------------------------------------------
    # Utility methods
    # ------------------------------------------------------------------

    def _area_mean(
        self,
        field: np.ndarray,
        lat: np.ndarray,
        lon: np.ndarray,
        lat_mask: np.ndarray,
    ) -> float:
        w = np.cos(np.deg2rad(lat[lat_mask])).clip(0)
        sub = field[lat_mask, :]
        return float((sub * w[:, None]).sum() / (w.sum() * field.shape[1] + 1e-12))

    def _box_mean(
        self,
        field: np.ndarray,
        lat: np.ndarray,
        lon: np.ndarray,
        lat_min: float, lat_max: float,
        lon_min: float, lon_max: float,
    ) -> float:
        lat_mask = (lat >= lat_min) & (lat <= lat_max)
        lon_min_n = lon_min % 360.0
        lon_max_n = lon_max % 360.0
        if lon_max - lon_min >= 359.9:
            lon_mask = np.ones(len(lon), dtype=bool)
        elif lon_max_n > lon_min_n:
            lon_mask = (lon >= lon_min_n) & (lon <= lon_max_n)
        else:
            lon_mask = (lon >= lon_min_n) | (lon <= lon_max_n)

        if lat_mask.sum() == 0 or lon_mask.sum() == 0:
            return float("nan")
        sub = field[lat_mask, :][:, lon_mask]
        w = np.cos(np.deg2rad(lat[lat_mask])).clip(0)
        return float((sub * w[:, None]).sum() / (w.sum() * lon_mask.sum() + 1e-12))

    @staticmethod
    def _season(t0: datetime) -> str:
        m = t0.month
        if m in (12, 1, 2):
            return "DJF (NH winter)"
        elif m in (3, 4, 5):
            return "MAM (NH spring)"
        elif m in (6, 7, 8):
            return "JJA (NH summer)"
        else:
            return "SON (NH autumn)"

    def _jet_axis(
        self,
        u200: np.ndarray,
        lat: np.ndarray,
        lon: np.ndarray,
        lon_min: float,
        lon_max: float,
    ) -> Tuple[float, float]:
        """Return the latitude and intensity of the U200 maximum wind within the specified longitude band."""
        lon_min_n = lon_min % 360.0
        lon_max_n = lon_max % 360.0
        if lon_max - lon_min >= 359.9:
            lon_mask = np.ones(len(lon), dtype=bool)
        elif lon_max_n > lon_min_n:
            lon_mask = (lon >= lon_min_n) & (lon <= lon_max_n)
        else:
            lon_mask = (lon >= lon_min_n) | (lon <= lon_max_n)

        lat_mask = (lat >= 20.0) & (lat <= 80.0)
        if lat_mask.sum() == 0 or lon_mask.sum() == 0:
            return float("nan"), float("nan")

        u_sub = u200[lat_mask, :][:, lon_mask]
        u_zonal = u_sub.mean(axis=1)
        idx_max = int(np.argmax(u_zonal))
        jet_lat = float(lat[lat_mask][idx_max])
        jet_spd = float(u_zonal[idx_max])
        return jet_lat, jet_spd


# ---------------------------------------------------------------------------
# Rule-based template text generator (scheme A)
# ---------------------------------------------------------------------------

class SynopticTextGenerator:
    """
    Converts circulation indices into weather situation descriptions using conditional rules.

    Fully controllable and reproducible; templates can be reviewed and modified by meteorologists.
    Output is approximately 80-200 words.

    Usage::

        gen = SynopticTextGenerator()
        text = gen.generate(indices)
    """

    def generate(self, idx: ClimateIndices) -> str:
        """Generate a weather situation description."""
        parts = []

        # --- Season ---
        if idx.season:
            parts.append(f"Current season: {idx.season}. ")

        # --- AO ---
        if not np.isnan(idx.ao):
            if idx.ao < -1.5:
                parts.append(
                    f"Strong negative AO phase (AO={idx.ao:.1f}): polar vortex weak and split; "
                    "frequent cold-air outbreaks at mid-to-high latitudes; forecast skill reduced. "
                )
            elif idx.ao > 1.5:
                parts.append(
                    f"Strong positive AO phase (AO=+{idx.ao:.1f}): polar vortex strong and compact; "
                    "zonal westerlies prevail; forecast skill elevated. "
                )
            elif idx.ao < -0.5:
                parts.append(f"Negative AO phase (AO={idx.ao:.1f}): polar vortex slightly weakened. ")
            elif idx.ao > 0.5:
                parts.append(f"Positive AO phase (AO=+{idx.ao:.1f}): polar vortex slightly enhanced. ")

        # --- NAO ---
        if not np.isnan(idx.nao):
            if abs(idx.nao) > 1.0:
                phase = "positive" if idx.nao > 0 else "negative"
                parts.append(
                    f"NAO {phase} phase (NAO={idx.nao:+.1f}): "
                    "weather patterns over Europe are more active. "
                )

        # --- Blocking ---
        if not np.isnan(idx.blocking_idx) and idx.blocking_idx > 0.8:
            parts.append(
                f"Blocking high over {idx.blocking_loc} (intensity +{idx.blocking_idx:.1f}sigma): "
                "forecast skill significantly reduced; ensemble spread expected to be large. "
            )
        elif not np.isnan(idx.blocking_idx) and idx.blocking_idx > 0.4:
            parts.append(
                f"Weak blocking signal over {idx.blocking_loc} (intensity +{idx.blocking_idx:.1f}sigma). "
            )

        # --- ENSO ---
        if not np.isnan(idx.nino34):
            if idx.nino34 > 1.0:
                parts.append(
                    f"El Nino background (Nino3.4=+{idx.nino34:.1f}K): "
                    "enhanced tropical forcing; mid-latitude medium-range forecast skill slightly improved. "
                )
            elif idx.nino34 < -1.0:
                parts.append(
                    f"La Nina background (Nino3.4={idx.nino34:.1f}K): "
                    "suppressed tropical convection; seasonal signals weakened. "
                )
            elif abs(idx.nino34) < 0.5:
                parts.append("ENSO-neutral conditions. ")

        # --- Jet stream ---
        if not np.isnan(idx.jet_lat_nh):
            std_lat = 45.0  # climatological NH jet axis ~45°N
            deviation = idx.jet_lat_nh - std_lat
            if abs(deviation) > 3.0:
                direction = "poleward" if deviation > 0 else "equatorward"
                parts.append(
                    f"NH jet displaced {direction} by {abs(deviation):.0f}° "
                    f"(axis at {idx.jet_lat_nh:.0f}°N, {idx.jet_spd_nh:.0f} m/s). "
                )

        if not np.isnan(idx.jet_lat_eu):
            dev_eu = idx.jet_lat_eu - 45.0
            if abs(dev_eu) > 3.0:
                direction = "poleward" if dev_eu > 0 else "equatorward"
                parts.append(
                    f"European jet displaced {direction} by {abs(dev_eu):.0f}° "
                    f"(axis at {idx.jet_lat_eu:.0f}°N, {idx.jet_spd_eu:.0f} m/s). "
                )

        if not np.isnan(idx.jet_lat_na):
            dev_na = idx.jet_lat_na - 42.0
            if abs(dev_na) > 4.0:
                direction = "poleward" if dev_na > 0 else "equatorward"
                parts.append(
                    f"North American jet displaced {direction} by {abs(dev_na):.0f}° "
                    f"(axis at {idx.jet_lat_na:.0f}°N, {idx.jet_spd_na:.0f} m/s). "
                )

        # --- Baroclinicity ---
        if not np.isnan(idx.eady_growth):
            if abs(idx.eady_growth) > 0.8:
                intensity = "strong" if idx.eady_growth > 0 else "weak"
                parts.append(
                    f"Mid-latitude baroclinicity {intensity} "
                    f"(temperature gradient {idx.eady_growth:+.1f} K/1000km): "
                    "enhanced short-range extratropical cyclone activity expected. "
                )

        if not parts:
            return "Circulation pattern is quiescent with no significant anomalies."

        return "".join(parts)

    def generate_summary_line(self, idx: ClimateIndices) -> str:
        """Generate a single-line situation summary (~50 words; for use at the top of a prompt)."""
        flags = []
        if not np.isnan(idx.ao) and abs(idx.ao) > 1.0:
            flags.append(f"AO={idx.ao:+.1f}")
        if not np.isnan(idx.blocking_idx) and idx.blocking_idx > 0.5:
            flags.append(f"blocking over {idx.blocking_loc} (+{idx.blocking_idx:.1f}sigma)")
        if not np.isnan(idx.nino34) and abs(idx.nino34) > 0.8:
            enso_type = "ElNino" if idx.nino34 > 0 else "LaNina"
            flags.append(f"{enso_type}({idx.nino34:+.1f}K)")
        if not np.isnan(idx.jet_lat_nh):
            flags.append(f"jet at {idx.jet_lat_nh:.0f}°N")
        if not flags:
            return "Quiescent circulation pattern"
        return "; ".join(flags)


# ---------------------------------------------------------------------------
# Optional: meteorological image generator (scheme C, requires matplotlib)
# ---------------------------------------------------------------------------

class ContextImageRenderer:
    """
    Generate 2 standard meteorological plots (512×256 pixels) for Qwen VLM input.

    Plot 1: Z500 ensemble overlay (thin contours per model, colour-coded)
    Plot 2: T+72h ensemble spread spatial distribution heatmap

    Requires matplotlib (optional dependency).
    """

    TARGET_SIZE = (512, 256)  # pixels

    def __init__(self):
        self._mpl_available = self._check_mpl()

    @staticmethod
    def _check_mpl() -> bool:
        try:
            import matplotlib  # noqa: F401
            return True
        except ImportError:
            return False

    def render_z500_ensemble(
        self,
        forecasts: Dict[str, np.ndarray],  # {model → (H, W) Z500 field}
        lat: np.ndarray,
        lon: np.ndarray,
        output_path: str | Path,
        title: str = "Z500 ensemble forecast overlay",
    ) -> Optional[Path]:
        """
        Draw the Z500 ensemble overlay (thin contours per model, colour-coded).

        Returns: save path, or None (when matplotlib is unavailable)
        """
        if not self._mpl_available:
            logger.warning("[ContextImage] matplotlib unavailable, skipping image generation")
            return None

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.colors as mcolors

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        colors = list(mcolors.TABLEAU_COLORS.values())
        lon2d, lat2d = np.meshgrid(lon, lat)

        fig, ax = plt.subplots(figsize=(8, 4), dpi=64)
        fig.patch.set_facecolor("#0d1117")
        ax.set_facecolor("#0d1117")

        for i, (model, z500) in enumerate(forecasts.items()):
            color = colors[i % len(colors)]
            levels = np.arange(5000, 6000, 40) * 10  # m²/s² (geopotential)
            try:
                cs = ax.contour(
                    lon2d, lat2d, z500,
                    levels=levels, colors=[color],
                    linewidths=0.8, alpha=0.85,
                )
                ax.clabel(cs, fmt="%d", fontsize=5, inline=False)
            except Exception:
                pass

        ax.set_xlim(lon.min(), lon.max())
        ax.set_ylim(lat.min(), lat.max())
        ax.set_xlabel("Longitude", color="white", fontsize=7)
        ax.set_ylabel("Latitude", color="white", fontsize=7)
        ax.tick_params(colors="white", labelsize=6)
        for spine in ax.spines.values():
            spine.set_color("gray")

        # Legend
        from matplotlib.lines import Line2D
        legend_handles = [
            Line2D([0], [0], color=colors[i % len(colors)], lw=1.5, label=m)
            for i, m in enumerate(forecasts.keys())
        ]
        ax.legend(
            handles=legend_handles, loc="lower left",
            fontsize=6, framealpha=0.3,
            labelcolor="white", facecolor="#1a1a2e",
        )
        ax.set_title(title, color="white", fontsize=8, pad=4)

        plt.tight_layout(pad=0.5)
        fig.savefig(str(output_path), dpi=64, bbox_inches="tight")
        plt.close(fig)
        logger.debug("[ContextImage] Z500 plot saved: %s", output_path)
        return output_path

    def render_spread_heatmap(
        self,
        spread_field: np.ndarray,   # (H, W) ensemble spread field
        lat: np.ndarray,
        lon: np.ndarray,
        output_path: str | Path,
        variable: str = "Z500",
        lead_h: int = 72,
    ) -> Optional[Path]:
        """Draw the ensemble spread spatial distribution heatmap."""
        if not self._mpl_available:
            return None

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        lon2d, lat2d = np.meshgrid(lon, lat)
        fig, ax = plt.subplots(figsize=(8, 4), dpi=64)
        fig.patch.set_facecolor("#0d1117")
        ax.set_facecolor("#0d1117")

        pcm = ax.pcolormesh(
            lon2d, lat2d, spread_field,
            cmap="YlOrRd", shading="auto",
            vmin=0, vmax=np.percentile(spread_field, 95),
        )
        cb = plt.colorbar(pcm, ax=ax, fraction=0.025, pad=0.02)
        cb.ax.tick_params(labelcolor="white", labelsize=6)
        cb.set_label("Spread", color="white", fontsize=6)

        ax.set_xlim(lon.min(), lon.max())
        ax.set_ylim(lat.min(), lat.max())
        ax.tick_params(colors="white", labelsize=6)
        for spine in ax.spines.values():
            spine.set_color("gray")
        ax.set_title(
            f"{variable} T+{lead_h}h ensemble spread",
            color="white", fontsize=8, pad=4,
        )

        plt.tight_layout(pad=0.5)
        fig.savefig(str(output_path), dpi=64, bbox_inches="tight")
        plt.close(fig)
        logger.debug("[ContextImage] spread plot saved: %s", output_path)
        return output_path
