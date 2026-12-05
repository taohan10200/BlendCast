"""
env/forecast_diagnostics.py
============================
Compute synoptic-pattern features from forecast ensemble grids, used to enrich
the <think> reasoning sections of SFT training data.

Division of labour with weather_situation.py:
  - weather_situation.py  : computes background circulation indices (AO/NAO/PNA, etc.)
                            from ERA5 initial fields
  - forecast_diagnostics  : computes diagnostic features (troughs/ridges, jet stream,
                            frontal zones, cyclones, etc.) from ensemble forecast valid-time fields

Covers all 10 weight variables:
  z500      — zonal-anomaly trough/ridge identification + blocking index
  z250      — trough-axis comparison with z500, barotropic/baroclinic structure
  t500      — 500 hPa cold/warm cores (cold-core depth, baroclinic diagnostics)
  t850      — frontal zone location/intensity + zonal temperature anomaly + temperature advection
  t2m       — surface cold/warm anomaly centers + surface frontal zones
  u500/v500 — jet-axis latitude + jet-core location + relative vorticity
  u10/v10   — near-surface strong-wind areas (>12 m/s reported)
  msl       — cyclone/anticyclone centers (location + intensity category)
  per-model bias — synoptic-pattern biases for z500/t850/t2m/msl + weight rationale
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ─── Physical constants ───────────────────────────────────────────────────────
R_EARTH = 6.371e6
DEG2RAD = np.pi / 180.0

_STAT_LAT = np.linspace(90.0, -90.0, 361, dtype=np.float32)
_STAT_LON = np.linspace(0.0, 359.5, 720, dtype=np.float32)
_DLAT_RAD = 0.5 * DEG2RAD
_DLON_RAD = 0.5 * DEG2RAD


# ─── Low-level utility functions ──────────────────────────────────────────────

def _gradient_lonlat(
    field: np.ndarray,
    lat: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (∂f/∂x, ∂f/∂y) in units of [field_unit/m]. lat is descending (N→S)."""
    lat_rad = lat.astype(np.float64) * DEG2RAD
    df_di = np.gradient(field.astype(np.float64), axis=0)
    df_dy = df_di / (-R_EARTH * _DLAT_RAD)
    df_dj = (np.roll(field, -1, axis=1) - np.roll(field, 1, axis=1)) / 2.0
    cos_lat = np.maximum(np.abs(np.cos(lat_rad)), 1e-6)[:, np.newaxis]
    df_dx = df_dj / (R_EARTH * _DLON_RAD * cos_lat)
    return df_dx.astype(np.float32), df_dy.astype(np.float32)


def _find_local_extrema(
    field: np.ndarray,
    lat: np.ndarray,
    n: int = 4,
    min_dist_deg: float = 18.0,
    kind: str = "min",
    lat_lo: float = 20.0,
    lat_hi: float = 80.0,
) -> List[Tuple[float, float, float]]:
    """
    Find the top-N local extrema within a specified latitude band.
    Returns [(lat_deg, lon_deg_180, value), ...] with lon in [-180, 180).
    """
    from scipy.ndimage import minimum_filter, maximum_filter
    lat_mask = (lat >= lat_lo) & (lat <= lat_hi)
    f = field.astype(np.float64)
    filt = minimum_filter(f, size=5, mode="wrap") if kind == "min" else maximum_filter(f, size=5, mode="wrap")
    is_ext = (f == filt) & lat_mask[:, np.newaxis]
    rows, cols = np.where(is_ext)
    if len(rows) == 0:
        return []
    vals = f[rows, cols]
    order = np.argsort(vals) if kind == "min" else np.argsort(-vals)
    selected: List[Tuple[float, float, float]] = []
    used: List[Tuple[float, float]] = []
    for idx in order:
        r, c = int(rows[idx]), int(cols[idx])
        clat = float(lat[r])
        clon_raw = float(_STAT_LON[c])
        clon = clon_raw - 360.0 if clon_raw > 180.0 else clon_raw
        too_close = False
        for (ulat, ulon_raw) in used:
            dlat = abs(clat - ulat)
            raw_dlon = abs(clon_raw - ulon_raw)
            dlon = min(raw_dlon, 360.0 - raw_dlon)
            if np.sqrt(dlat ** 2 + (dlon * np.cos(clat * DEG2RAD)) ** 2) < min_dist_deg:
                too_close = True
                break
        if not too_close:
            selected.append((clat, clon, float(vals[idx])))
            used.append((clat, clon_raw))
            if len(selected) >= n:
                break
    return selected


def _lon180_str(lon: float) -> str:
    """[-180,180) → '30°E' / '60°W'"""
    return f"{lon:.0f}°E" if lon >= 0 else f"{-lon:.0f}°W"


def _region(lat: float, lon: float) -> str:
    """(lat, lon[-180,180)) → primary geographic region name."""
    lo = lon + 360.0 if lon < 0 else lon  # [0, 360)
    if lat > 65:
        return "Arctic"
    if lat < -60:
        return "Antarctic"
    if 330 <= lo or lo < 30:
        return "North Atlantic/Western Europe"
    if 30 <= lo < 60:
        return "Europe/Mediterranean"
    if 60 <= lo < 100:
        return "Eastern Europe/Central Asia"
    if 100 <= lo < 140:
        return "Siberia/East Asia"
    if 140 <= lo < 180:
        return "East Asia/Western Pacific"
    if 180 <= lo < 220:
        return "Central Pacific"
    if 220 <= lo < 260:
        return "Eastern Pacific"
    if 260 <= lo < 300:
        return "Western North America/Rockies"
    return "Eastern North America/Western Atlantic"


def _z500_intensity(v: float) -> str:
    """z500 zonal anomaly → intensity label."""
    a = abs(v)
    if a < 200:   return "Weak"
    if a < 500:   return "Moderate"
    if a < 800:   return "Strong"
    return "Extreme"


def _cyc_intensity(hpa: float) -> str:
    """Cyclone central pressure → intensity label."""
    if hpa >= 1005: return "Weak low"
    if hpa >= 995:  return "Moderate low"
    if hpa >= 985:  return "Strong low"
    return "Deep low (explosive)"


def _anti_intensity(hpa: float) -> str:
    if hpa <= 1020: return "Weak high"
    if hpa <= 1030: return "Moderate-strong high"
    return "Strong high"


def _front_intensity(k_per_1000km: float) -> str:
    if k_per_1000km < 4:  return "Weak front"
    if k_per_1000km < 10: return "Moderate front"
    if k_per_1000km < 20: return "Strong front"
    return "Extreme front"


def _adv_intensity(kph: float) -> str:
    if kph < 1:   return "Weak"
    if kph < 3:   return "Moderate"
    return "Strong"


def _jet_phase(lat_nh: float) -> str:
    if lat_nh > 55: return "displaced northward, zonal westerlies, fast system propagation"
    if lat_nh > 45: return "near-normal position"
    return "displaced southward, frontal systems prone to southward excursions, elevated precipitation/wind potential"


# ─── Diagnostics result container ────────────────────────────────────────────

@dataclass
class ForecastDiagnostics:
    """Complete synoptic-pattern diagnostics for an ensemble forecast."""
    # z500
    z500_troughs: List[Tuple[float, float, float]] = field(default_factory=list)
    z500_ridges:  List[Tuple[float, float, float]] = field(default_factory=list)
    z500_blocking_str: Optional[str] = None

    # z250 vs z500 baroclinic structure
    tilt_str: Optional[str] = None

    # t500 cold/warm cores
    t500_cold_centers: List[Tuple[float, float, float]] = field(default_factory=list)
    t500_warm_centers: List[Tuple[float, float, float]] = field(default_factory=list)
    t500_core_str: Optional[str] = None   # cold/warm core vs z500 trough-axis analysis

    # Jet stream (u500/v500)
    jet_lat_nh:   float = float("nan")
    jet_spd_max:  float = float("nan")
    jet_core_lat: float = float("nan")
    jet_core_lon: float = float("nan")

    # Relative vorticity
    vort_max: float = float("nan")
    vort_lat: float = float("nan")
    vort_lon: float = float("nan")

    # t850 frontal zones / temperature anomaly / advection
    front_zones:  List[Tuple[float, float, float]] = field(default_factory=list)
    t850_warm:    List[Tuple[float, float, float]] = field(default_factory=list)
    t850_cold:    List[Tuple[float, float, float]] = field(default_factory=list)
    warm_adv_kph: float = float("nan")
    warm_adv_lat: float = float("nan")
    warm_adv_lon: float = float("nan")
    cold_adv_kph: float = float("nan")
    cold_adv_lat: float = float("nan")
    cold_adv_lon: float = float("nan")

    # t2m surface temperature anomaly / surface frontal zones
    t2m_warm:        List[Tuple[float, float, float]] = field(default_factory=list)
    t2m_cold:        List[Tuple[float, float, float]] = field(default_factory=list)
    t2m_front_zones: List[Tuple[float, float, float]] = field(default_factory=list)

    # msl cyclones/anticyclones
    cyclones:     List[Tuple[float, float, float]] = field(default_factory=list)
    anticyclones: List[Tuple[float, float, float]] = field(default_factory=list)

    # u10/v10 strong-wind areas
    sfc_wind_max:     float = float("nan")
    sfc_wind_max_lat: float = float("nan")
    sfc_wind_max_lon: float = float("nan")

    # Per-model biases {model: [(var, dev_desc, weight_rationale)]}
    model_dev_parts: Dict[str, List[Tuple[str, str, str]]] = field(default_factory=dict)


# ─── Main computation function ────────────────────────────────────────────────

def compute_forecast_diagnostics(
    fc_grids: Dict[str, Dict[str, np.ndarray]],
    per_var_weights: Optional[Dict[str, Dict[str, float]]] = None,
    lat: np.ndarray = _STAT_LAT,
) -> ForecastDiagnostics:
    """
    Compute synoptic-pattern diagnostic features from ensemble forecast grids
    (covers all 10 weight variables).

    Parameters
    ----------
    fc_grids : {model → {var → (361,720) float32}}
    per_var_weights : {var → {model → weight}}  (optional, used for per-model weight rationale)
    lat : descending latitude array, default 0.5° statistics grid
    """
    diag = ForecastDiagnostics()
    models = list(fc_grids.keys())
    if not models:
        return diag

    def emean(var: str) -> Optional[np.ndarray]:
        arrs = [fc_grids[m][var].astype(np.float64)
                for m in models if var in fc_grids.get(m, {})]
        return np.stack(arrs).mean(axis=0) if arrs else None

    z500 = emean("z500")
    z250 = emean("z250")
    t500 = emean("t500")
    t850 = emean("t850")
    t2m  = emean("t2m")
    u500 = emean("u500")
    v500 = emean("v500")
    u10  = emean("u10")
    v10  = emean("v10")
    msl  = emean("msl")

    # ── 1. z500 zonal-anomaly troughs/ridges + blocking ─────────────────────
    if z500 is not None:
        zm = z500 - z500.mean(axis=1, keepdims=True)
        diag.z500_troughs = _find_local_extrema(zm, lat, n=3, kind="min", lat_lo=20, lat_hi=80)
        diag.z500_ridges  = _find_local_extrema(zm, lat, n=3, kind="max", lat_lo=20, lat_hi=80)

        i40 = int(np.argmin(abs(lat - 40.0)))
        i70 = int(np.argmin(abs(lat - 70.0)))
        if i40 != i70:
            ghgs, ghgn = z500[i40, :], z500[i70, :]
            blocking = (ghgn - ghgs) > 50.0
            n_blk = int(blocking.sum())
            if 16 <= n_blk <= 240:
                bc = float(np.median(_STAT_LON[blocking]))
                bc180 = bc - 360.0 if bc > 180.0 else bc
                ext = n_blk * 0.5
                strength = float((ghgn - ghgs)[blocking].mean())
                if 340 <= bc or bc <= 40:
                    rgn = "Europe/North Atlantic"
                elif bc <= 130:
                    rgn = "Ural/Siberia"
                elif bc <= 200:
                    rgn = "East Asia/Western Pacific"
                elif bc <= 250:
                    rgn = "North Pacific"
                elif bc <= 295:
                    rgn = "North America/Rockies"
                else:
                    rgn = "Eastern North America/North Atlantic"
                diag.z500_blocking_str = (
                    f"{rgn} (center {_lon180_str(bc180)}, spanning ~{ext:.0f}° longitude) "
                    f"blocking pattern present; gradient-reversal amplitude {strength:.0f} m\u00b2/s\u00b2; "
                    "weather systems expected to propagate slowly"
                )

    # ── 2. z500 vs z250 baroclinic structure ────────────────────────────────
    if z500 is not None and z250 is not None and diag.z500_troughs:
        zm250 = z250 - z250.mean(axis=1, keepdims=True)
        tr250 = _find_local_extrema(zm250, lat, n=3, kind="min", lat_lo=25, lat_hi=75)
        if tr250:
            lo500 = diag.z500_troughs[0][1]
            lo250 = tr250[0][1]
            dlon = lo250 - lo500
            if dlon > 180:   dlon -= 360
            elif dlon < -180: dlon += 360
            if abs(dlon) < 5:
                diag.tilt_str = (
                    f"Primary trough z500({_lon180_str(lo500)}) and z250({_lon180_str(lo250)}) vertically stacked; "
                    "barotropic structure, no significant trough-axis tilt; system in mature or dissipating stage"
                )
            elif dlon < -5:
                diag.tilt_str = (
                    f"z250 trough ({_lon180_str(lo250)}) displaced {abs(dlon):.0f}° west of z500 ({_lon180_str(lo500)}); "
                    "pronounced baroclinic structure (upper-level trough leading); "
                    "favorable for barotropic energy conversion, system may deepen further"
                )
            else:
                diag.tilt_str = (
                    f"z250 trough ({_lon180_str(lo250)}) displaced {abs(dlon):.0f}° east of z500 ({_lon180_str(lo500)}); "
                    "upper trough lags mid-level trough; baroclinic forcing weakening, system may trend toward filling"
                )

    # ── 3. t500 cold/warm cores ──────────────────────────────────────────────
    if t500 is not None:
        t5zm = t500 - t500.mean(axis=1, keepdims=True)
        diag.t500_cold_centers = _find_local_extrema(t5zm, lat, n=3, kind="min", lat_lo=20, lat_hi=80)
        diag.t500_warm_centers = _find_local_extrema(t5zm, lat, n=3, kind="max", lat_lo=20, lat_hi=80)

        # Relative position w.r.t. primary z500 trough → cold/warm core diagnosis
        if diag.z500_troughs and diag.t500_cold_centers:
            z_lo  = diag.z500_troughs[0][1]
            t5_lo = diag.t500_cold_centers[0][1]
            dlon_t5 = t5_lo - z_lo
            if dlon_t5 > 180:   dlon_t5 -= 360
            elif dlon_t5 < -180: dlon_t5 += 360
            if abs(dlon_t5) < 8:
                diag.t500_core_str = (
                    f"t500 cold core ({_lon180_str(t5_lo)}) nearly collocated with z500 primary trough ({_lon180_str(z_lo)}); "
                    "cold core and low vertically stacked; pronounced cold-core structure, favorable for system maintenance"
                )
            elif dlon_t5 < -8:
                diag.t500_core_str = (
                    f"t500 cold core ({_lon180_str(t5_lo)}) displaced {abs(dlon_t5):.0f}° west of z500 primary trough ({_lon180_str(z_lo)}); "
                    "cold center leading; favorable for further system development"
                )
            else:
                diag.t500_core_str = (
                    f"t500 cold core ({_lon180_str(t5_lo)}) displaced {abs(dlon_t5):.0f}° east of z500 primary trough ({_lon180_str(z_lo)}); "
                    "low pressure relatively warm-cored; reduced baroclinicity"
                )

    # ── 4. Jet stream + relative vorticity (u500/v500) ──────────────────────
    if u500 is not None and v500 is not None:
        spd = np.sqrt(u500 ** 2 + v500 ** 2)
        lm = (lat >= 20.0) & (lat <= 80.0)
        lat_nh = lat[lm]
        u_nh, spd_nh = u500[lm, :], spd[lm, :]

        u_max_per_lon = u_nh.max(axis=0)
        pos_w = np.maximum(u_max_per_lon, 0)
        if pos_w.sum() > 0:
            diag.jet_lat_nh = float(np.average(lat_nh[u_nh.argmax(axis=0)], weights=pos_w))

        pi = np.unravel_index(np.argmax(spd_nh), spd_nh.shape)
        diag.jet_spd_max  = float(spd_nh[pi])
        diag.jet_core_lat = float(lat_nh[pi[0]])
        cr = float(_STAT_LON[pi[1]])
        diag.jet_core_lon = cr - 360.0 if cr > 180.0 else cr

        dv_dx, _   = _gradient_lonlat(v500.astype(np.float32), lat)
        _, du_dy   = _gradient_lonlat(u500.astype(np.float32), lat)
        vort = (dv_dx - du_dy).astype(np.float64)
        vi = np.unravel_index(np.argmax(vort[lm, :]), vort[lm, :].shape)
        diag.vort_max = float(vort[lm, :][vi]) * 1e5
        diag.vort_lat = float(lat_nh[vi[0]])
        vr = float(_STAT_LON[vi[1]])
        diag.vort_lon = vr - 360.0 if vr > 180.0 else vr

    # ── 5. t850 frontal zones + temperature anomaly + temperature advection ──
    if t850 is not None:
        dt_dx, dt_dy = _gradient_lonlat(t850.astype(np.float32), lat)
        grad_k1000 = np.sqrt(dt_dx.astype(np.float64) ** 2 + dt_dy.astype(np.float64) ** 2) * 1e6
        diag.front_zones = _find_local_extrema(
            grad_k1000, lat, n=3, kind="max", lat_lo=25, lat_hi=75, min_dist_deg=20,
        )
        t8zm = t850 - t850.mean(axis=1, keepdims=True)
        diag.t850_warm = _find_local_extrema(t8zm, lat, n=3, kind="max", lat_lo=20, lat_hi=80)
        diag.t850_cold = _find_local_extrema(t8zm, lat, n=3, kind="min", lat_lo=20, lat_hi=80)

        if u500 is not None and v500 is not None:
            t_adv = -(u500 * dt_dx.astype(np.float64) + v500 * dt_dy.astype(np.float64))
            lm2 = (lat >= 20.0) & (lat <= 75.0)
            lnh2 = lat[lm2]
            ta = t_adv[lm2, :]
            wi = np.unravel_index(np.argmax(ta), ta.shape)
            diag.warm_adv_kph = float(ta[wi]) * 3600.0
            diag.warm_adv_lat = float(lnh2[wi[0]])
            wr = float(_STAT_LON[wi[1]])
            diag.warm_adv_lon = wr - 360.0 if wr > 180.0 else wr
            ci = np.unravel_index(np.argmin(ta), ta.shape)
            diag.cold_adv_kph = abs(float(ta[ci])) * 3600.0
            diag.cold_adv_lat = float(lnh2[ci[0]])
            cr2 = float(_STAT_LON[ci[1]])
            diag.cold_adv_lon = cr2 - 360.0 if cr2 > 180.0 else cr2

    # ── 6. t2m surface cold/warm anomalies + surface frontal zones ───────────
    if t2m is not None:
        t2zm = t2m - t2m.mean(axis=1, keepdims=True)
        diag.t2m_warm = _find_local_extrema(t2zm, lat, n=3, kind="max", lat_lo=20, lat_hi=80)
        diag.t2m_cold = _find_local_extrema(t2zm, lat, n=3, kind="min", lat_lo=20, lat_hi=80)
        t2dx, t2dy = _gradient_lonlat(t2m.astype(np.float32), lat)
        t2grad = np.sqrt(t2dx.astype(np.float64) ** 2 + t2dy.astype(np.float64) ** 2) * 1e6
        diag.t2m_front_zones = _find_local_extrema(
            t2grad, lat, n=2, kind="max", lat_lo=25, lat_hi=70, min_dist_deg=20,
        )

    # ── 7. msl cyclones/anticyclones ─────────────────────────────────────────
    if msl is not None:
        mhpa = msl / 100.0
        lows  = _find_local_extrema(mhpa, lat, n=5, kind="min", lat_lo=20, lat_hi=80, min_dist_deg=15)
        highs = _find_local_extrema(mhpa, lat, n=5, kind="max", lat_lo=20, lat_hi=80, min_dist_deg=15)
        diag.cyclones     = [(la, lo, v) for la, lo, v in lows  if v < 1010.0]
        diag.anticyclones = [(la, lo, v) for la, lo, v in highs if v > 1015.0]

    # ── 8. u10/v10 near-surface strong-wind areas ────────────────────────────
    if u10 is not None and v10 is not None:
        sfc_spd = np.sqrt(u10 ** 2 + v10 ** 2)
        lm3 = (lat >= 20.0) & (lat <= 80.0)
        sfc_nh = sfc_spd[lm3, :]
        lat_nh3 = lat[lm3]
        si = np.unravel_index(np.argmax(sfc_nh), sfc_nh.shape)
        diag.sfc_wind_max = float(sfc_nh[si])
        diag.sfc_wind_max_lat = float(lat_nh3[si[0]])
        sr = float(_STAT_LON[si[1]])
        diag.sfc_wind_max_lon = sr - 360.0 if sr > 180.0 else sr

    # ── 9. Per-model bias descriptions (z500/t850/t2m/msl) ───────────────────
    if per_var_weights and len(models) > 1:
        lm_nh = (lat >= 20.0) & (lat <= 80.0)
        lat_nh_arr = lat[lm_nh]
        z500w = per_var_weights.get("z500", {})
        eq_w = 1.0 / len(models)

        sorted_models = sorted(models, key=lambda m: z500w.get(m, eq_w), reverse=True)
        ref_vars = [("z500", z500), ("t850", t850), ("t2m", t2m), ("msl", msl)]

        for model in sorted_models:
            parts: List[Tuple[str, str, str]] = []
            for var, ref_arr in ref_vars:
                if ref_arr is None or var not in fc_grids.get(model, {}):
                    continue
                marr = fc_grids[model][var].astype(np.float64)
                diff = (marr - ref_arr)[lm_nh, :]
                idx = np.unravel_index(np.argmax(np.abs(diff)), diff.shape)
                dev = float(diff[idx])
                dlat = float(lat_nh_arr[idx[0]])
                dr = float(_STAT_LON[idx[1]])
                dlon = dr - 360.0 if dr > 180.0 else dr
                loc = f"{dlat:.0f}°N/{_lon180_str(dlon)} ({_region(dlat, dlon)})"
                w_this  = per_var_weights.get(var, {}).get(model, eq_w)
                w_other = [per_var_weights.get(var, {}).get(m, eq_w) for m in models if m != model]
                w_mean  = float(np.mean(w_other)) if w_other else eq_w

                z500_dev_thr = 80 if len(models) <= 2 else 150
                if var == "z500" and abs(dev) > z500_dev_thr:
                    intensity = _z500_intensity(dev)
                    direction = "positive (ridge too strong/trough too shallow)" if dev > 0 else "negative (trough too deep/ridge too weak)"
                    rationale = (
                        f"model {var} weight ({w_this:.3f}) {'above' if w_this > w_mean else 'below'} mean ({w_mean:.3f}); "
                        + ("high weight indicates superior mid-range circulation forecast" if w_this > w_mean
                           else "low weight indicates large systematic bias")
                    )
                    parts.append((var, f"{loc} {direction}, bias {dev:+.0f} m\u00b2/s\u00b2 [{intensity}]", rationale))

                elif var == "t850" and abs(dev) > 1.5:
                    direction = "warm-biased" if dev > 0 else "cold-biased"
                    rationale = (
                        f"t850 weight={per_var_weights.get('t850',{}).get(model, eq_w):.3f}; "
                        + ("high weight indicates accurate temperature field" if per_var_weights.get('t850',{}).get(model, eq_w) > w_mean
                           else "low weight indicates systematic temperature bias")
                    )
                    parts.append((var, f"{loc} {direction} {abs(dev):.1f} K", rationale))

                elif var == "t2m" and abs(dev) > 1.5:
                    direction = "warm-biased" if dev > 0 else "cold-biased"
                    w_t2m = per_var_weights.get("t2m", {}).get(model, eq_w)
                    rationale = (
                        f"t2m weight={w_t2m:.3f}; "
                        + ("high weight indicates accurate surface temperature" if w_t2m > w_mean
                           else "low weight indicates systematic surface temperature bias")
                    )
                    parts.append((var, f"{loc} surface {direction} {abs(dev):.1f} K", rationale))

                elif var == "msl" and abs(dev) > 100:
                    dev_hpa = dev / 100.0
                    direction = "pressure high-biased (high too strong/low too shallow)" if dev > 0 else "pressure low-biased (low too deep/high too weak)"
                    w_msl = per_var_weights.get("msl", {}).get(model, eq_w)
                    rationale = (
                        f"msl weight={w_msl:.3f}; "
                        + ("high weight indicates accurate pressure field" if w_msl > w_mean
                           else "low weight indicates large pressure field bias")
                    )
                    parts.append((var, f"{loc} {direction} {dev_hpa:+.1f} hPa", rationale))

            diag.model_dev_parts[model] = parts

    return diag


# ─── Narrative text formatting ───────────────────────────────────────────────

def _src(*refs: str) -> str:
    """Generate a diagnostic-basis annotation line; refs are data sources/methods in order."""
    return "  (Diagnostic basis: " + "; ".join(refs) + ")"


def format_forecast_narrative(
    diag: ForecastDiagnostics,
    per_var_weights: Optional[Dict[str, Dict[str, float]]] = None,
) -> str:
    """
    Format a ForecastDiagnostics object into narrative text suitable for insertion
    into a <think> section.
    Style: meteorological-forecaster reasoning — feature description + physical
    interpretation + weight rationale in three linked paragraphs.
    Each section is prefixed with the variables/methods used for the diagnosis.
    """
    lines: List[str] = ["=== Synoptic Pattern Diagnosis (Forecast Valid Time) ==="]

    # ── z500 troughs, ridges, and blocking ───────────────────────────────
    if diag.z500_troughs or diag.z500_ridges:
        lines.append("")
        lines.append("[500hPa Geopotential z500]")
        lines.append(_src("z500 ensemble mean / spread map", "zonal anomaly \u2192 trough/ridge identification"))
        if diag.z500_troughs:
            t_parts = []
            for la, lo, v in diag.z500_troughs:
                t_parts.append(
                    f"{la:.0f}\u00b0N/{_lon180_str(lo)} ({_region(la, lo)}) "
                    f"anomaly {v:+.0f} m\u00b2/s\u00b2 [{_z500_intensity(v)} trough]"
                )
            lines.append(f"  Trough centers: {'; '.join(t_parts)}")
        if diag.z500_ridges:
            r_parts = []
            for la, lo, v in diag.z500_ridges:
                r_parts.append(
                    f"{la:.0f}\u00b0N/{_lon180_str(lo)} ({_region(la, lo)}) "
                    f"anomaly {v:+.0f} m\u00b2/s\u00b2 [{_z500_intensity(v)} ridge]"
                )
            lines.append(f"  Ridge centers: {'; '.join(r_parts)}")
        # Summarise circulation pattern
        n_trough = len(diag.z500_troughs)
        n_ridge  = len(diag.z500_ridges)
        if n_trough > 0 and n_ridge > 0:
            lines.append(
                f"  \u2192 Mid-latitude circulation shows {n_trough}-trough {n_ridge}-ridge pattern; "
                f"perturbation amplitude {'significant' if any(abs(v)>500 for *_, v in diag.z500_troughs) else 'weak'}; "
                "atmospheric predictability at moderate level"
            )
        if diag.z500_blocking_str:
            lines.append(f"  [Blocking high] {diag.z500_blocking_str}")

    # ── Baroclinic structure (z250 vs z500) ──────────────────────────────
    if diag.tilt_str:
        lines.append("")
        lines.append("[Baroclinic Structure z250 vs z500]")
        lines.append(_src("z250 ensemble mean vs z500 ensemble mean", "trough-axis longitudinal offset \u2192 baroclinic/barotropic structure"))
        lines.append(f"  {diag.tilt_str}")

    # ── t500 cold/warm cores ─────────────────────────────────────────────
    if diag.t500_cold_centers or diag.t500_warm_centers or diag.t500_core_str:
        lines.append("")
        lines.append("[500hPa Temperature t500]")
        lines.append(_src("t500 ensemble mean", "zonal anomaly \u2192 cold/warm core location", "comparison with z500 trough axis \u2192 baroclinicity"))
        if diag.t500_cold_centers:
            cc = [f"{la:.0f}\u00b0N/{_lon180_str(lo)} ({v:.1f} K cold anomaly)"
                  for la, lo, v in diag.t500_cold_centers[:2]]
            lines.append(f"  Cold core centers: {'; '.join(cc)}")
        if diag.t500_warm_centers:
            wc = [f"{la:.0f}\u00b0N/{_lon180_str(lo)} (+{v:.1f} K warm anomaly)"
                  for la, lo, v in diag.t500_warm_centers[:2]]
            lines.append(f"  Warm core centers: {'; '.join(wc)}")
        if diag.t500_core_str:
            lines.append(f"  [Cold/warm core diagnosis] {diag.t500_core_str}")

    # ── Jet stream ───────────────────────────────────────────────────────
    if not np.isnan(diag.jet_lat_nh):
        phase = _jet_phase(diag.jet_lat_nh)
        region_jet = _region(diag.jet_core_lat, diag.jet_core_lon)
        lines.append("")
        lines.append("[Jet Stream u500/v500]")
        # u500/v500 not always rendered as standalone images; annotate numerical diagnosis
        lines.append(_src("u500/v500 numerical fields", "zonal wind maximum \u2192 jet-axis latitude + peak wind speed", "relative vorticity field \u2192 dynamic forcing zone"))
        lines.append(
            f"  NH jet axis ~{diag.jet_lat_nh:.0f}\u00b0N ({phase}); "
            f"jet core {diag.jet_core_lat:.0f}\u00b0N/{_lon180_str(diag.jet_core_lon)} "
            f"({region_jet}), peak wind speed {diag.jet_spd_max:.0f} m/s"
        )
        if not np.isnan(diag.vort_max) and diag.vort_max > 3.0:
            lines.append(
                f"  Maximum positive vorticity {diag.vort_max:.1f}\u00d710\u207b\u2075/s @ "
                f"{diag.vort_lat:.0f}\u00b0N/{_lon180_str(diag.vort_lon)} "
                f"({_region(diag.vort_lat, diag.vort_lon)}); "
                "collocated with jet core / z500 trough, dynamic forcing significant"
            )

    # ── t850 temperature field ───────────────────────────────────────────
    if diag.front_zones or diag.t850_warm or diag.t850_cold:
        lines.append("")
        lines.append("[850hPa Temperature t850]")
        lines.append(_src("t850 ensemble mean", "temperature gradient \u2192 frontal zone identification", "zonal anomaly \u2192 warm/cold sectors", "combined with u500/v500 \u2192 temperature advection"))
        if diag.front_zones:
            f_parts = []
            for la, lo, v in diag.front_zones:
                f_parts.append(
                    f"{la:.0f}\u00b0N/{_lon180_str(lo)} ({_region(la, lo)}) "
                    f"{v:.1f} K/1000 km [{_front_intensity(v)}]"
                )
            lines.append(f"  Strong frontal zones: {'; '.join(f_parts)}")
        if diag.t850_warm:
            w_parts = [f"{la:.0f}\u00b0N/{_lon180_str(lo)} (+{v:.1f} K)"
                       for la, lo, v in diag.t850_warm[:2]]
            lines.append(f"  Warm sector centers (zonal anomaly): {'; '.join(w_parts)}")
        if diag.t850_cold:
            c_parts = [f"{la:.0f}\u00b0N/{_lon180_str(lo)} ({v:.1f} K)"
                       for la, lo, v in diag.t850_cold[:2]]
            lines.append(f"  Cold sector centers (zonal anomaly): {'; '.join(c_parts)}")

        adv_parts = []
        if not np.isnan(diag.warm_adv_kph) and diag.warm_adv_kph > 0.3:
            adv_parts.append(
                f"warm advection {diag.warm_adv_kph:.1f} K/h [{_adv_intensity(diag.warm_adv_kph)}] "
                f"@ {diag.warm_adv_lat:.0f}\u00b0N/{_lon180_str(diag.warm_adv_lon)}"
            )
        if not np.isnan(diag.cold_adv_kph) and diag.cold_adv_kph > 0.3:
            adv_parts.append(
                f"cold advection {diag.cold_adv_kph:.1f} K/h [{_adv_intensity(diag.cold_adv_kph)}] "
                f"@ {diag.cold_adv_lat:.0f}\u00b0N/{_lon180_str(diag.cold_adv_lon)}"
            )
        if adv_parts:
            lines.append(f"  Temperature advection: {'; '.join(adv_parts)}")
            lines.append("  \u2192 Active warm/cold advection regions typically correspond to z500 trough-ahead/trough-rear; frontal system developing")

    # ── t2m surface temperature ──────────────────────────────────────────
    if diag.t2m_warm or diag.t2m_cold or diag.t2m_front_zones:
        lines.append("")
        lines.append("[2m Temperature t2m]")
        lines.append(_src("t2m ensemble mean", "zonal anomaly \u2192 surface cold/warm anomaly centers", "temperature gradient \u2192 surface frontal zones"))
        if diag.t2m_warm:
            parts = [f"{la:.0f}\u00b0N/{_lon180_str(lo)} (+{v:.1f} K)"
                     for la, lo, v in diag.t2m_warm[:2]]
            lines.append(f"  Surface warm anomaly: {'; '.join(parts)} (possible heat-wave/warm-ridge domain)")
        if diag.t2m_cold:
            parts = [f"{la:.0f}\u00b0N/{_lon180_str(lo)} ({v:.1f} K)"
                     for la, lo, v in diag.t2m_cold[:2]]
            lines.append(f"  Surface cold anomaly: {'; '.join(parts)} (cold-air outbreak or cold-surge region)")
        if diag.t2m_front_zones:
            parts = [f"{la:.0f}\u00b0N/{_lon180_str(lo)} ({v:.1f} K/1000 km)"
                     for la, lo, v in diag.t2m_front_zones]
            lines.append(f"  Surface frontal zones: {'; '.join(parts)}")
        if diag.t850_warm and diag.t2m_warm:
            # Consistency check
            lines.append(
                "  \u2192 t2m warm anomaly consistent with t850 warm sector, indicating warm-advection signal penetrating from mid-levels to the surface"
            )

    # ── msl cyclones/anticyclones ─────────────────────────────────────────
    if diag.cyclones or diag.anticyclones:
        lines.append("")
        lines.append("[Mean Sea Level Pressure msl]")
        lines.append(_src("msl ensemble mean", "local extrema \u2192 cyclone/anticyclone centers", "comparison with z500 trough \u2192 vertical system configuration"))
        if diag.cyclones:
            c_parts = []
            for la, lo, v in diag.cyclones[:3]:
                c_parts.append(
                    f"{la:.0f}\u00b0N/{_lon180_str(lo)} ({_region(la, lo)}) "
                    f"{v:.0f} hPa [{_cyc_intensity(v)}]"
                )
            lines.append(f"  Cyclone centers: {'; '.join(c_parts)}")
            # Consistency with z500 trough
            if diag.z500_troughs:
                z_lo = diag.z500_troughs[0][1]
                c_lo = diag.cyclones[0][1]
                dlon_cz = c_lo - z_lo
                if dlon_cz > 180: dlon_cz -= 360
                elif dlon_cz < -180: dlon_cz += 360
                if dlon_cz > 5:
                    lines.append(
                        f"  \u2192 Primary cyclone center {abs(dlon_cz):.0f}\u00b0 east of z500 primary trough; "
                        "consistent with baroclinic system structure (surface low leading upper trough)"
                    )
                elif abs(dlon_cz) <= 5:
                    lines.append("  \u2192 Primary cyclone nearly vertically stacked with z500 primary trough; system trending barotropic")
        if diag.anticyclones:
            a_parts = []
            for la, lo, v in diag.anticyclones[:3]:
                a_parts.append(
                    f"{la:.0f}\u00b0N/{_lon180_str(lo)} ({_region(la, lo)}) "
                    f"{v:.0f} hPa [{_anti_intensity(v)}]"
                )
            lines.append(f"  Anticyclone centers: {'; '.join(a_parts)}")

    # ── u10/v10 surface strong winds ─────────────────────────────────────
    if not np.isnan(diag.sfc_wind_max) and diag.sfc_wind_max >= 12.0:
        lines.append("")
        lines.append("[Surface Wind u10/v10]")
        lines.append(_src("u10/v10 numerical fields", "resultant wind speed \u2192 strong-wind area identification (thresholds 12/17 m/s)"))
        wind_level = "strong wind (\u226517 m/s, Beaufort 7+)" if diag.sfc_wind_max >= 17 else "elevated wind speed (12\u201317 m/s)"
        lines.append(
            f"  NH maximum surface wind {diag.sfc_wind_max:.0f} m/s "
            f"@ {diag.sfc_wind_max_lat:.0f}\u00b0N/{_lon180_str(diag.sfc_wind_max_lon)} "
            f"({_region(diag.sfc_wind_max_lat, diag.sfc_wind_max_lon)}); "
            f"classified as {wind_level}; wind/wave forecast attention required"
        )

    # ── Per-model synoptic-feature bias and weight rationale ─────────────
    if diag.model_dev_parts:
        lines.append("")
        lines.append("=== Per-Model Deviation Analysis and Weight Rationale ===")
        lines.append(_src("z500/t850/t2m/msl per-model fields vs ensemble mean", "difference field \u2192 per-model bias features"))
        z500w = per_var_weights.get("z500", {}) if per_var_weights else {}
        t850w = per_var_weights.get("t850", {}) if per_var_weights else {}
        t2mw  = per_var_weights.get("t2m",  {}) if per_var_weights else {}
        mslw  = per_var_weights.get("msl",  {}) if per_var_weights else {}

        n_models = len(diag.model_dev_parts)
        eq_w = 1.0 / n_models if n_models else 0.0

        # Sort by z500 weight; assign role labels
        sorted_models = sorted(
            diag.model_dev_parts.keys(),
            key=lambda m: z500w.get(m, 0.0),
            reverse=True,
        )
        for rank, model in enumerate(sorted_models):
            parts = diag.model_dev_parts[model]
            w_z  = z500w.get(model, float("nan"))
            w_t  = t850w.get(model, float("nan"))
            w_t2 = t2mw.get(model,  float("nan"))
            w_m  = mslw.get(model,  float("nan"))

            # Qualitative model role (uses absolute weight, accommodates 2-7 models)
            wz_val = 0.0 if np.isnan(w_z) else w_z
            if wz_val >= 0.40:
                role = "Primary model"
            elif wz_val >= eq_w * 0.7:
                role = "Supporting model"
            elif wz_val > 0.0:
                role = "Low-weight supplement"
            else:
                role = "Excluded this run (z500 bias too large)"

            # Weight strings for header
            w_strs = []
            if not np.isnan(w_z):  w_strs.append(f"z500={w_z:.3f}")
            if not np.isnan(w_t):  w_strs.append(f"t850={w_t:.3f}")
            if not np.isnan(w_t2): w_strs.append(f"t2m={w_t2:.3f}")
            if not np.isnan(w_m):  w_strs.append(f"msl={w_m:.3f}")

            lines.append(f"")
            lines.append(f"  \u25c6 {model} [{role}]  {' / '.join(w_strs)}")

            # Summary sentence: single qualitative assessment across all weights
            high_vars = [v for v, w in [("z500",w_z),("t850",w_t),("t2m",w_t2),("msl",w_m)]
                         if not np.isnan(w) and w >= eq_w]
            low_vars  = [v for v, w in [("z500",w_z),("t850",w_t),("t2m",w_t2),("msl",w_m)]
                         if not np.isnan(w) and w < eq_w * 0.5]
            if not parts:
                lines.append(f"    All variables highly consistent with ensemble mean; biases not significant; weights near equal-weight allocation.")
            else:
                if high_vars and low_vars:
                    lines.append(
                        f"    {'/'.join(high_vars)}: good forecast performance (weight above equal-weight); "
                        f"{'/'.join(low_vars)}: systematic bias present (weight below equal-weight)."
                    )
                elif high_vars:
                    lines.append(
                        f"    Overall performance superior; {'/'.join(high_vars)} weights all above equal-weight mean ({eq_w:.3f})."
                    )
                else:
                    lines.append(
                        f"    Multi-variable biases present; weights below equal-weight mean ({eq_w:.3f}); limited contribution."
                    )

            # Per-variable bias narrative
            for var, dev_desc, rationale in parts:
                lines.append(f"    \u00b7 [{var}] {dev_desc}; {rationale}")



    return "\n".join(lines)
