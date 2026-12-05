"""
env/config.py
=============
Single source of truth for project-wide constants.

All other modules import variable metadata and model lists from here.
Do NOT duplicate these definitions elsewhere.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# Variable metadata (10-variable optimisation set)
# Fields:
#   full_name_en : English name (ASCII-safe, for plot titles)
#   unit         : physical unit
#   era5_type    : "pressure" | "single"
#   era5_var     : variable name in ERA5 / NC files
#   era5_level   : pressure-level string e.g. "500.0" (pressure vars only)
#   vmin/vmax    : colour-scale range for absolute-field plots
#   cmap         : absolute-field colormap
#   cmap_anom    : anomaly / deviation colormap
#   contour_interval : spacing for contour lines on maps
#   sci_notation : True → format field values as ×10³ in titles
# ---------------------------------------------------------------------------
VAR_META: Dict[str, Dict] = {
    "z500": {
        "full_name_en": "500 hPa Geopotential",
        "unit":         "m2/s2",
        "era5_type":    "pressure",
        "era5_var":     "z",
        "era5_level":   "500.0",
        "vmin": 48000.0, "vmax": 58000.0,
        "contour_interval": 1000.0,
        "cmap": "RdYlBu_r", "cmap_anom": "RdBu_r",
        "sci_notation": True,
    },
    # "z250": {
    #     "full_name_en": "250 hPa Geopotential",
    #     "unit":         "m2/s2",
    #     "era5_type":    "pressure",
    #     "era5_var":     "z",
    #     "era5_level":   "250.0",
    #     "vmin": 95000.0, "vmax": 115000.0,
    #     "contour_interval": 2000.0,
    #     "cmap": "RdYlBu_r", "cmap_anom": "RdBu_r",
    #     "sci_notation": True,
    # },
    "t850": {
        "full_name_en": "850 hPa Temperature",
        "unit":         "K",
        "era5_type":    "pressure",
        "era5_var":     "t",
        "era5_level":   "850.0",
        "vmin": 225.0, "vmax": 305.0,
        "contour_interval": 5.0,
        "cmap": "RdYlBu_r", "cmap_anom": "RdBu_r",
    },
    # "t500": {
    #     "full_name_en": "500 hPa Temperature",
    #     "unit":         "K",
    #     "era5_type":    "pressure",
    #     "era5_var":     "t",
    #     "era5_level":   "500.0",
    #     "vmin": 215.0, "vmax": 265.0,
    #     "contour_interval": 5.0,
    #     "cmap": "RdYlBu_r", "cmap_anom": "RdBu_r",
    # },
    "u500": {
        "full_name_en": "500 hPa Zonal Wind",
        "unit":         "m/s",
        "era5_type":    "pressure",
        "era5_var":     "u",
        "era5_level":   "500.0",
        "vmin": -80.0, "vmax": 80.0,
        "contour_interval": 10.0,
        "cmap": "RdBu_r", "cmap_anom": "RdBu_r",
    },
    "v500": {
        "full_name_en": "500 hPa Meridional Wind",
        "unit":         "m/s",
        "era5_type":    "pressure",
        "era5_var":     "v",
        "era5_level":   "500.0",
        "vmin": -50.0, "vmax": 50.0,
        "contour_interval": 10.0,
        "cmap": "RdBu_r", "cmap_anom": "RdBu_r",
    },
    "t2m": {
        "full_name_en": "2m Temperature",
        "unit":         "K",
        "era5_type":    "single",
        "era5_var":     "t2m",
        "vmin": 220.0, "vmax": 320.0,
        "contour_interval": 10.0,
        "cmap": "RdYlBu_r", "cmap_anom": "RdBu_r",
    },
    "u10": {
        "full_name_en": "10m Zonal Wind",
        "unit":         "m/s",
        "era5_type":    "single",
        "era5_var":     "u10",
        "vmin": -30.0, "vmax": 30.0,
        "contour_interval": 5.0,
        "cmap": "RdBu_r", "cmap_anom": "RdBu_r",
    },
    "v10": {
        "full_name_en": "10m Meridional Wind",
        "unit":         "m/s",
        "era5_type":    "single",
        "era5_var":     "v10",
        "vmin": -30.0, "vmax": 30.0,
        "contour_interval": 5.0,
        "cmap": "RdBu_r", "cmap_anom": "RdBu_r",
    },
    "msl": {
        "full_name_en": "Mean Sea Level Pressure",
        "unit":         "Pa",
        "era5_type":    "single",
        "era5_var":     "msl",
        "vmin": 95000.0, "vmax": 105000.0,
        "contour_interval": 500.0,
        "cmap": "RdYlBu_r", "cmap_anom": "RdBu_r",
        "sci_notation": True,
    },
    "q850": {
        "full_name_en": "850 hPa Specific Humidity",
        "unit":         "kg/kg",
        "era5_type":    "pressure",
        "era5_var":     "q",
        "era5_level":   "850.0",
        "vmin": 0.0, "vmax": 0.02,
        "contour_interval": 0.002,
        "cmap": "YlGnBu", "cmap_anom": "BrBG",
    },
    "z850": {
        "full_name_en": "850 hPa Geopotential",
        "unit":         "m2/s2",
        "era5_type":    "pressure",
        "era5_var":     "z",
        "era5_level":   "850.0",
        "vmin": 12000.0, "vmax": 18000.0,
        "contour_interval": 500.0,
        "cmap": "RdYlBu_r", "cmap_anom": "RdBu_r",
        "sci_notation": True,
    },
    "q700": {
        "full_name_en": "700 hPa Specific Humidity",
        "unit":         "kg/kg",
        "era5_type":    "pressure",
        "era5_var":     "q",
        "era5_level":   "700.0",
        "vmin": 0.0, "vmax": 0.012,
        "contour_interval": 0.001,
        "cmap": "YlGnBu", "cmap_anom": "BrBG",
    },
    "u850": {
        "full_name_en": "850 hPa Zonal Wind",
        "unit":         "m/s",
        "era5_type":    "pressure",
        "era5_var":     "u",
        "era5_level":   "850.0",
        "vmin": -30.0, "vmax": 30.0,
        "contour_interval": 5.0,
        "cmap": "RdBu_r", "cmap_anom": "RdBu_r",
    },
}

# ── Derived constants ────────────────────────────────────────────────────────

# ERA5 pressure-level variables → (era5_var_name, level_str)
ERA5_RMSE_VARS: Dict[str, Tuple[str, str]] = {
    k: (v["era5_var"], v["era5_level"])
    for k, v in VAR_META.items()
    if v["era5_type"] == "pressure"
}

# ERA5 surface (single-level) variables → single_var_name
ERA5_SINGLE_VARS: Dict[str, str] = {
    k: v["era5_var"]
    for k, v in VAR_META.items()
    if v["era5_type"] == "single"
}

# Canonical variable list used for diagnostics, image rendering, and training.
# All other modules import KEY_VARS; do not define local variable subsets elsewhere.
KEY_VARS: List[str] = ["z500", "q850", "u850", "t850", "t2m", "u10", "v10", "msl"]

# Physical units per variable
VAR_UNIT: Dict[str, str] = {k: v["unit"] for k, v in VAR_META.items()}

# Canonical model list (fixed order for ensemble diagnostics and weight outputs)
ALL_MODELS: List[str] = [
    "pangu", "stormer", "fengwu", "fuxi", "graphcast", "aurora", "aifs"
] # "neuralgcm",
