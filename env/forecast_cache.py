"""
env/forecast_cache.py
======================
Feature extraction layer sub-module 1: model forecast cache.

Reads model forecasts from:
  era5_monthly_202506_auto/forecasts/{model}/{init_str}/{YYYY}-{mmdd}-{lead_h}.nc
Extracts key variables (reads NC files directly; requires xarray/netcdf4 from the s2s environment).

Key variables (KEY_VARS):
  z500:  Z @ 500 hPa  (geopotential, m²/s²)
  z250:  Z @ 250 hPa  (m²/s²)
  t850:  T @ 850 hPa  (K)
  t500:  T @ 500 hPa  (K)
  u850:  U @ 850 hPa  (m/s)
  v850:  V @ 850 hPa  (m/s)
  u500:  U @ 500 hPa  (m/s)
  v500:  V @ 500 hPa  (m/s)
  t2m:   2m temperature  (K)
  u10:   10m U wind  (m/s)
  v10:   10m V wind  (m/s)
  msl:   Mean sea level pressure  (Pa)

Design principles:
- inference depends only on model forecast outputs (no ERA5 ground truth required)
- Each model retains its native grid resolution (EnsembleDiagnostics handles interpolation)
- Training reads rendered PNGs under data/sft_images/ directly; no NPZ intermediate cache needed
"""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Semaphore limits concurrent NAS reads (sequential file slurps).
# Hold time per slot is ~50ms (80MB @ 500MB/s); set to 8 to saturate bandwidth
# without overwhelming the NAS with too many simultaneous connections.
_HDF5_SEMAPHORE = threading.Semaphore(8)

# conda-forge libhdf5 is built without --enable-threadsafe, so ANY concurrent
# netCDF4 operation (open, variable read, or close) corrupts shared HDF5 state.
# _NC4_LOCK serialises ALL netCDF4 calls in Phase 2.  Hold time is ~20ms per
# file; NAS bandwidth only delivers ~6 files/s so this is never the bottleneck.
_NC4_LOCK = threading.Lock()

# Suppress HDF5 C-level diagnostic spam from nc4.Dataset("mem", memory=raw).
# HDF5 probes the filename "mem" with the POSIX file driver before switching to
# the in-memory (core) driver, printing spurious H5Fis_accessible / sec2_open
# messages even though the call succeeds.  Silencing at module load eliminates
# the noise without affecting Python-level exceptions from h5py/netCDF4.
try:
    import ctypes as _ctypes
    _ctypes.CDLL(
        '/path/to/local/resource'
    ).H5Eset_auto2(0, None, None)
except Exception:
    pass


# ---------------------------------------------------------------------------
# variable and model constants — imported from the single source of truth.
# To add/remove variables or models, edit env/config.py only.
# ---------------------------------------------------------------------------
from .config import (  # noqa: E402
    VAR_META, KEY_VARS,
    ERA5_RMSE_VARS, ERA5_SINGLE_VARS,
    VAR_UNIT, ALL_MODELS,
)

# NC loading map: var_name → (nc_variable_name, pressure_level_hPa or no)
# Integer level matches xarray .sel(isobaricInhPa=level) expectations.
KEY_VAR_DEFS: Dict[str, Tuple[str, Optional[int]]] = {
    k: (v["era5_var"], int(float(v["era5_level"])) if v["era5_type"] == "pressure" else None)
    for k, v in VAR_META.items()
}
ALL_KEY_VARS: List[str] = list(KEY_VAR_DEFS.keys())

# ---------------------------------------------------------------------------
# NPZ local cache — constants derived from config so they stay in sync
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[1]

# Default location for pre-computed model forecast NPZ files.
# Layout: {_DEFAULT_NPZ_CACHE}/{YYYYMMDDHH}/{model}_lead{LLL:03d}.npz
from configs.path_config import NPZ_CACHE_DIR as _DEFAULT_NPZ_CACHE

# variables whose vmax exceeds float16 range (~65 504) need a float32 offset
# so residuals stay representable.  Derived from VAR_META — do not hardcode.
_NPZ_OFFSET_VARS: frozenset = frozenset(
    var for var, meta in VAR_META.items()
    if meta.get("vmax", 0) > 60000
)

# variables actually written into the NPZ cache.  Use KEY_VARS (the 8-variable
# benchmark/training set) rather than ALL_KEY_VARS to keep cache files small.
_NPZ_CACHED_VARS: frozenset = frozenset(KEY_VARS)

# Version stamp written into every NPZ as "_vars_ver" (uint64).
# Derived from _NPZ_CACHED_VARS so any change to KEY_VARS automatically
# invalidates old cache files on the next read.
import hashlib as _hashlib
_NPZ_VARS_VER: int = int(
    _hashlib.md5(",".join(sorted(_NPZ_CACHED_VARS)).encode()).hexdigest()[:8], 16
)


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------

@dataclass
class ForecastData:
    """Key-variable forecast for a single (model, init_time, lead_h) triplet."""

    model: str
    init_time: datetime
    lead_h: int
    arrays: Dict[str, np.ndarray]   # var_name → (H, W) float32
    lat: np.ndarray                 # (H,) degrees N, descending
    lon: np.ndarray                 # (W,) degrees E, [0, 360)

    @property
    def valid_time(self) -> datetime:
        return self.init_time + timedelta(hours=self.lead_h)

    @property
    def available_vars(self) -> List[str]:
        return [v for v, a in self.arrays.items() if a is not None]

    def has(self, var: str) -> bool:
        return var in self.arrays and self.arrays[var] is not None

    def get(self, var: str) -> Optional[np.ndarray]:
        return self.arrays.get(var)


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class ForecastCache:
    """
    model forecast cache manager (reads NC files directly; requires xarray/netcdf4 from the s2s environment).

    Usage::

        cache = ForecastCache(
            outputs_root="/path/to/local/resource",
        )

        # Load a single (model, init_time, lead_h)
        fc = cache.load_forecast("pangu", datetime(2025, 6, 25), 72)

        # Load all available models
        all_fc = cache.load_all_models(datetime(2025, 6, 25), 72)
    """

    def __init__(
        self,
        outputs_root: str | Path,
        models: Optional[List[str]] = None,
        nc_subdir: Optional[str] = None,
        index_cache_path: Optional[str | Path] = None,
        npz_cache_root: Optional[str | Path] = "DEFAULT",
    ):
        """
        Parameters:
            outputs_root:     root directory for forecast NC files (NAS)
            models:           model list (no = auto-discover)
            nc_subdir:        intermediate subdirectory under model dir (no = auto-detect)
            index_cache_path: local JSON file to cache the init_time directory listing.
                              Loading from this file avoids slow NFS iterdir() on startup.
                              Pass no to disable caching (always scan NFS).
            npz_cache_root:   local directory for pre-computed NPZ forecast files.
                              "DEFAULT" (the default) resolves to precomputed/npz_fc/.
                              Pass no to disable the NPZ cache entirely.
        """
        self.outputs_root = Path(outputs_root)
        self._has_xarray: Optional[bool] = None  # lazy detection
        self._index_cache_path: Optional[Path] = (
            Path(index_cache_path) if index_cache_path else None
        )
        if npz_cache_root == "DEFAULT":
            self._npz_root: Optional[Path] = _DEFAULT_NPZ_CACHE
        elif npz_cache_root is None:
            self._npz_root = None
        else:
            self._npz_root = Path(npz_cache_root)

        # Try to bootstrap entirely from cache (skips all NFS calls at startup)
        _cached = self._try_load_full_cache()
        if _cached is not None:
            self.models   = _cached["models"]
            self.nc_subdir = _cached["nc_subdir"]
            self._index   = _cached["index"]
            return

        # Cache miss — fall back to NFS auto-discovery
        if models is not None:
            self.models = list(models)
        else:
            self.models = self._discover_models()

        if nc_subdir is None:
            self.nc_subdir = self._detect_nc_subdir()
        else:
            self.nc_subdir = nc_subdir

        self._index = self._build_index()
        self._save_full_cache()  # persist models + nc_subdir + index to local disk

    # ------------------------------------------------------------------
    # Disk cache (avoids NFS iterdir() on every startup)
    # ------------------------------------------------------------------

    def _try_load_full_cache(self) -> Optional[Dict]:
        """Load models + nc_subdir + index from JSON. Returns no on miss/error."""
        import json as _json
        if not (self._index_cache_path and self._index_cache_path.exists()):
            return None
        try:
            with open(self._index_cache_path) as f:
                data = _json.load(f)
            models   = data["models"]
            nc_subdir = data["nc_subdir"]
            index    = data["index"]
            n_cases  = len({it for m in index.values() for it in m})
            logger.info(
                "[ForecastCache] loaded from disk cache: %d models, %d init_times  (%s)",
                len(models), n_cases, self._index_cache_path,
            )
            return {"models": models, "nc_subdir": nc_subdir, "index": index}
        except Exception as exc:
            logger.warning("[ForecastCache] cache load failed (%s), rescanning NFS", exc)
            return None

    def _save_full_cache(self) -> None:
        """Persist models + nc_subdir + index to JSON."""
        import json as _json
        if not self._index_cache_path:
            return
        try:
            self._index_cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._index_cache_path, "w") as f:
                _json.dump({
                    "models":   self.models,
                    "nc_subdir": self.nc_subdir,
                    "index":    self._index,
                }, f)
            logger.info("[ForecastCache] cache saved to %s", self._index_cache_path)
        except Exception as exc:
            logger.warning("[ForecastCache] could not save cache: %s", exc)

    # ------------------------------------------------------------------
    # Environment detection
    # ------------------------------------------------------------------

    def _check_xarray(self) -> bool:
        if self._has_xarray is None:
            try:
                import xarray  # noqa: F401
                self._has_xarray = True
            except ImportError:
                self._has_xarray = False
        return self._has_xarray

    def _detect_nc_subdir(self) -> str:
        """
        Auto-detect the intermediate subdirectory.
        - If outputs_root/{model}/nc_10day/ exists → "nc_10day"
        - Otherwise → "" (init_time directory is directly under model/)
        """
        if not self.outputs_root.exists():
            return ""
        for d in self.outputs_root.iterdir():
            if d.is_dir() and (d / "nc_10day").exists():
                return "nc_10day"
        return ""

    def _discover_models(self) -> List[str]:
        """Scan outputs_root to discover model directories that have forecast data."""
        if not self.outputs_root.exists():
            return []
        result = []
        for d in self.outputs_root.iterdir():
            if not d.is_dir():
                continue
            # Has an nc_10day subdirectory, or has init_str subdirectories directly (YYYYMMDDHH format)
            if (d / "nc_10day").exists():
                result.append(d.name)
            else:
                # Check whether there are 10-digit numeric subdirectories directly inside
                subdirs = [s.name for s in d.iterdir() if s.is_dir()]
                if any(len(s) == 10 and s.isdigit() for s in subdirs):
                    result.append(d.name)
        return sorted(result)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def _model_base(self, model: str) -> Path:
        """Return the parent path of the model's init_time directories."""
        if self.nc_subdir:
            return self.outputs_root / model / self.nc_subdir
        return self.outputs_root / model

    # ------------------------------------------------------------------
    # Directory index (one-time scan, O(1) subsequent queries)
    # ------------------------------------------------------------------

    def _build_index(self) -> Dict[str, Dict[str, List[int]]]:
        """
        Scan NFS (shallow: model dirs only) and save result via _save_full_cache().
        Lead times stay as [] sentinels; resolved lazily via _load_leads_for_init().
        """
        import time as _t
        t0 = _t.monotonic()
        index: Dict[str, Dict[str, List[int]]] = {}
        for model in self.models:
            model_dir = self._model_base(model)
            if not model_dir.exists():
                continue
            model_idx: Dict[str, List[int]] = {}
            try:
                subdirs = list(model_dir.iterdir())
            except OSError:
                continue
            for init_dir in subdirs:
                if not init_dir.is_dir():
                    continue
                try:
                    datetime.strptime(init_dir.name, "%Y%m%d%H")
                except ValueError:
                    continue
                model_idx[init_dir.name] = []   # leads resolved lazily
            if model_idx:
                index[model] = model_idx
        elapsed = _t.monotonic() - t0
        n_cases = len({it for m in index.values() for it in m})
        logger.info(
            "[ForecastCache] index built from NFS in %.1fs: %d models, %d init_times",
            elapsed, len(index), n_cases,
        )
        return index

    def _load_leads_for_init(self, model: str, init_str: str) -> List[int]:
        """
        Lazy-load lead times for a single (model, init_str) by listing NC files.
        Result is cached back into _index so subsequent calls are O(1).
        """
        cached = self._index.get(model, {}).get(init_str)
        if cached:  # already resolved (non-empty list)
            return cached
        init_dir = self._model_base(model) / init_str
        leads: List[int] = []
        try:
            for f in init_dir.glob("*.nc"):
                parts = f.stem.split("-")
                if len(parts) >= 2:
                    try:
                        leads.append(int(parts[-1]))
                    except ValueError:
                        pass
        except OSError:
            pass
        leads = sorted(leads)
        if model in self._index and init_str in self._index[model]:
            self._index[model][init_str] = leads
        return leads

    def rebuild_index(self) -> None:
        """Force NFS rescan and update the disk cache (call after new NC files are written)."""
        if self._index_cache_path and self._index_cache_path.exists():
            self._index_cache_path.unlink(missing_ok=True)
        self._index = self._build_index()

    def get_available_models(self, init_time: datetime) -> List[str]:
        """Return list of models that have NC data for the given init_time (O(1) index query)."""
        init_str = init_time.strftime("%Y%m%d%H")
        return [m for m in self.models if init_str in self._index.get(m, {})]

    def get_available_init_times(self, model: str) -> List[datetime]:
        """Return all available init times for the given model (ascending, O(1) index query)."""
        return sorted(
            datetime.strptime(s, "%Y%m%d%H")
            for s in self._index.get(model, {})
        )

    def get_lead_times(self, model: str, init_time: datetime) -> List[int]:
        """Return available lead times (hours, ascending); lazily loads from disk on first call."""
        init_str = init_time.strftime("%Y%m%d%H")
        return list(self._load_leads_for_init(model, init_str))

    def load_forecast(
        self,
        model: str,
        init_time: datetime,
        lead_h: int,
        vars: Optional[List[str]] = None,
    ) -> Optional[ForecastData]:
        """
        Load the forecast for a single (model, init_time, lead_h) (reads NC directly; requires s2s environment).

        Parameters:
            vars: list of variables to load; no means ALL_KEY_VARS
        """
        target_vars = vars or ALL_KEY_VARS

        # 1. Try local NPZ cache first (fast — avoids NAS read)
        fc = self._load_from_npz(model, init_time, lead_h, target_vars)
        if fc is not None:
            return fc

        # _load_from_npz returns no both on miss AND on stale (version mismatch).
        # Track whether a stale file needs to be overwritten.
        stale = (self._npz_root is not None
                 and self._npz_path(model, init_time, lead_h).exists())

        # 2. Fall back to NAS NC file
        if not self._check_xarray():
            logger.warning(
                "[ForecastCache] cannot load %s @ %s +%dh: xarray unavailable"
                " and NPZ cache miss",
                model, init_time.strftime("%Y%m%d%H"), lead_h,
            )
            return None

        fc = self._load_nc(model, init_time, lead_h, target_vars)

        # 3. Write through: save to NPZ (overwrite stale files)
        if fc is not None:
            self._save_to_npz(fc, overwrite=stale)

        return fc

    def load_all_models(
        self,
        init_time: datetime,
        lead_h: int,
        vars: Optional[List[str]] = None,
        require_vars: Optional[List[str]] = None,
        n_workers: int = 7,
    ) -> Dict[str, ForecastData]:
        """
        load forecast data for all models in parallel.

        serial reads on NAS 7×80MB requires ~15s; 
        parallel threaded I/O can reduce the bottleneck to single-file latency (~3s).

        Parameters:
            require_vars: when specified, return only models containing these variables
            n_workers:    number of worker threads (default=7 , one thread per model)
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        models = self.get_available_models(init_time)
        if not models:
            return {}

        def _load_one(model: str):
            try:
                return model, self.load_forecast(model, init_time, lead_h, vars)
            except Exception as e:
                logger.warning("[ForecastCache] %s load failed: %s", model, e)
                return model, None

        result: Dict[str, ForecastData] = {}
        effective_workers = min(n_workers, len(models))
        with ThreadPoolExecutor(max_workers=effective_workers) as pool:
            for model, fc in pool.map(_load_one, models):
                if fc is None:
                    continue
                if require_vars and not all(fc.has(v) for v in require_vars):
                    logger.debug("[ForecastCache] %s missing required variables , skipping", model)
                    continue
                result[model] = fc
        return result


    def load_forecast_bulk(
        self,
        init_time: datetime,
        lead_times: List[int],
        vars: Optional[List[str]] = None,
        require_vars: Optional[List[str]] = None,
        n_workers: int = 16,
    ) -> Dict[int, Dict[str, "ForecastData"]]:
        """
        Load all (model, lead_h) combinations for one init_time in a single
        parallel batch.  Much faster than calling load_all_models() once per
        lead_h because all 7×N_leads file reads are submitted together.

        Returns:
            {lead_h: {model: ForecastData}}  — missing entries omitted.
        """
        from concurrent.futures import ThreadPoolExecutor

        models = self.get_available_models(init_time)
        if not models:
            return {h: {} for h in lead_times}

        tasks = [(m, h) for m in models for h in lead_times]

        def _load(model_lead: tuple):
            model, lead_h = model_lead
            try:
                fc = self.load_forecast(model, init_time, lead_h, vars)
                return lead_h, model, fc
            except Exception as e:
                logger.warning("[ForecastCache] bulk %s +%dh load failed: %s", model, lead_h, e)
                return lead_h, model, None

        result: Dict[int, Dict[str, "ForecastData"]] = {h: {} for h in lead_times}
        effective_workers = min(n_workers, len(tasks))
        with ThreadPoolExecutor(max_workers=effective_workers) as pool:
            for lead_h, model, fc in pool.map(_load, tasks):
                if fc is None:
                    continue
                if require_vars and not all(fc.has(v) for v in require_vars):
                    continue
                result[lead_h][model] = fc
        return result

    # ------------------------------------------------------------------
    # NC reading (requires xarray + netcdf4)
    # ------------------------------------------------------------------

    def _nc_path(self, model: str, init_time: datetime, lead_h: int) -> Optional[Path]:
        """
        Locate the NC file path.

        Directory: {outputs_root}/{model}[/nc_10day]/{YYYYMMDDHH}/
        File:      {YYYY}-{mmdd}-{lead_h}.nc

        Strategy (tried in order):
          1. Exact prefix + lead_h in various formats (no padding, 2-digit, 3-digit)
          2. Directory scan: read all *.nc, parse lead_h from the last stem segment (any format)
        """
        init_str = init_time.strftime("%Y%m%d%H")
        nc_dir = self._model_base(model) / init_str
        if not nc_dir.exists():
            return None

        date_prefix = f"{init_time.year}-{init_time.month:02d}{init_time.day:02d}"

        # ── 1. Exact path attempts (no padding / 2-digit / 3-digit, covers common naming variants) ──
        for fmt in (str(lead_h), f"{lead_h:02d}", f"{lead_h:03d}"):
            candidate = nc_dir / f"{date_prefix}-{fmt}.nc"
            if candidate.exists():
                return candidate

        # ── 2. Directory-scan fallback: parse the trailing number of each .nc file ──────────────
        for f in nc_dir.glob("*.nc"):
            parts = f.stem.split("-")
            if len(parts) >= 2:
                try:
                    if int(parts[-1]) == lead_h:
                        return f
                except ValueError:
                    pass

        return None

    def _load_nc(
        self,
        model: str,
        init_time: datetime,
        lead_h: int,
        target_vars: List[str],
    ) -> Optional[ForecastData]:
        import netCDF4 as nc4

        nc_path = self._nc_path(model, init_time, lead_h)
        if nc_path is None:
            return None

        # Phase 1 — sequential NFS read (semaphore-limited).
        # One large sequential read uses full NAS bandwidth (~500 MB/s).
        # Previously xarray/netcdf4 triggered hundreds of small HDF5 chunk
        # reads, each incurring a separate NFS round-trip; that capped
        # throughput at ~1.6 files/s regardless of bandwidth.
        with _HDF5_SEMAPHORE:
            try:
                with open(nc_path, "rb") as fh:
                    raw = fh.read()
            except OSError as e:
                logger.error("[ForecastCache] failed to read %s: %s", nc_path, e)
                return None

        # Phase 2 — in-memory parse.
        # All netCDF4 operations (open/read/close) are serialised by _NC4_LOCK
        # because conda-forge libhdf5 is not thread-safe (no --enable-threadsafe).
        # Hold time is ~20ms; NAS bandwidth only delivers ~6 files/s so this
        # never limits overall throughput.
        lat = lon = None
        arrays: Dict[str, np.ndarray] = {}
        with _NC4_LOCK:
            try:
                ds = nc4.Dataset("mem", memory=raw)
            except Exception as e:
                logger.error("[ForecastCache] netCDF4 failed to parse %s: %s", nc_path, e)
                return None
            try:
                lat = np.asarray(ds.variables["latitude"][:], dtype=np.float32)
                lon = np.asarray(ds.variables["longitude"][:], dtype=np.float32)

                # Pressure-coordinate format detection
                # Format 1 (standard): unified "isobaricInhPa" dimension
                # Format 2 (per-var):  plev_z / plev_t / plev_u / plev_v
                has_unified_plev = "isobaricInhPa" in ds.variables

                for var_name in target_vars:
                    if var_name not in KEY_VAR_DEFS:
                        continue
                    nc_var, level = KEY_VAR_DEFS[var_name]
                    try:
                        if level is None:
                            # Surface variable (t2m / u10 / v10 / msl)
                            if nc_var in ds.variables:
                                arr = np.asarray(ds.variables[nc_var][:]).squeeze()
                                if arr.ndim == 2:
                                    arrays[var_name] = arr.astype(np.float32)
                        elif has_unified_plev:
                            # Format 1
                            if nc_var in ds.variables:
                                plevs = [int(p) for p in ds.variables["isobaricInhPa"][:]]
                                if level in plevs:
                                    idx = plevs.index(level)
                                    arr = np.asarray(ds.variables[nc_var][idx]).squeeze()
                                    arrays[var_name] = arr.astype(np.float32)
                        else:
                            # Format 2
                            plev_coord = f"plev_{nc_var}"
                            if nc_var in ds.variables and plev_coord in ds.variables:
                                plevs = [int(p) for p in ds.variables[plev_coord][:]]
                                if level in plevs:
                                    idx = plevs.index(level)
                                    arr = np.asarray(ds.variables[nc_var][0, idx]).squeeze()
                                    arrays[var_name] = arr.astype(np.float32)
                    except Exception as e:
                        logger.debug(
                            "[ForecastCache] variable %s extraction failed (%s): %s",
                            var_name, model, e,
                        )

                    # Format 3 (fuxi): Z500 / T850 / U10 / MSL etc. (all-uppercase flat keys)
                    if var_name not in arrays:
                        nc_var_def, lev = KEY_VAR_DEFS.get(var_name, (None, None))
                        if nc_var_def is not None:
                            flat_key = (
                                f"{nc_var_def.upper()}{lev}" if lev is not None
                                else nc_var_def.upper()
                            )
                            if flat_key in ds.variables:
                                try:
                                    arr = np.asarray(ds.variables[flat_key][:]).squeeze()
                                    if arr.ndim == 2:
                                        arrays[var_name] = arr.astype(np.float32)
                                except Exception as e:
                                    logger.debug("[ForecastCache] fuxi flat var %s failed: %s", flat_key, e)
            finally:
                ds.close()

        if not arrays:
            return None

        return ForecastData(
            model=model,
            init_time=init_time,
            lead_h=lead_h,
            arrays=arrays,
            lat=lat,
            lon=lon,
        )

    # ------------------------------------------------------------------
    # NPZ cache read/write
    # ------------------------------------------------------------------

    def _npz_path(self, model: str, init_time: datetime, lead_h: int) -> Path:
        assert self._npz_root is not None
        ts = init_time.strftime("%Y%m%d%H")
        return self._npz_root / ts / f"{model}_lead{lead_h:03d}.npz"

    def _load_from_npz(
        self,
        model: str,
        init_time: datetime,
        lead_h: int,
        target_vars: List[str],
    ) -> Optional["ForecastData"]:
        """Load a ForecastData from the local NPZ cache.

        Returns no on miss or if the file was written with a different
        variable set (stale — caller will reload from NC and overwrite).
        """
        if self._npz_root is None:
            return None
        path = self._npz_path(model, init_time, lead_h)
        if not path.exists():
            return None
        try:
            data = np.load(str(path), allow_pickle=False)
            # Version check: stale files (wrong variable set) are rejected so
            # that load_forecast falls through to NC and writes a fresh NPZ.
            if "_vars_ver" not in data.files or int(data["_vars_ver"]) != _NPZ_VARS_VER:
                logger.debug(
                    "[ForecastCache] stale NPZ (variable set changed), will reload: %s", path
                )
                return None
            lat = data["lat"]
            lon = data["lon"]
            arrays: Dict[str, np.ndarray] = {}
            for var in target_vars:
                key = f"var_{var}"
                if key not in data.files:
                    continue
                arr = data[key].astype(np.float32)
                offset_key = f"offset_{var}"
                if offset_key in data.files:
                    arr += float(data[offset_key])
                arrays[var] = arr
            if not arrays:
                return None
            return ForecastData(
                model=model, init_time=init_time, lead_h=lead_h,
                arrays=arrays, lat=lat, lon=lon,
            )
        except Exception as e:
            logger.debug("[ForecastCache] NPZ load failed %s: %s", path, e)
            return None

    def _save_to_npz(self, fc: "ForecastData", overwrite: bool = False) -> None:
        """Write-through: persist a ForecastData to the local NPZ cache.

        overwrite=True replaces a stale file (e.g. after a variable-set change).
        """
        if self._npz_root is None:
            return
        path = self._npz_path(fc.model, fc.init_time, fc.lead_h)
        if path.exists() and not overwrite:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            save_dict: Dict[str, np.ndarray] = {
                "lat": fc.lat.astype(np.float32),
                "lon": fc.lon.astype(np.float32),
                # Version stamp so stale files are detected on next read
                "_vars_ver": np.array([_NPZ_VARS_VER], dtype=np.uint64),
            }
            for var, arr in fc.arrays.items():
                if arr is None or var not in _NPZ_CACHED_VARS:
                    continue
                arr32 = arr.astype(np.float32)
                if var in _NPZ_OFFSET_VARS:
                    offset = np.float32(round(float(np.nanmean(arr32)), -3))
                    save_dict[f"var_{var}"] = (arr32 - offset).astype(np.float16)
                    save_dict[f"offset_{var}"] = np.array([offset], dtype=np.float32)
                else:
                    save_dict[f"var_{var}"] = arr32.astype(np.float16)
            # Uncompressed: 26× faster write (25ms vs 650ms), 9× faster read
            # (12ms vs 109ms), file size is only ~8% larger.  zlib compression
            # at numpy's default level-6 buys almost nothing for float16 data.
            np.savez(str(path), **save_dict)
            logger.debug("[ForecastCache] NPZ %s: %s",
                         "overwritten" if overwrite else "saved", path)
        except Exception as e:
            logger.warning("[ForecastCache] NPZ save failed %s: %s", path, e)
