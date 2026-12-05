"""
env/historical_error_db.py
===========================
Feature extraction layer sub-module 3: historical error database.

Provides two core functions:
1. WeatherPatternClassifier — classify Z500 anomaly fields using SVD(PCA) + K-means
2. HistoricalErrorDB — historical model error statistics indexed by weather pattern (SQLite)

Design principles (temporal leakage protection):
- Queries strictly filter t < t₀ to prevent future information from leaking in
- The classifier is trained once offline on the training set; model file is read at inference time
- The error database is built offline on the training set; does not include validation/test sets

Usage::

    # Offline build (s2s environment)
    from env.historical_error_db import WeatherPatternClassifier, HistoricalErrorDB

    clf = WeatherPatternClassifier(n_components=20, n_clusters=30)
    clf.fit(z500_anomaly_array)          # z500_anomaly_array: (N_time, N_lat*N_lon)
    clf.save("precomputed/weather_pattern_clf.npz")

    db = HistoricalErrorDB("precomputed/historical_errors.db")
    db.build(forecasts_dict, era5_dict, clf, t0_list)
    # forecasts_dict: {init_time -> {model -> {lead_h -> {var -> array}}}}
    # era5_dict:      {valid_time -> {var -> array}}

    # Query at inference time
    clf = WeatherPatternClassifier.load("precomputed/weather_pattern_clf.npz")
    pattern_id = clf.predict(z500_anomaly_at_t0)

    db = HistoricalErrorDB("precomputed/historical_errors.db")
    result = db.query(
        model="pangu",
        pattern_id=pattern_id,
        region="EU",
        lead_h=72,
        t0=datetime(2025, 6, 25),   # strictly returns only records with t < t0
    )
    # result -> {"rmse_mean": float, "rmse_std": float,
    #            "p25": float, "p75": float,
    #            "rank": int, "sample_count": int}
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Region definitions (kept consistent with ensemble_diagnostics.py)
# ---------------------------------------------------------------------------
REGIONS: Dict[str, Tuple[float, float, float, float]] = {
    "Global":  (-90.0,  90.0,   0.0, 360.0),
    "NH":      ( 20.0,  90.0,   0.0, 360.0),
    "SH":      (-90.0, -20.0,   0.0, 360.0),
    "Tropics": (-20.0,  20.0,   0.0, 360.0),
    "EU":      ( 35.0,  75.0, 350.0, 400.0),
    "NA":      ( 25.0,  75.0, 230.0, 300.0),
    "EA":      ( 25.0,  65.0, 100.0, 150.0),
}

# Key variables used for evaluation
EVAL_VARS = ["z500", "t850", "t2m", "msl", "u850", "v850"]

# Standard evaluation lead times
EVAL_LEADS = [24, 48, 72, 96, 120]


# ---------------------------------------------------------------------------
# WeatherPatternClassifier
# ---------------------------------------------------------------------------

class WeatherPatternClassifier:
    """
    Classify Z500 anomaly fields using SVD(PCA) + K-means.

    Training data: ERA5 training-set Z500 anomaly fields (NH 20°N-90°N), flattened.
    Inference latency: < 1ms (pure numpy).

    Parameters:
        n_components: number of PCA components to retain (recommended: 20)
        n_clusters:   number of weather patterns (recommended: 30 = 3 ENSO states × 10 Z500 subtypes)
        lat_range:    latitude range used for PCA (NH only)
    """

    def __init__(
        self,
        n_components: int = 20,
        n_clusters: int = 30,
        lat_range: Tuple[float, float] = (20.0, 90.0),
    ):
        self.n_components = n_components
        self.n_clusters = n_clusters
        self.lat_range = lat_range

        # Populated after training
        self.mean_: Optional[np.ndarray] = None        # (N_grid,) climatological mean
        self.components_: Optional[np.ndarray] = None  # (n_components, N_grid)
        self.centers_: Optional[np.ndarray] = None     # (n_clusters, n_components)
        self.lat_mask_: Optional[np.ndarray] = None    # (N_lat,) bool
        self.n_grid_: int = 0

    def fit(
        self,
        z500_fields: np.ndarray,
        lat: np.ndarray,
        lon: Optional[np.ndarray] = None,
        n_iter_kmeans: int = 100,
        random_state: int = 42,
    ) -> "WeatherPatternClassifier":
        """
        Train the classifier offline.

        Parameters:
            z500_fields: (N_time, H, W) float32/64, Z500 fields (not anomalised; anomaly computed internally)
            lat:         (H,) latitude (descending)
            lon:         (W,) longitude (optional; used only for validation)
        """
        rng = np.random.default_rng(random_state)

        # 1. Latitude mask (NH within specified range)
        lat_min, lat_max = self.lat_range
        lat_mask = (lat >= lat_min) & (lat <= lat_max)
        self.lat_mask_ = lat_mask

        # 2. Extract target region and flatten
        z_nh = z500_fields[:, lat_mask, :]    # (N, H_nh, W)
        N, H_nh, W = z_nh.shape
        self.n_grid_ = H_nh * W
        X = z_nh.reshape(N, -1).astype(np.float64)  # (N, N_grid)

        # 3. Compute climatological mean and subtract (anomalise)
        self.mean_ = X.mean(axis=0)
        X_anom = X - self.mean_

        # 4. Latitude weighting (area-weighted PCA)
        lat_nh = lat[lat_mask]
        w = np.cos(np.deg2rad(lat_nh)).clip(0)
        w = w / (w.mean() + 1e-12)
        w_2d = np.tile(w[:, None], (1, W)).ravel()  # (N_grid,)
        X_weighted = X_anom * np.sqrt(w_2d)

        # 5. SVD (PCA)
        logger.info("[WeatherPatternCLF] SVD: X shape = %s", X_weighted.shape)
        U, S, Vt = np.linalg.svd(X_weighted, full_matrices=False)
        # Vt: (N_grid, N_grid) — take first n_components rows
        n_comp = min(self.n_components, len(S))
        self.components_ = Vt[:n_comp, :].astype(np.float32)  # (n_comp, N_grid)

        # PCs: (N, n_comp)
        pcs = (X_weighted @ Vt[:n_comp, :].T).astype(np.float32)

        # 6. K-means (simple implementation using scipy.cluster.vq)
        from scipy.cluster.vq import kmeans, vq
        logger.info("[WeatherPatternCLF] K-means: k=%d, N=%d", self.n_clusters, N)
        centers, _ = kmeans(pcs, self.n_clusters, iter=n_iter_kmeans, seed=random_state)
        self.centers_ = centers.astype(np.float32)  # (k, n_comp)

        logger.info(
            "[WeatherPatternCLF] training complete: %d samples, %d components, %d weather patterns",
            N, n_comp, self.n_clusters,
        )
        return self

    def predict(self, z500_field: np.ndarray, lat: np.ndarray) -> int:
        """
        Predict the weather pattern ID (0-indexed) for a single Z500 field.

        Parameters:
            z500_field: (H, W) float32, Z500 field
            lat:        (H,) latitude (descending)

        Returns:
            pattern_id: int in [0, n_clusters)
        """
        if self.components_ is None:
            raise RuntimeError("classifier has not been trained; call fit() or load() first")

        lat_mask = (lat >= self.lat_range[0]) & (lat <= self.lat_range[1])
        z_nh = z500_field[lat_mask, :].ravel().astype(np.float64)
        z_anom = (z_nh - self.mean_).astype(np.float32)

        # Latitude weighting
        lat_nh = lat[lat_mask]
        w = np.cos(np.deg2rad(lat_nh)).clip(0)
        w = w / (w.mean() + 1e-12)
        W = z500_field.shape[1]
        w_2d = np.tile(w[:, None], (1, W)).ravel()
        z_weighted = z_anom * np.sqrt(w_2d.astype(np.float32))

        # Project into PC space
        pc = (z_weighted @ self.components_.T).reshape(1, -1)  # (1, n_comp)

        # Nearest centroid
        dists = np.linalg.norm(self.centers_ - pc, axis=1)
        return int(np.argmin(dists))

    def predict_batch(self, z500_fields: np.ndarray, lat: np.ndarray) -> np.ndarray:
        """Batch prediction."""
        return np.array([self.predict(z500_fields[i], lat) for i in range(len(z500_fields))])

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Save model parameters to NPZ."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            mean_=self.mean_,
            components_=self.components_,
            centers_=self.centers_,
            lat_mask_=self.lat_mask_.astype(np.int8),
            n_grid_=np.array([self.n_grid_]),
            config=np.array([self.n_components, self.n_clusters]),
            lat_range=np.array(list(self.lat_range)),
        )
        logger.info("[WeatherPatternCLF] model saved to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "WeatherPatternClassifier":
        """Load model from NPZ."""
        path = Path(path)
        data = np.load(path, allow_pickle=False)
        cfg = data["config"]
        lr = data["lat_range"]
        obj = cls(
            n_components=int(cfg[0]),
            n_clusters=int(cfg[1]),
            lat_range=(float(lr[0]), float(lr[1])),
        )
        obj.mean_ = data["mean_"]
        obj.components_ = data["components_"]
        obj.centers_ = data["centers_"]
        obj.lat_mask_ = data["lat_mask_"].astype(bool)
        obj.n_grid_ = int(data["n_grid_"][0])
        return obj


# ---------------------------------------------------------------------------
# HistoricalErrorDB
# ---------------------------------------------------------------------------

DB_SCHEMA = """
CREATE TABLE IF NOT EXISTS error_stats (
    pattern_id   INTEGER NOT NULL,
    model        TEXT    NOT NULL,
    variable     TEXT    NOT NULL,
    region       TEXT    NOT NULL,
    lead_h       INTEGER NOT NULL,
    init_time    TEXT    NOT NULL,    -- ISO format "YYYY-MM-DD HH:MM:SS"
    rmse         REAL    NOT NULL,
    bias         REAL,
    PRIMARY KEY (pattern_id, model, variable, region, lead_h, init_time)
);
CREATE INDEX IF NOT EXISTS idx_query
    ON error_stats (pattern_id, model, variable, region, lead_h);
CREATE INDEX IF NOT EXISTS idx_t0
    ON error_stats (init_time);
"""


class HistoricalErrorDB:
    """
    Historical model error database indexed by weather pattern (SQLite).

    Stores RMSE/BIAS records for each (pattern_id, model, variable, region, lead_h, init_time).
    Queries enforce a t < t₀ filter.

    Usage::

        db = HistoricalErrorDB("precomputed/historical_errors.db")

        # Query (at inference time)
        stats = db.query("pangu", pattern_id=5, region="EU", variable="z500",
                         lead_h=72, t0=datetime(2025, 6, 25))
        # -> {"rmse_mean": .., "rmse_std": .., "p25": .., "p75": ..,
        #     "rank": .., "sample_count": .., "rank_models": [...]}
    """

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.executescript(DB_SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    # ------------------------------------------------------------------
    # Build interface (offline, requires ERA5 ground truth)
    # ------------------------------------------------------------------

    def insert_record(
        self,
        pattern_id: int,
        model: str,
        variable: str,
        region: str,
        lead_h: int,
        init_time: datetime,
        rmse: float,
        bias: Optional[float] = None,
    ) -> None:
        """Insert a single error record."""
        with self._conn() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO error_stats
                   (pattern_id, model, variable, region, lead_h, init_time, rmse, bias)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    int(pattern_id),
                    model,
                    variable,
                    region,
                    int(lead_h),
                    init_time.strftime("%Y-%m-%d %H:%M:%S"),
                    float(rmse),
                    float(bias) if bias is not None else None,
                ),
            )

    def insert_batch(self, records: List[Dict]) -> None:
        """
        Insert records in bulk. Each record is a dict containing fields:
        pattern_id, model, variable, region, lead_h, init_time, rmse, [bias]
        """
        rows = []
        for r in records:
            rows.append((
                int(r["pattern_id"]),
                str(r["model"]),
                str(r["variable"]),
                str(r["region"]),
                int(r["lead_h"]),
                r["init_time"].strftime("%Y-%m-%d %H:%M:%S"),
                float(r["rmse"]),
                float(r.get("bias", 0.0)),
            ))
        with self._conn() as conn:
            conn.executemany(
                """INSERT OR REPLACE INTO error_stats
                   (pattern_id, model, variable, region, lead_h, init_time, rmse, bias)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                rows,
            )
        logger.debug("[HistErrorDB] inserted %d records", len(rows))

    def build_from_forecasts(
        self,
        forecast_errors: List[Dict],
        clf: WeatherPatternClassifier,
        z500_fields: Dict[datetime, np.ndarray],  # t0 -> (H,W) Z500 field
        lat: np.ndarray,
        t0_cutoff: Optional[datetime] = None,
    ) -> int:
        """
        Build the database from a pre-computed list of errors.

        Parameters:
            forecast_errors: list of dicts, each containing:
                {init_time, model, variable, region, lead_h, rmse, [bias]}
            clf:             trained weather pattern classifier
            z500_fields:     {init_time -> Z500 field}, used to predict weather patterns
            lat:             latitude array
            t0_cutoff:       use only records with init_time < t0_cutoff (training-set isolation)

        Returns:
            number of records inserted
        """
        records = []
        for entry in forecast_errors:
            init_time = entry["init_time"]
            if t0_cutoff and init_time >= t0_cutoff:
                continue
            z500 = z500_fields.get(init_time)
            if z500 is None:
                logger.debug("[HistErrorDB] missing Z500 @ %s, skipping", init_time)
                continue
            pattern_id = clf.predict(z500, lat)
            rec = dict(entry)
            rec["pattern_id"] = pattern_id
            records.append(rec)

        if records:
            self.insert_batch(records)
        logger.info("[HistErrorDB] build complete, inserted %d records", len(records))
        return len(records)

    # ------------------------------------------------------------------
    # Query interface (at inference time)
    # ------------------------------------------------------------------

    def query(
        self,
        model: str,
        pattern_id: int,
        region: str,
        variable: str,
        lead_h: int,
        t0: datetime,
        min_samples: int = 5,
        fallback_patterns: Optional[List[int]] = None,
    ) -> Dict:
        """
        Query historical error statistics for the specified conditions.

        Temporal leakage protection: strictly returns only records with init_time < t0.

        Parameters:
            fallback_patterns: supplementary weather patterns to use when the primary pattern
                               has insufficient samples

        Returns dict:
            rmse_mean:     float
            rmse_std:      float
            p25, p75:      float (quartiles)
            bias_mean:     float
            rank:          int (RMSE rank of this model under the same conditions; 1 = best)
            rank_models:   List[Tuple[str, float]] (ranking of all models)
            sample_count:  int
            pattern_id:    int (actual pattern used; -1 indicates global fallback)
        """
        t0_str = t0.strftime("%Y-%m-%d %H:%M:%S")

        # Primary query
        rmse_list = self._fetch_rmse(
            model, pattern_id, region, variable, lead_h, t0_str
        )

        # Fall back to related patterns when sample count is insufficient
        actual_pattern = pattern_id
        if len(rmse_list) < min_samples and fallback_patterns:
            extra = []
            for pid in fallback_patterns:
                if pid == pattern_id:
                    continue
                extra.extend(
                    self._fetch_rmse(model, pid, region, variable, lead_h, t0_str)
                )
            rmse_list = rmse_list + extra
            if rmse_list:
                actual_pattern = -1  # mixed weather patterns

        # Global fallback (ignore weather pattern)
        if len(rmse_list) < min_samples:
            rmse_list = self._fetch_rmse(
                model, None, region, variable, lead_h, t0_str
            )
            actual_pattern = -1

        if not rmse_list:
            return {
                "rmse_mean": float("nan"),
                "rmse_std": float("nan"),
                "p25": float("nan"),
                "p75": float("nan"),
                "bias_mean": float("nan"),
                "rank": -1,
                "rank_models": [],
                "sample_count": 0,
                "pattern_id": actual_pattern,
            }

        arr = np.array(rmse_list)
        rmse_stats = {
            "rmse_mean": float(arr.mean()),
            "rmse_std": float(arr.std()),
            "p25": float(np.percentile(arr, 25)),
            "p75": float(np.percentile(arr, 75)),
        }

        # Rank relative to other models
        rank, rank_models = self._compute_rank(
            model, pattern_id, region, variable, lead_h, t0_str
        )

        # Bias
        bias_list = self._fetch_bias(
            model, pattern_id, region, variable, lead_h, t0_str
        )
        bias_mean = float(np.mean(bias_list)) if bias_list else float("nan")

        return {
            **rmse_stats,
            "bias_mean": bias_mean,
            "rank": rank,
            "rank_models": rank_models,
            "sample_count": len(rmse_list),
            "pattern_id": actual_pattern,
        }

    def query_all_models(
        self,
        models: List[str],
        pattern_id: int,
        region: str,
        variable: str,
        lead_h: int,
        t0: datetime,
    ) -> Dict[str, Dict]:
        """Batch query all models; returns {model → query_result}."""
        return {
            m: self.query(m, pattern_id, region, variable, lead_h, t0)
            for m in models
        }

    def get_history_text(
        self,
        models: List[str],
        pattern_id: int,
        region: str,
        variable: str,
        lead_h: int,
        t0: datetime,
    ) -> str:
        """Generate a historical skill summary text string (used in Qwen prompt context)."""
        results = self.query_all_models(
            models, pattern_id, region, variable, lead_h, t0
        )

        valid = {
            m: r for m, r in results.items()
            if not np.isnan(r["rmse_mean"])
        }
        if not valid:
            return f"[Historical ref] {variable}/{region}/+{lead_h}h: no historical records available"

        # Sort by rmse_mean (ascending)
        ranked = sorted(valid.items(), key=lambda kv: kv[1]["rmse_mean"])
        n_samples = ranked[0][1]["sample_count"]
        pid_used = ranked[0][1]["pattern_id"]
        pid_desc = (
            f"pattern#{pattern_id}"
            if pid_used == pattern_id
            else "global average"
        )

        lines = [
            f"[Historical ref] {variable.upper()}/{region}/+{lead_h}h  "
            f"({pid_desc}, {n_samples} historical samples)"
        ]
        for rank, (model, r) in enumerate(ranked, 1):
            lines.append(
                f"  {rank}. {model:12s}: RMSE={r['rmse_mean']:.3f}"
                f"±{r['rmse_std']:.3f}  "
                f"bias={r['bias_mean']:+.3f}  "
                f"(p25={r['p25']:.3f}, p75={r['p75']:.3f})"
            )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Statistics helpers
    # ------------------------------------------------------------------

    def get_record_count(self) -> int:
        with self._conn() as conn:
            return conn.execute("SELECT COUNT(*) FROM error_stats").fetchone()[0]

    def get_pattern_counts(self) -> Dict[int, int]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT pattern_id, COUNT(*) FROM error_stats GROUP BY pattern_id"
            ).fetchall()
        return {r[0]: r[1] for r in rows}

    # ------------------------------------------------------------------
    # Internal query helpers
    # ------------------------------------------------------------------

    def _fetch_rmse(
        self,
        model: str,
        pattern_id: Optional[int],
        region: str,
        variable: str,
        lead_h: int,
        t0_str: str,
    ) -> List[float]:
        with self._conn() as conn:
            if pattern_id is None:
                rows = conn.execute(
                    """SELECT rmse FROM error_stats
                       WHERE model=? AND variable=? AND region=?
                         AND lead_h=? AND init_time < ?""",
                    (model, variable, region, lead_h, t0_str),
                ).fetchall()
            else:
                rows = conn.execute(
                    """SELECT rmse FROM error_stats
                       WHERE pattern_id=? AND model=? AND variable=?
                         AND region=? AND lead_h=? AND init_time < ?""",
                    (pattern_id, model, variable, region, lead_h, t0_str),
                ).fetchall()
        return [r[0] for r in rows]

    def _fetch_bias(
        self,
        model: str,
        pattern_id: Optional[int],
        region: str,
        variable: str,
        lead_h: int,
        t0_str: str,
    ) -> List[float]:
        with self._conn() as conn:
            if pattern_id is None:
                rows = conn.execute(
                    """SELECT bias FROM error_stats
                       WHERE model=? AND variable=? AND region=?
                         AND lead_h=? AND init_time < ? AND bias IS NOT NULL""",
                    (model, variable, region, lead_h, t0_str),
                ).fetchall()
            else:
                rows = conn.execute(
                    """SELECT bias FROM error_stats
                       WHERE pattern_id=? AND model=? AND variable=?
                         AND region=? AND lead_h=? AND init_time < ?
                         AND bias IS NOT NULL""",
                    (pattern_id, model, variable, region, lead_h, t0_str),
                ).fetchall()
        return [r[0] for r in rows]

    def _compute_rank(
        self,
        model: str,
        pattern_id: Optional[int],
        region: str,
        variable: str,
        lead_h: int,
        t0_str: str,
    ) -> Tuple[int, List[Tuple[str, float]]]:
        """Compute the RMSE rank of model under the same conditions (rank 1 = best)."""
        with self._conn() as conn:
            if pattern_id is None:
                rows = conn.execute(
                    """SELECT model, AVG(rmse) as mean_rmse FROM error_stats
                       WHERE variable=? AND region=? AND lead_h=? AND init_time < ?
                       GROUP BY model ORDER BY mean_rmse ASC""",
                    (variable, region, lead_h, t0_str),
                ).fetchall()
            else:
                rows = conn.execute(
                    """SELECT model, AVG(rmse) as mean_rmse FROM error_stats
                       WHERE pattern_id=? AND variable=? AND region=?
                         AND lead_h=? AND init_time < ?
                       GROUP BY model ORDER BY mean_rmse ASC""",
                    (pattern_id, variable, region, lead_h, t0_str),
                ).fetchall()

        rank_models = [(r[0], float(r[1])) for r in rows]
        rank = next(
            (i + 1 for i, (m, _) in enumerate(rank_models) if m == model),
            -1,
        )
        return rank, rank_models
