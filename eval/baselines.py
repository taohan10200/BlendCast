"""
eval/baselines.py
=================
Baseline ensemble method implementations (for comparison with the AgentCast agent).

4 baselines: 
  1. equal_weight    equal-weight ensemble mean (1/7)
  2. skill_weight    skill-weighted (weights proportional to inverse historical WRMSE)
  3. best_single     oracle single model (historically best at each lead)
  4. persistence     ERA5 persistence forecast (uses the init_time analysis field as the forecast)
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

_BENCH_ROOT = Path(__file__).resolve().parents[2] / "NWP-Benchmark"
if str(_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(_BENCH_ROOT))

try:
    from src.common.evaluator import compute_all_metrics
    _HAS_EVALUATOR = True
except ImportError:
    _HAS_EVALUATOR = False

logger = logging.getLogger(__name__)

KEY_VARS = ["z_500", "z_250", "t_850", "t_500", "u_500", "v_500", "t2m", "msl"]

# Display names for baselines
BASELINE_LABELS = {
    "equal_weight": "equal-weight ensemble mean",
    "skill_weight": "Skill-weighted ensemble",
    "best_single":  "oracle single model",
    "persistence":  "ERA5 Persistence",
}


class BaselineEvaluator:
    """
    Compute forecast metrics for each baseline method.

    Parameters
    ----------
    cfg_root        : AgentCast project root directory (contains configs/)
    skill_csv_dir   : NWP-Benchmark reports/ directory (used for skill weighting)
    """

    def __init__(
        self,
        cfg_root: Path,
        skill_csv_dir: Optional[Path] = None,
    ):
        self.cfg_root = Path(cfg_root)
        self.skill_csv_dir = skill_csv_dir

        with open(self.cfg_root / "configs" / "model_metadata.yaml") as f:
            meta = yaml.safe_load(f)
        self.skill_rank: dict = meta.get("skill_rank", {})
        self.var_support: dict = meta.get("variable_support", {})

    # ------------------------------------------------------------------
    # Baseline 1: equal-weight ensemble mean
    # ------------------------------------------------------------------

    def equal_weight_blend(
        self,
        forecasts: Dict[str, Dict[str, np.ndarray]],   # {model → {var → (H,W)}}
        variable: str,
    ) -> Optional[np.ndarray]:
        """Return equal-weight blended forecast (H,W)."""
        arrs = [
            v[variable].astype(np.float64)
            for v in forecasts.values()
            if variable in v and v[variable] is not None
        ]
        if not arrs:
            return None
        return np.mean(arrs, axis=0).astype(np.float32)

    # ------------------------------------------------------------------
    # Baseline 2: Skill-weighted ensemble
    # ------------------------------------------------------------------

    def skill_weight_blend(
        self,
        forecasts: Dict[str, Dict[str, np.ndarray]],
        variable: str,
        lead_h: int,
    ) -> Optional[np.ndarray]:
        """
        Blend according to historical skill ranking.
        weights ∝ 1 / rank (lower rank means larger weight).
        """
        lead_key = self._nearest_lead_key(lead_h)
        rank_data = self.skill_rank.get("z_500", {}).get(lead_key, {})  # use z_500 ranking as a proxy

        weights: Dict[str, float] = {}
        for model, arr_dict in forecasts.items():
            if variable not in arr_dict or arr_dict[variable] is None:
                continue
            rank = rank_data.get(model, 7)  # default worst rank
            if rank is None:
                rank = 7
            weights[model] = 1.0 / float(rank)

        if not weights:
            return None

        total = sum(weights.values())
        result = np.zeros_like(list(forecasts.values())[0].get(variable, np.zeros((721, 1440))), dtype=np.float64)
        for model, w in weights.items():
            result += (w / total) * forecasts[model][variable].astype(np.float64)
        return result.astype(np.float32)

    # ------------------------------------------------------------------
    # Baseline 3: oracle single model
    # ------------------------------------------------------------------

    def best_single_model(
        self,
        variable: str,
        lead_h: int,
    ) -> str:
        """Return the historical oracle single-model name."""
        lead_key = self._nearest_lead_key(lead_h)
        rank_data = self.skill_rank.get(variable, self.skill_rank.get("z_500", {})).get(lead_key, {})
        if not rank_data:
            return "graphcast"  # default
        valid = {m: r for m, r in rank_data.items() if r is not None}
        if not valid:
            return "graphcast"
        return min(valid.items(), key=lambda x: x[1])[0]

    # ------------------------------------------------------------------
    # evaluationEntry point
    # ------------------------------------------------------------------

    def evaluate_all_baselines(
        self,
        forecasts: Dict[str, Dict[str, np.ndarray]],
        era5_gt: Dict[str, np.ndarray],
        lat: np.ndarray,
        lead_h: int,
        agent_forecast: Optional[Dict[str, np.ndarray]] = None,
    ) -> dict:
        """
        Compute all baselines and (optional)agent forecast metrics.

        Returns
        -------
        Result dict structure: 
          {
            "equal_weight": {"z_500": {"wrmse": ..., "bias": ...}, ...},
            "skill_weight": {...},
            "best_single":  {...},
            "agent":        {...},  # if provided agent_forecast
          }
        """
        results: dict = {}

        # equal-weight ensemble mean
        ew_forecast = {
            var: self.equal_weight_blend(forecasts, var)
            for var in KEY_VARS
        }
        results["equal_weight"] = self._compute_metrics(ew_forecast, era5_gt, lat)

        # Skill-weighted ensemble
        sw_forecast = {
            var: self.skill_weight_blend(forecasts, var, lead_h)
            for var in KEY_VARS
        }
        results["skill_weight"] = self._compute_metrics(sw_forecast, era5_gt, lat)

        # oracle single model
        best_model = self.best_single_model("z_500", lead_h)
        if best_model in forecasts:
            results["best_single"] = self._compute_metrics(
                {var: forecasts[best_model].get(var) for var in KEY_VARS},
                era5_gt, lat,
            )
            results["best_single"]["model_name"] = best_model

        # Agent forecast (if provided)
        if agent_forecast:
            results["agent"] = self._compute_metrics(agent_forecast, era5_gt, lat)

        # compute agent relative to equal-weight baselineskill score
        if "agent" in results and "equal_weight" in results:
            results["agent_skill_scores"] = self._compute_skill_scores(
                results["agent"], results["equal_weight"]
            )

        return results

    def _compute_metrics(
        self,
        forecast: Dict[str, Optional[np.ndarray]],
        era5_gt: Dict[str, np.ndarray],
        lat: np.ndarray,
    ) -> dict:
        """Compute WRMSE/BIAS/MAE (all key variables)."""
        metrics: dict = {}
        for var in KEY_VARS:
            pred = forecast.get(var)
            gt = era5_gt.get(var)
            if pred is None or gt is None:
                continue
            if pred.shape != gt.shape:
                continue

            # compose as (1,H,W) call compute_all_metrics
            V_pred = pred[np.newaxis, ...]
            V_gt = gt[np.newaxis, ...]

            if _HAS_EVALUATOR:
                m = compute_all_metrics(V_pred, V_gt, lat)
                metrics[var] = {
                    "wrmse": float(m["wrmse"][0]),
                    "bias":  float(m["bias"][0]),
                    "mae":   float(m["mae"][0]),
                }
            else:
                # built-in fallback
                w1d = np.cos(np.deg2rad(lat))
                w1d = np.clip(w1d, 0.0, None) / (w1d.mean() + 1e-12)
                w2d = w1d[:, None] * np.ones((1, gt.shape[1]))
                diff = pred.astype(np.float64) - gt.astype(np.float64)
                wrmse = float(np.sqrt(np.sum(w2d * diff**2) / np.sum(w2d)))
                bias = float(np.sum(w2d * diff) / np.sum(w2d))
                mae = float(np.sum(w2d * np.abs(diff)) / np.sum(w2d))
                metrics[var] = {"wrmse": wrmse, "bias": bias, "mae": mae}

        return metrics

    def _compute_skill_scores(
        self,
        agent_metrics: dict,
        baseline_metrics: dict,
    ) -> dict:
        """
        skill score: Skill = 1 - WRMSE(agent) / WRMSE(baseline)
        positive values indicate improvement over the baseline.
        """
        scores: dict = {}
        for var in KEY_VARS:
            if var not in agent_metrics or var not in baseline_metrics:
                continue
            wrmse_agent = agent_metrics[var].get("wrmse", float("nan"))
            wrmse_base = baseline_metrics[var].get("wrmse", float("nan"))
            if wrmse_base > 1e-9:
                scores[var] = 1.0 - wrmse_agent / wrmse_base
        if scores:
            scores["mean"] = float(np.mean(list(scores.values())))
        return scores

    def _nearest_lead_key(self, lead_h: int) -> str:
        lead_map = {24: "lead_24h", 48: "lead_48h", 72: "lead_72h",
                    120: "lead_120h", 168: "lead_168h", 240: "lead_240h"}
        return min(lead_map.items(), key=lambda x: abs(x[0] - lead_h))[1]
