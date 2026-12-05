"""
env/reward.py
=============
AgentCast multi-objective reward function.

Reward formula:
    R = lead_weight(lead_h) * (2.0*R1 + 0.5*R2 + 0.5*R3) + P

    R1 = mean_key_vars[(WRMSE(emean, era5) - WRMSE(agent, era5)) / WRMSE(emean, era5)]
         - WRMSE improvement rate relative to the equal-weight ensemble mean (primary signal)

    R2 = mean_key_vars[(|BIAS(emean, era5)| - |BIAS(agent, era5)|) / (|BIAS(emean, era5)| + ε)]
         - bias reduction rate

    R3 = tanh(mean_key_vars[ACC(agent, era5, clim) - ACC(emean, era5, clim)])
         - ACC improvement (requires climatology; R3=0 when climatology is unavailable)

    P = -0.1 * len(physical_violation_items)
         - physical validity penalty

Lead-time weights:
    short  (6–48h):    0.5
    medium (48–120h):  1.0  <- greatest ensemble benefit; primary training signal
    long   (120–240h): 0.7

GRPO usage:
    Rewards are normalised within the group: A_i = (R_i - mean) / (std + ε)
    This file provides only raw scalar rewards; normalisation is performed in
    train/rollout_worker.py.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

# Import NWP-Benchmark evaluation functions
_BENCH_ROOT = Path(__file__).resolve().parents[2] / "NWP-Benchmark"
if str(_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(_BENCH_ROOT))

try:
    from src.common.evaluator import compute_all_metrics, lat_weight
    _HAS_EVALUATOR = True
except ImportError:
    _HAS_EVALUATOR = False
    logging.getLogger(__name__).warning(
        "cannot import NWP-Benchmark evaluator; using built-in fallback implementation"
    )

logger = logging.getLogger(__name__)

# Key variable reward weights (consistent with reward_weight in configs/variables.yaml)
KEY_VAR_WEIGHTS = {
    "z_500": 0.30,
    "t_850": 0.20,
    "t2m":   0.15,
    "msl":   0.10,
    "z_250": 0.10,
    "u_500": 0.05,
    "v_500": 0.05,
    "t_500": 0.05,
}

# Lead-time weights
def _lead_weight(lead_h: int) -> float:
    if lead_h <= 48:
        return 0.5
    elif lead_h <= 120:
        return 1.0
    else:
        return 0.7


def _lat_weight_2d(lat: np.ndarray, W: int) -> np.ndarray:
    if _HAS_EVALUATOR:
        w1d = lat_weight(lat)
    else:
        w1d = np.cos(np.deg2rad(lat))
        w1d = np.clip(w1d, 0.0, None)
        w1d = w1d / (w1d.mean() + 1e-12)
    return w1d[:, None] * np.ones((1, W), dtype=np.float64)


def _wrmse(pred: np.ndarray, gt: np.ndarray, w2d: np.ndarray) -> float:
    return float(np.sqrt(np.sum(w2d * (pred - gt) ** 2) / np.sum(w2d)))


def _bias(pred: np.ndarray, gt: np.ndarray, w2d: np.ndarray) -> float:
    return float(np.sum(w2d * (pred - gt)) / np.sum(w2d))


def _acc(pred: np.ndarray, gt: np.ndarray, clim: np.ndarray, w2d: np.ndarray) -> float:
    fa = pred - clim
    oa = gt - clim
    num = np.sum(w2d * fa * oa)
    denom = np.sqrt(np.sum(w2d * fa**2) * np.sum(w2d * oa**2))
    if denom < 1e-12:
        return float("nan")
    return float(num / denom)


class RewardComponents:
    """Named container for reward components; useful for debugging and monitoring."""

    def __init__(
        self,
        r1_wrmse_improvement: float = 0.0,
        r2_bias_reduction: float = 0.0,
        r3_acc_improvement: float = 0.0,
        penalty: float = 0.0,
        lead_weight: float = 1.0,
        total: float = 0.0,
        per_var: Optional[Dict[str, dict]] = None,
    ):
        self.r1 = r1_wrmse_improvement
        self.r2 = r2_bias_reduction
        self.r3 = r3_acc_improvement
        self.penalty = penalty
        self.lead_weight = lead_weight
        self.total = total
        self.per_var = per_var or {}

    def to_dict(self) -> dict:
        return {
            "r1_wrmse_improvement": self.r1,
            "r2_bias_reduction": self.r2,
            "r3_acc_improvement": self.r3,
            "penalty": self.penalty,
            "lead_weight": self.lead_weight,
            "total": self.total,
            "per_var": self.per_var,
        }

    def __repr__(self) -> str:
        return (
            f"Reward(total={self.total:.4f}, "
            f"R1={self.r1:.4f}, R2={self.r2:.4f}, R3={self.r3:.4f}, "
            f"P={self.penalty:.3f}, lw={self.lead_weight:.1f})"
        )


class RewardComputer:
    """
    Compute the multi-objective reward at episode end.

    Parameters
    ----------
    key_vars   : list of variables included in the reward calculation (must have values in all forecasts)
    r1_weight  : weight for R1 (WRMSE improvement), default 2.0
    r2_weight  : weight for R2 (bias reduction), default 0.5
    r3_weight  : weight for R3 (ACC improvement), default 0.5
    penalty_per_violation: penalty per physical violation, default 0.1
    """

    def __init__(
        self,
        key_vars: Optional[List[str]] = None,
        r1_weight: float = 2.0,
        r2_weight: float = 0.5,
        r3_weight: float = 0.5,
        penalty_per_violation: float = 0.1,
        diversity_lambda: float = 0.02,
    ):
        self.key_vars = key_vars or list(KEY_VAR_WEIGHTS.keys())
        self.r1_weight = r1_weight
        self.r2_weight = r2_weight
        self.r3_weight = r3_weight
        self.penalty_per_violation = penalty_per_violation
        self.diversity_lambda = diversity_lambda  # weight diversity regularisation

    def compute(
        self,
        agent_forecast: Dict[str, np.ndarray],    # {var → (H,W)} agent blended forecast
        emean_forecast: Dict[str, np.ndarray],    # {var → (H,W)} equal-weight ensemble mean (baseline)
        era5_gt: Dict[str, np.ndarray],            # {var → (H,W)} ERA5 ground truth
        lat: np.ndarray,                           # (H,) latitude
        lead_h: int,
        violation_flags: Optional[List[str]] = None,
        climatology: Optional[Dict[str, np.ndarray]] = None,  # {var → (H,W)} climatology
        agent_weights: Optional[Dict[str, float]] = None,     # used for diversity regularisation
    ) -> RewardComponents:
        """
        Compute the reward at episode termination.

        Returns
        -------
        RewardComponents object containing each component and the total reward
        """
        W = lat.shape[0]  # Note: lat is actually the H dimension here
        # Correct handling: lat is H rows; W is obtained from the array shape
        if "z_500" in era5_gt:
            _H, _W = era5_gt["z_500"].shape
        else:
            _H = len(lat)
            _W = 1440  # default

        w2d = _lat_weight_2d(lat, _W)

        r1_vals: List[float] = []
        r2_vals: List[float] = []
        r3_vals: List[float] = []
        per_var: Dict[str, dict] = {}

        for var in self.key_vars:
            if var not in era5_gt or var not in agent_forecast or var not in emean_forecast:
                continue

            gt = era5_gt[var].astype(np.float64)
            pred_agent = agent_forecast[var].astype(np.float64)
            pred_emean = emean_forecast[var].astype(np.float64)

            # Ensure shape consistency (agent forecast is on the standard grid; gt should be too)
            if pred_agent.shape != gt.shape:
                logger.warning(f"[Reward] {var} shape mismatch: agent={pred_agent.shape}, gt={gt.shape}")
                continue

            # Local w2d matching this variable's grid width
            vw2d = _lat_weight_2d(lat, gt.shape[1]) if gt.shape[1] != _W else w2d

            wrmse_agent = _wrmse(pred_agent, gt, vw2d)
            wrmse_emean = _wrmse(pred_emean, gt, vw2d)
            bias_agent = _bias(pred_agent, gt, vw2d)
            bias_emean = _bias(pred_emean, gt, vw2d)

            # R1: WRMSE relative improvement (positive = better than baseline)
            if wrmse_emean > 1e-9:
                r1 = (wrmse_emean - wrmse_agent) / wrmse_emean
            else:
                r1 = 0.0

            # R2: absolute bias reduction (positive = bias decreased)
            bias_base = abs(bias_emean) + 1e-9
            r2 = (abs(bias_emean) - abs(bias_agent)) / bias_base

            # R3: ACC improvement
            r3 = 0.0
            if climatology and var in climatology:
                clim = climatology[var].astype(np.float64)
                if clim.shape == gt.shape:
                    acc_agent = _acc(pred_agent, gt, clim, vw2d)
                    acc_emean = _acc(pred_emean, gt, clim, vw2d)
                    if not (np.isnan(acc_agent) or np.isnan(acc_emean)):
                        r3 = float(acc_agent - acc_emean)

            vw = KEY_VAR_WEIGHTS.get(var, 1.0 / len(self.key_vars))
            r1_vals.append(r1 * vw)
            r2_vals.append(r2 * vw)
            r3_vals.append(r3 * vw)

            per_var[var] = {
                "wrmse_agent": wrmse_agent,
                "wrmse_emean": wrmse_emean,
                "bias_agent": bias_agent,
                "bias_emean": bias_emean,
                "r1": r1,
                "r2": r2,
                "r3": r3,
            }

        if not r1_vals:
            logger.warning("[Reward] no valid variables to compute reward, returning -1.0")
            return RewardComponents(total=-1.0, lead_weight=_lead_weight(lead_h))

        # Weighted aggregation (weights are already multiplied per variable; sum / sum_weights here)
        w_total = sum(KEY_VAR_WEIGHTS.get(v, 1.0 / len(self.key_vars)) for v in per_var)
        r1_agg = sum(r1_vals) / (w_total + 1e-9)
        r2_agg = sum(r2_vals) / (w_total + 1e-9)
        r3_agg = float(np.tanh(sum(r3_vals) / (w_total + 1e-9)))

        # Physical penalty
        n_violations = len(violation_flags) if violation_flags else 0
        penalty = -self.penalty_per_violation * n_violations

        # Diversity regularisation (prevents weight collapse to a single model)
        diversity_penalty = 0.0
        if agent_weights and len(agent_weights) > 1:
            weights_arr = np.array(list(agent_weights.values()), dtype=np.float64)
            weights_arr = weights_arr / (weights_arr.sum() + 1e-9)
            n = len(weights_arr)
            uniform = np.ones(n) / n
            kl_div = float(np.sum(weights_arr * np.log(weights_arr / (uniform + 1e-9) + 1e-9)))
            diversity_penalty = -self.diversity_lambda * kl_div

        lw = _lead_weight(lead_h)
        raw = self.r1_weight * r1_agg + self.r2_weight * r2_agg + self.r3_weight * r3_agg
        total = lw * raw + penalty + diversity_penalty

        return RewardComponents(
            r1_wrmse_improvement=r1_agg,
            r2_bias_reduction=r2_agg,
            r3_acc_improvement=r3_agg,
            penalty=penalty + diversity_penalty,
            lead_weight=lw,
            total=total,
            per_var=per_var,
        )

    def compute_intermediate(
        self,
        agent_forecast: Dict[str, np.ndarray],
        emean_forecast: Dict[str, np.ndarray],
        era5_gt: Dict[str, np.ndarray],
        lat: np.ndarray,
        downsample_factor: int = 4,
    ) -> float:
        """
        Fast intermediate reward (1° downsampling): provides a dense reward signal to
        alleviate the sparse-reward problem. Only computes WRMSE improvement for z_500 and t_850.
        """
        fast_vars = ["z_500", "t_850"]
        r1_vals = []

        for var in fast_vars:
            if var not in era5_gt or var not in agent_forecast or var not in emean_forecast:
                continue

            step = downsample_factor
            gt_ds = era5_gt[var][::step, ::step].astype(np.float64)
            pred_a_ds = agent_forecast[var][::step, ::step].astype(np.float64)
            pred_e_ds = emean_forecast[var][::step, ::step].astype(np.float64)
            lat_ds = lat[::step]

            if gt_ds.shape[0] == 0:
                continue

            H_ds, W_ds = gt_ds.shape
            w2d_ds = _lat_weight_2d(lat_ds, W_ds)

            wrmse_a = _wrmse(pred_a_ds, gt_ds, w2d_ds)
            wrmse_e = _wrmse(pred_e_ds, gt_ds, w2d_ds)

            if wrmse_e > 1e-9:
                r1_vals.append((wrmse_e - wrmse_a) / wrmse_e)

        if not r1_vals:
            return 0.0

        return float(np.mean(r1_vals)) * 0.3  # scale to avoid dominating the episode-terminal reward


def compute_grpo_advantages(rewards: List[float], eps: float = 1e-8) -> List[float]:
    """
    GRPO within-group normalised advantages.

    Parameters
    ----------
    rewards : raw rewards for G rollouts of the same prompt
    eps     : numerical stability term

    Returns
    -------
    list of advantages with the same length as rewards
    """
    arr = np.array(rewards, dtype=np.float64)
    mean = arr.mean()
    std = arr.std()
    return list((arr - mean) / (std + eps))
