"""
agents/verifier.py
==================
Physical validity checker (rule-based, deterministic, no LLM required).

Called after each tool execution by the Executor to verify the physical
plausibility of the forecast state.
Returns a list of violations; the violation count affects the reward penalty term.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Physical validity bounds (based on ERA5 historical distribution, with generous margins)
PHYSICAL_BOUNDS = {
    "z_500":  (35000.0, 75000.0),   # m²/s² (global extreme range)
    "z_250":  (80000.0, 130000.0),  # m²/s²
    "t_850":  (200.0,   330.0),     # K
    "t_500":  (180.0,   300.0),     # K
    "t2m":    (183.0,   343.0),     # K (-90°C ~ +70°C)
    "msl":    (87000.0, 108500.0),  # Pa
    "u_500":  (-180.0,  180.0),     # m/s
    "v_500":  (-180.0,  180.0),     # m/s
}

# Weight constraints
WEIGHT_SUM_TOL = 0.02   # tolerance on weight sum
MIN_ACTIVE_MODELS = 1   # minimum number of non-zero-weight models


class PhysicalVerifier:
    """
    Physical validity checker.

    Usage::

        verifier = PhysicalVerifier()
        is_valid, violations = verifier.verify(state)
    """

    def verify(
        self,
        state: "EpisodeState",  # type: ignore[name-defined]
    ) -> Tuple[bool, List[str]]:
        """
        Run all verification checks.

        Returns
        -------
        (is_valid, violations) — is_valid=True means no violations found
        """
        violations: List[str] = []

        # 1. Weight constraint check
        violations.extend(self._check_weights(state.current_weights))

        # 2. Blended forecast physical-range check
        violations.extend(self._check_field_bounds(state.blended_forecast))

        # 3. NaN/Inf check
        violations.extend(self._check_nan_inf(state.blended_forecast))

        is_valid = len(violations) == 0
        if not is_valid:
            logger.warning(f"[Verifier] {len(violations)} physical violation(s) found: {violations[:3]}")

        return is_valid, violations

    def _check_weights(self, weights: Dict[str, float]) -> List[str]:
        viol = []

        if not weights:
            return ["weight dict is empty"]

        # weight sum
        total = sum(weights.values())
        if abs(total - 1.0) > WEIGHT_SUM_TOL:
            viol.append(f"weight sum {total:.4f} deviates from 1.0 by more than tolerance {WEIGHT_SUM_TOL}")

        # negative weights
        neg = [f"{m}={w:.3f}" for m, w in weights.items() if w < -1e-6]
        if neg:
            viol.append(f"negative weights present: {neg}")

        # active model count
        n_active = sum(1 for w in weights.values() if w > 0.01)
        if n_active < MIN_ACTIVE_MODELS:
            viol.append(f"active model count {n_active} < minimum required {MIN_ACTIVE_MODELS}")

        return viol

    def _check_field_bounds(
        self, blended_forecast: Dict[str, Optional[np.ndarray]]
    ) -> List[str]:
        viol = []
        for var, bounds in PHYSICAL_BOUNDS.items():
            arr = blended_forecast.get(var)
            if arr is None:
                continue
            lo, hi = bounds
            if float(arr.min()) < lo:
                viol.append(f"{var}.min={arr.min():.1f} below physical lower bound {lo}")
            if float(arr.max()) > hi:
                viol.append(f"{var}.max={arr.max():.1f} above physical upper bound {hi}")
        return viol

    def _check_nan_inf(
        self, blended_forecast: Dict[str, Optional[np.ndarray]]
    ) -> List[str]:
        viol = []
        for var, arr in blended_forecast.items():
            if arr is None:
                continue
            if not np.isfinite(arr).all():
                n_bad = int(np.sum(~np.isfinite(arr)))
                viol.append(f"{var} contains {n_bad} NaN/Inf value(s)")
        return viol

    def suggest_fix(self, violations: List[str]) -> str:
        """Return natural-language fix suggestions for the violations (to feed back to the Planner)."""
        if not violations:
            return ""
        suggestions = []
        for v in violations:
            if "weight sum" in v:
                suggestions.append("Please call set_ensemble_weights again and ensure the weights sum exactly to 1.0")
            elif "negative weights" in v:
                suggestions.append("All model weights must be \u2265 0; please correct negative values")
            elif "active model count" in v:
                suggestions.append("Please keep at least one non-zero-weight model")
            elif "NaN/Inf" in v:
                suggestions.append("Forecast array contains invalid values; please reduce the magnitude of bias corrections")
            elif "physical" in v.lower() or "lower bound" in v or "upper bound" in v:
                suggestions.append(f"Physical bounds exceeded: {v}. Please check whether the bias correction magnitude is too large")
        return "; ".join(suggestions)
