"""
tools/ensemble_tools.py
=======================
Python implementation of the ensemble weight-setting tools.

Each function receives the current forecast state (EpisodeState) and returns the updated state.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)


def set_ensemble_weights(
    state: "EpisodeState",  # type: ignore[name-defined]
    weights: Dict[str, float],
    rationale: Optional[str] = None,
) -> dict:
    """
    Set the weights for each ensemble member and update state.current_weights.

    Returns a dict with the tool execution result.
    """
    # 1. Normalize
    total = sum(weights.values())
    if total < 1e-9:
        return {"status": "error", "message": "All weights are zero"}

    norm_weights = {m: w / total for m, w in weights.items()}

    # 2. Filter out keys not in the available models
    available = set(state.available_models)
    filtered = {m: w for m, w in norm_weights.items() if m in available}
    if not filtered:
        return {"status": "error", "message": f"None of the models in weights {list(norm_weights.keys())} are available"}

    # Re-normalize after excluding unavailable models
    total2 = sum(filtered.values())
    filtered = {m: w / total2 for m, w in filtered.items()}

    # Assign zero weight to available models that were not specified
    full_weights = {m: filtered.get(m, 0.0) for m in available}

    old_weights = dict(state.current_weights)
    state.current_weights = full_weights

    # 3. Recompute the blended forecast using the new weights
    state.blend_forecast()

    # 4. Compute intermediate skill score (fast downsampled)
    intermediate_skill = state.compute_intermediate_skill()

    result = {
        "status": "ok",
        "weights_set": full_weights,
        "n_active_models": sum(1 for w in full_weights.values() if w > 0.01),
        "intermediate_skill_change": intermediate_skill,
        "rationale": rationale or "",
    }

    logger.debug(f"[set_ensemble_weights] {old_weights} → {full_weights}, skill={intermediate_skill:.4f}")
    return result


def select_lead_time_weights(
    state: "EpisodeState",  # type: ignore[name-defined]
    schedule: Dict[str, Dict[str, float]],
) -> dict:
    """
    Set a lead-time-varying weight schedule.

    schedule: {"24": {model: weight, ...}, "120": {...}, ...}
    The weights for the bracket closest to the current lead_h take effect immediately.
    """
    # Convert string keys to int
    int_schedule: Dict[int, Dict[str, float]] = {}
    for k, v in schedule.items():
        try:
            int_schedule[int(k)] = v
        except (ValueError, TypeError):
            logger.warning(f"[select_lead_time_weights] Invalid lead-time key: {k}, skipping")

    if not int_schedule:
        return {"status": "error", "message": "schedule is empty or malformed"}

    state.lead_time_weights = int_schedule

    # Find the closest lead-time bracket
    lead_h = state.lead_h
    closest_lead = min(int_schedule.keys(), key=lambda x: abs(x - lead_h))
    active_weights = int_schedule[closest_lead]

    # Apply to current state
    result = set_ensemble_weights(state, active_weights, rationale="lead-time-varying weight schedule")
    result["schedule_registered"] = {str(k): v for k, v in int_schedule.items()}
    result["active_lead_bracket"] = closest_lead

    return result
