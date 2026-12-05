"""
tools/finalize_tool.py
======================
Terminal action: declare the episode complete and trigger reward computation.
"""

from __future__ import annotations

from typing import Dict, Optional


def finalize_ensemble(
    state: "EpisodeState",  # type: ignore[name-defined]
    weights: Optional[Dict[str, float]] = None,
    confidence: Optional[float] = None,
    summary: Optional[str] = None,
) -> dict:
    """
    Mark the episode as complete, optionally submitting the final ensemble weights.

    Parameters
    ----------
    weights   : Final ensemble weight dictionary. If provided, overrides state.current_weights;
                if omitted, the currently set weights (state.current_weights) are used.
    confidence: Confidence in the current ensemble forecast [0, 1].
    summary   : Natural-language summary of the final forecast decision.

    Once this function is called, the loop in ensemble_env.py will terminate
    and the final reward will be computed.
    """
    if weights is not None:
        # Normalize weights
        total = sum(weights.values())
        if total > 1e-9:
            normed = {m: w / total for m, w in weights.items()}
            state.current_weights.update(normed)

    state.done = True
    state.final_summary = summary or ""
    state.final_confidence = confidence if confidence is not None else 1.0

    return {
        "status": "finalized",
        "confidence": state.final_confidence,
        "summary": state.final_summary,
        "total_steps": len(state.step_history),
        "final_weights": dict(state.current_weights),
    }
