"""
agents/generator.py
===================
Generator agent — formats the final output.

Integrates the ensemble forecast state and reasoning history at episode end
into a structured output: forecast arrays + natural-language explanation.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class ForecastOutput:
    """Container for the final episode output."""

    def __init__(
        self,
        init_time: datetime,
        lead_h: int,
        blended_forecast: Dict[str, np.ndarray],
        final_weights: Dict[str, float],
        reasoning: str,
        confidence: float,
        metrics_vs_baseline: Optional[dict] = None,
    ):
        self.init_time = init_time
        self.lead_h = lead_h
        self.valid_time = init_time + timedelta(hours=lead_h)
        self.blended_forecast = blended_forecast
        self.final_weights = final_weights
        self.reasoning = reasoning
        self.confidence = confidence
        self.metrics_vs_baseline = metrics_vs_baseline or {}

    def to_dict(self) -> dict:
        """Serialise to a JSON-compatible dict (excludes large numpy arrays)."""
        return {
            "init_time": self.init_time.isoformat(),
            "lead_h": self.lead_h,
            "valid_time": self.valid_time.isoformat(),
            "final_weights": self.final_weights,
            "reasoning": self.reasoning,
            "confidence": self.confidence,
            "metrics_vs_baseline": self.metrics_vs_baseline,
            "variables_in_forecast": list(self.blended_forecast.keys()),
        }

    def to_text_report(self) -> str:
        """Generate a human-readable forecast report."""
        wt_str = "\n".join(
            f"    {m:<12}: {w:.3f} ({'█' * int(w * 20)})"
            for m, w in sorted(self.final_weights.items(), key=lambda x: -x[1])
        )
        lines = [
            "=" * 60,
            "AgentCast Ensemble Forecast Report",
            "=" * 60,
            f"Init time:  {self.init_time.strftime('%Y-%m-%d %H:00 UTC')}",
            f"Lead time:  +{self.lead_h}h",
            f"Valid time: {self.valid_time.strftime('%Y-%m-%d %H:00 UTC')}",
            "",
            "Final ensemble weights:",
            wt_str,
            "",
            f"Confidence: {self.confidence:.2f}",
            "",
            "Forecaster reasoning:",
            self.reasoning,
        ]
        if self.metrics_vs_baseline:
            lines += ["", "Improvement vs. equal-weight baseline:"]
            for var, m in self.metrics_vs_baseline.items():
                r1 = m.get("r1", float("nan"))
                lines.append(f"    {var}: WRMSE improvement {r1:+.2%}")
        lines.append("=" * 60)
        return "\n".join(lines)


class Generator:
    """
    Final output formatter (deterministic, no LLM required).
    """

    def generate(
        self,
        state: "EpisodeState",  # type: ignore[name-defined]
        reward_components: Optional["RewardComponents"] = None,  # type: ignore[name-defined]
    ) -> ForecastOutput:
        """
        Generate the final output from the episode end state.
        """
        # Aggregate reasoning chain
        reasoning = self._build_reasoning(state)

        # Metrics relative to baseline
        metrics_vs_baseline = {}
        if reward_components and reward_components.per_var:
            for var, m in reward_components.per_var.items():
                metrics_vs_baseline[var] = {"r1": m.get("r1", 0.0)}

        output = ForecastOutput(
            init_time=state.init_time,
            lead_h=state.lead_h,
            blended_forecast=state.blended_forecast,
            final_weights=dict(state.current_weights),
            reasoning=reasoning,
            confidence=getattr(state, "final_confidence", 1.0),
            metrics_vs_baseline=metrics_vs_baseline,
        )

        logger.debug(f"[Generator] generated final output, lead=+{state.lead_h}h, weights={state.current_weights}")
        return output

    def _build_reasoning(self, state: "EpisodeState") -> str:  # type: ignore[name-defined]
        """Aggregate reasoning text from step history."""
        if not state.step_history:
            return "(no tool call history)"

        lines = []
        for i, step in enumerate(state.step_history, 1):
            tool = step.get("tool", "unknown")
            think = step.get("reasoning", "")
            result = step.get("result", {})

            lines.append(f"Step {i} [{tool}]:")
            if think:
                lines.append(f"  Reasoning: {think[:200]}")

            if tool == "set_ensemble_weights":
                n_active = result.get("n_active_models", "?")
                skill = result.get("intermediate_skill_change", float("nan"))
                lines.append(f"  Result: {n_active} active models, intermediate skill change {skill:+.4f}")
            elif tool == "apply_regional_bias_correction":
                lines.append(
                    f"  Result: {result.get('variable')} over {result.get('region')} "
                    f"applied delta={result.get('delta_applied', 0):.2f}"
                )
            elif tool == "finalize_ensemble":
                lines.append("  episode terminated")

        return "\n".join(lines)
