"""
tools/tool_registry.py
======================
JSON Schema definitions for the 5 meteorological ensemble tools.

Compatible with OpenAI function-calling / Qwen tool-use format.
"""

from __future__ import annotations

from typing import Dict, Optional

TOOL_SCHEMAS: Dict[str, dict] = {

    # ------------------------------------------------------------------
    # 1. Set ensemble weights (primary action)
    # ------------------------------------------------------------------
    "set_ensemble_weights": {
        "name": "set_ensemble_weights",
        "description": (
            "Set the blending weights for each member of the NWP ensemble. "
            "Weights must be non-negative and normalized (sum to 1). "
            "This is the most important tool — adjust per-model weights to optimize ensemble forecast accuracy. "
            "A model can be excluded by setting its weight to 0, but it is recommended to retain at least 3 models."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "weights": {
                    "type": "object",
                    "description": (
                        "Mapping from model name to weight value. "
                        "Available models: pangu, stormer, fengwu, fuxi, graphcast, aurora, neuralgcm. "
                        "Weight values are in the range [0, 1] and must sum to 1.0."
                    ),
                    "additionalProperties": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                    },
                },
                "rationale": {
                    "type": "string",
                    "description": "Brief meteorological justification for the chosen weights (optional, used for interpretability).",
                },
            },
            "required": ["weights"],
        },
    },

    # ------------------------------------------------------------------
    # 2. Regional bias correction
    # ------------------------------------------------------------------
    "apply_regional_bias_correction": {
        "name": "apply_regional_bias_correction",
        "description": (
            "Apply an additive bias correction to a specific variable in a specific region of the ensemble mean forecast. "
            "Useful when a known systematic bias exists (e.g., tropical overestimation, mid-latitude cold bias, etc.). "
            "A positive delta increases the field; a negative delta decreases it."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "variable": {
                    "type": "string",
                    "description": "Name of the variable to correct.",
                    "enum": ["z_500", "z_250", "t_850", "t_500", "t2m", "msl", "u_500", "v_500"],
                },
                "region": {
                    "type": "string",
                    "description": "Region over which to apply the correction.",
                    "enum": ["global", "tropics", "extratropics_nh", "extratropics_sh",
                             "europe", "north_america", "east_asia"],
                },
                "delta": {
                    "type": "number",
                    "description": (
                        "Additive correction amount in native physical units. "
                        "z: m²/s² (approx. 1 gpm ≈ 9.8 m²/s²), t: K, msl: Pa, wind: m/s."
                    ),
                },
                "rationale": {
                    "type": "string",
                    "description": "Justification for the bias correction (optional).",
                },
            },
            "required": ["variable", "region", "delta"],
        },
    },

    # ------------------------------------------------------------------
    # 3. Lead-time-varying weights (optional advanced feature)
    # ------------------------------------------------------------------
    "select_lead_time_weights": {
        "name": "select_lead_time_weights",
        "description": (
            "Set different ensemble weight schemes for different forecast lead times. "
            "Useful when some models are accurate at short range but degrade at longer lead times. "
            "Overrides the global weights set by set_ensemble_weights."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "schedule": {
                    "type": "object",
                    "description": (
                        "Mapping from lead time (hours) to a weight dictionary, e.g.: "
                        '{"24": {"pangu": 0.3, "graphcast": 0.4, ...}, '
                        '"120": {"fengwu": 0.4, "graphcast": 0.3, ...}}'
                    ),
                    "additionalProperties": {
                        "type": "object",
                        "additionalProperties": {"type": "number"},
                    },
                },
            },
            "required": ["schedule"],
        },
    },

    # ------------------------------------------------------------------
    # 4. Nudge toward climatology
    # ------------------------------------------------------------------
    "nudge_toward_climatology": {
        "name": "nudge_toward_climatology",
        "description": (
            "Linearly blend the ensemble forecast with the ERA5 climatological mean to suppress anomalous forecast drift. "
            "Recommended for long-range forecasts (>7 days) where uncertainty is very high, "
            "to prevent the forecast from straying outside the climatological distribution. "
            "alpha=0 keeps the model forecast unchanged; alpha=1 replaces it entirely with climatology."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "variable": {
                    "type": "string",
                    "description": "Variable to process, or 'all' to apply to all key variables.",
                    "enum": ["z_500", "z_250", "t_850", "t_500", "t2m", "msl", "u_500", "v_500", "all"],
                },
                "alpha": {
                    "type": "number",
                    "description": "Climatology blending coefficient in range [0, 1]. Recommended: 0.1–0.3 for long-range forecasts.",
                    "minimum": 0.0,
                    "maximum": 1.0,
                },
            },
            "required": ["variable", "alpha"],
        },
    },

    # ------------------------------------------------------------------
    # 5. Finalize action
    # ------------------------------------------------------------------
    "finalize_ensemble": {
        "name": "finalize_ensemble",
        "description": (
            "Declare the ensemble forecast complete and trigger reward computation. "
            "Once this tool is called, the episode ends and no further tool calls will be executed.\n"
            "Submit per-variable ensemble weights via per_var_weights (each meteorological variable "
            "can use different model weights), or submit unified weights for all variables via weights "
            "(for backward compatibility)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "per_var_weights": {
                    "type": "object",
                    "description": (
                        "Per-variable ensemble weight dictionary. Keys are variable names "
                        "(z500/z250/t850/t500/u500/v500/t2m/u10/v10/msl); values are {model: weight} "
                        "sub-dictionaries (weights are auto-normalized; only models with weight > 0 need be included).\n"
                        'Example: {"z500": {"graphcast": 0.55, "pangu": 0.45}, '
                        '"t850": {"fengwu": 0.60, "fuxi": 0.40}}'
                    ),
                    "additionalProperties": {
                        "type": "object",
                        "additionalProperties": {"type": "number", "minimum": 0.0},
                    },
                },
                "weights": {
                    "type": "object",
                    "description": (
                        "(Backward compatible) Unified ensemble weights for all variables. "
                        "Keys are model names; values are non-negative weights (auto-normalized). "
                        "Ignored if per_var_weights is also provided."
                    ),
                    "additionalProperties": {"type": "number", "minimum": 0.0},
                },
                "confidence": {
                    "type": "number",
                    "description": "Confidence in the current ensemble forecast [0, 1].",
                    "minimum": 0.0,
                    "maximum": 1.0,
                },
                "summary": {
                    "type": "string",
                    "description": "Natural-language summary of the final forecast decision (used for interpretability output).",
                },
            },
            "required": [],
        },
    },
}


def get_tool_schema(tool_name: str) -> Optional[dict]:
    """Return the schema for a single tool."""
    return TOOL_SCHEMAS.get(tool_name)


def list_tools() -> list[str]:
    """Return a list of all tool names."""
    return list(TOOL_SCHEMAS.keys())


def tools_to_prompt_string() -> str:
    """
    Format the tool schemas as a tool description block for the Planner system prompt.
    """
    lines = ["Available tools (in recommended call order):\n"]
    for i, (name, schema) in enumerate(TOOL_SCHEMAS.items(), 1):
        desc = schema["description"].split(".")[0]  # first sentence
        params = schema["parameters"].get("properties", {})
        required = schema["parameters"].get("required", [])
        param_list = ", ".join(
            f"{k}{'*' if k in required else ''}"
            for k in params
        )
        lines.append(f"  {i}. {name}({param_list})")
        lines.append(f"     {desc}")
    lines.append("\n  (* required parameters)")
    return "\n".join(lines)
