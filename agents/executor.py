"""
agents/executor.py
==================
Tool-call dispatcher (deterministic, no LLM required).

Receives tool calls from the Planner output, dispatches them to the
corresponding tool functions, and executes them.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, Optional, Tuple

from tools.ensemble_tools import set_ensemble_weights, select_lead_time_weights
from tools.bias_tools import apply_regional_bias_correction, nudge_toward_climatology
from tools.finalize_tool import finalize_ensemble

logger = logging.getLogger(__name__)

# Tool function registry
_TOOL_DISPATCH = {
    "set_ensemble_weights":        set_ensemble_weights,
    "select_lead_time_weights":    select_lead_time_weights,
    "apply_regional_bias_correction": apply_regional_bias_correction,
    "nudge_toward_climatology":    nudge_toward_climatology,
    "finalize_ensemble":           finalize_ensemble,
}

# Parse tool calls from LLM output (two formats supported)
_XML_TOOL_RE = re.compile(
    r"<tool_call>\s*(\{.*?\})\s*</tool_call>",
    re.DOTALL,
)
_FUNC_CALL_RE = re.compile(
    r"```(?:json|tool_call)?\s*(\{.*?\})\s*```",
    re.DOTALL,
)


class Executor:
    """
    Tool-call dispatcher.

    Usage::

        executor = Executor()
        result = executor.execute_from_llm_output(llm_text, state)
    """

    def parse_tool_call(self, llm_output: str) -> Optional[Tuple[str, Dict[str, Any]]]:
        """
        Parse a tool call from LLM output text.

        Supported formats:
          <tool_call>{"name": "...", "arguments": {...}}</tool_call>
          ```json\n{"name": "...", "arguments": {...}}\n```

        Returns
        -------
        (tool_name, arguments) or None if no valid tool call is found
        """
        # Try XML format
        m = _XML_TOOL_RE.search(llm_output)
        if not m:
            m = _FUNC_CALL_RE.search(llm_output)
        if not m:
            # Last resort: try parsing the entire output directly (in case the model outputs raw JSON)
            stripped = llm_output.strip()
            if stripped.startswith("{") and stripped.endswith("}"):
                m_text = stripped
            else:
                logger.warning("[Executor] no tool call format found")
                return None
        else:
            m_text = m.group(1)

        try:
            obj = json.loads(m_text)
        except json.JSONDecodeError as e:
            logger.warning(f"[Executor] JSON parse error: {e}\nRaw text: {m_text[:200]}")
            return None

        tool_name = obj.get("name") or obj.get("tool_name") or obj.get("function")
        arguments = obj.get("arguments") or obj.get("parameters") or obj.get("args") or {}

        if not tool_name:
            logger.warning("[Executor] tool call missing 'name' field")
            return None

        return str(tool_name), dict(arguments)

    def execute(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        state: "EpisodeState",  # type: ignore[name-defined]
    ) -> dict:
        """
        Execute the specified tool.

        Returns
        -------
        Tool execution result dict (contains a 'status' field)
        """
        fn = _TOOL_DISPATCH.get(tool_name)
        if fn is None:
            return {
                "status": "error",
                "message": f"Unknown tool: {tool_name}. Available tools: {list(_TOOL_DISPATCH.keys())}",
            }

        try:
            result = fn(state, **arguments)
        except TypeError as e:
            return {
                "status": "error",
                "message": f"Tool {tool_name} argument error: {e}",
            }
        except Exception as e:
            logger.error(f"[Executor] tool {tool_name} raised an exception: {e}", exc_info=True)
            return {
                "status": "error",
                "message": f"Tool execution exception: {type(e).__name__}: {e}",
            }

        return result

    def execute_from_llm_output(
        self,
        llm_output: str,
        state: "EpisodeState",  # type: ignore[name-defined]
    ) -> Tuple[Optional[Tuple[str, Dict]], dict]:
        """
        Parse and execute the tool call found in LLM output.

        Returns
        -------
        (parsed_call, result)
          parsed_call: (tool_name, arguments) or None
          result: tool execution result dict
        """
        parsed = self.parse_tool_call(llm_output)
        if parsed is None:
            return None, {
                "status": "error",
                "message": "Could not parse a tool call from LLM output",
                "raw_output_snippet": llm_output[:200],
            }

        tool_name, arguments = parsed
        result = self.execute(tool_name, arguments, state)
        return parsed, result
