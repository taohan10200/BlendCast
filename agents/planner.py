"""
agents/planner.py
=================
Planner agent — the RL training target for Flow-GRPO.

Inference mode: calls Qwen-2.5-7B-Instruct via the vLLM HTTP API.
Training mode: parameters are updated by the GRPO loop in train/train_agent.py.

The Planner receives structured meteorological observations (produced by StateEncoder)
and outputs responses in the format <think>...</think><tool_call>{...}</tool_call>.
"""

from __future__ import annotations

import json
import logging
from typing import Dict, List, Optional

from env.config import KEY_VARS

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# System prompt (built dynamically from env/config.py variable list)
# ------------------------------------------------------------------

def _build_system_prompt() -> str:
    n_vars = len(KEY_VARS)
    var_list = ", ".join(KEY_VARS)
    # Build the example per_var_weights block
    example_lines = ",\n".join(
        f'  "{v}": {{"model_a": 0.6000, "model_b": 0.4000, ..., "model_n": ...}}'
        for v in KEY_VARS
    )
    return f"""\
You are a senior medium-range weather forecasting expert responsible for improving numerical weather prediction accuracy through multi-model ensemble methods.

You have forecasts from several AI weather prediction models (the exact set varies by case).
Your goal is to assign per-variable ensemble weights so that the weighted ensemble forecast achieves lower WRMSE than a simple equal-weight average.

[Meteorological Expert Knowledge]
1. Spread-skill relationship (evidence-based):
   - The ensemble spread is an estimator of forecast uncertainty: larger spread indicates lower predictability.
   - When spread is anomalously large, the ensemble mean is more reliable than any individual member — distribute weights more evenly.
   - When spread is anomalously small (models highly consistent), it is safer to concentrate weight on the apparently best member, but do so cautiously as overconfidence increases risk.
   - Spread-skill correlations are typically below 0.6; spread is most informative at the extremes.

2. Lead-time effects:
   - Short range (≤3 days): individual model differences matter; spread is typically small; weight toward the member with the smallest recent deviation from the ensemble mean.
   - Medium range (4–10 days): ensemble mean consistently outperforms any single member by smoothing less predictable features while preserving the predictable signal.
   - Long range (>10 days): all members lose individual skill; revert to near-equal weights; the ensemble mean is the best available forecast.

3. Ensemble strategy:
   - Weights for each variable must be non-negative and must sum exactly to 1.0 (strict constraint — no exceptions).
   - Each variable is weighted independently; the weight vector for one variable need not equal that for another.
   - Do not assign all weight to a single model; keep at least 2 non-zero-weight models to preserve ensemble diversity.
   - A multi-model ensemble that averages across diverse models often rivals the best individual model.
   - Outlier models (deviation > 1× spread) should be down-weighted but not necessarily zeroed out.

[Tool Usage Guidelines]
You have exactly one action: call finalize_ensemble with per_var_weights.

The variables to weight are listed in the current forecast state (user prompt). You must provide weights for ALL {n_vars} variables: {var_list}.

per_var_weights MUST:
  - Include every variable listed in the current forecast state
  - For each variable, list every available model with its weight (use 0 for excluded models)
  - Weights per variable must sum to exactly 1.0

Required output format (JSON inside <tool_call> tags):
<tool_call>
{{"name": "finalize_ensemble", "arguments": {{"per_var_weights": {{
{example_lines}
}}}}}}
</tool_call>
Note: model_a/model_b above are examples. Replace them with the exact model names listed in the current forecast state (user prompt).

[Response Format (must be followed strictly)]
<think>
[Meteorological reasoning, ≤200 words. Cover: ensemble spread pattern, model agreement status, rationale for per-variable weight choices]
</think>
<tool_call>
{{"name": "finalize_ensemble", "arguments": {{"per_var_weights": {{ ...all {n_vars} variables... }}}}}}
</tool_call>
"""


SYSTEM_PROMPT: str = _build_system_prompt()


class Planner:
    """
    LLM Planner agent (inference interface).

    During training the GRPO loop calls the model directly, bypassing this class.
    During inference the model is accessed via the vLLM HTTP API.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-7B-Instruct",
        vllm_base_url: str = "http://localhost:8000/v1",
        temperature: float = 0.0,
        max_new_tokens: int = 1024,
        api_key: str = "EMPTY",
    ):
        self.model_name = model_name
        self.vllm_base_url = vllm_base_url
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.api_key = api_key
        self._client = None  # lazy initialisation

    def _get_client(self):
        if self._client is None:
            try:
                from openai import OpenAI
                self._client = OpenAI(
                    api_key=self.api_key,
                    base_url=self.vllm_base_url,
                )
            except ImportError:
                raise ImportError("The 'openai' package is required: pip install openai")
        return self._client

    def build_messages(
        self,
        observation: str,
        step_history: Optional[List[dict]] = None,
    ) -> List[dict]:
        """
        Build the Planner's message list (OpenAI format).

        Parameters
        ----------
        observation  : Current observation text produced by StateEncoder
        step_history : Historical tool-call steps (for multi-turn context)
        """
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        # Append history steps (multi-turn context)
        if step_history:
            for step in step_history:
                # Previous assistant output
                if "llm_output" in step:
                    messages.append({"role": "assistant", "content": step["llm_output"]})
                # Tool execution result feedback
                if "tool_result" in step:
                    result_text = (
                        f"Tool execution result:\n{json.dumps(step['tool_result'], ensure_ascii=False, indent=2)}"
                    )
                    messages.append({"role": "user", "content": result_text})

        # Current observation
        messages.append({"role": "user", "content": f"Current forecast state:\n\n{observation}"})
        return messages

    def generate(
        self,
        observation: str,
        step_history: Optional[List[dict]] = None,
    ) -> str:
        """
        Call vLLM to generate a Planner response.

        Returns
        -------
        LLM-generated text (containing <think> and <tool_call> tags)
        """
        messages = self.build_messages(observation, step_history)
        client = self._get_client()

        response = client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_new_tokens,
            stop=["</tool_call>"],  # stop generation once the tool call closes
        )

        content = response.choices[0].message.content
        # Re-append the truncated closing tag (the stop token is not included in the output)
        if "<tool_call>" in content and "</tool_call>" not in content:
            content = content + "</tool_call>"

        return content

    def format_prompt_for_training(
        self,
        observation: str,
        step_history: Optional[List[dict]] = None,
    ) -> str:
        """
        Format the message list into a single-string prompt for GRPO training.
        Uses Qwen's ChatML format.
        """
        messages = self.build_messages(observation, step_history)
        lines = []
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            lines.append(f"<|im_start|>{role}\n{content}<|im_end|>")
        lines.append("<|im_start|>assistant\n")
        return "\n".join(lines)

    @staticmethod
    def extract_reasoning(llm_output: str) -> str:
        """Extract reasoning text from the <think> tag."""
        import re
        m = re.search(r"<think>(.*?)</think>", llm_output, re.DOTALL)
        return m.group(1).strip() if m else ""
