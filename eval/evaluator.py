"""
eval/evaluator.py
=================
AgentCast full evaluation suite.

run agent inference on all test cases , 
compare against four baselines , generate a skill-score report.
"""

from __future__ import annotations

import csv
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from data.case_catalog import CaseCatalog
from env.ensemble_env import EnsembleEnv
from env.model_cache import _STD_LAT
from agents.planner import Planner
from agents.executor import Executor
from agents.verifier import PhysicalVerifier
from agents.generator import Generator
from train.rollout_worker import RolloutWorker
from eval.baselines import BaselineEvaluator, KEY_VARS

logger = logging.getLogger(__name__)


class AgentCastEvaluator:
    """
    run full evaluation.

    Usage::

        evaluator = AgentCastEvaluator(cfg_root, checkpoint_path)
        results = evaluator.evaluate(split="test", output_csv="results/test.csv")
    """

    def __init__(
        self,
        cfg_root: Path,
        checkpoint_path: Optional[Path] = None,
        cache_root: Optional[Path] = None,
        era5_root: Optional[Path] = None,
        vllm_base_url: str = "http://localhost:8000/v1",
        temperature: float = 0.0,
    ):
        self.cfg_root = Path(cfg_root)
        self.checkpoint_path = checkpoint_path

        self.env = EnsembleEnv(
            cfg_root=self.cfg_root,
            cache_root=cache_root or self.cfg_root / "precomputed",
            era5_root=era5_root,
        )
        self.baseline_eval = BaselineEvaluator(self.cfg_root)

        self.planner = Planner(
            vllm_base_url=vllm_base_url,
            temperature=temperature,
        )
        self.executor = Executor()
        self.verifier = PhysicalVerifier()
        self.generator = Generator()

        self.worker = RolloutWorker(
            env=self.env,
            planner=self.planner,
            executor=self.executor,
            verifier=self.verifier,
            generator=self.generator,
            temperature=temperature,
            max_tool_steps=4,
        )

    def evaluate(
        self,
        split_path: str,
        output_csv: Optional[str] = None,
        output_json: Optional[str] = None,
        max_cases: Optional[int] = None,
        lead_times: Optional[List[int]] = None,
        variables: Optional[List[str]] = None,
    ) -> dict:
        """
        run full evaluation on the test set.

        Parameters
        ----------
        split_path : case directory JSON filePaths
        output_csv : output CSV Paths (one row per case x variable x method)
        output_json: summary JSON output path
        max_cases  : limit number of evaluation cases (for debugging)
        lead_times : evaluate only specified leads
        variables  : evaluate only specified variables
        """
        catalog = CaseCatalog.from_json(split_path)
        if lead_times:
            catalog.records = [r for r in catalog.records if r.lead_h in lead_times]
        if max_cases:
            catalog.records = catalog.records[:max_cases]

        target_vars = variables or KEY_VARS
        logger.info(f"[Evaluator] startevaluation {len(catalog)} cases , variable: {target_vars}")

        all_rows: List[dict] = []
        skill_accumulator: Dict[str, Dict[str, List[float]]] = {}  # {method: {var: [scores]}}

        for i, record in enumerate(catalog):
            logger.info(
                f"[Evaluator] case {i+1}/{len(catalog)}: "
                f"{record.init_time.strftime('%Y%m%d%H')} +{record.lead_h}h"
            )

            # run agent episode
            traj = self.worker.run_episode(record)
            if not traj.success:
                logger.warning(f"  Episode failed , skipping")
                continue

            # fetch forecasts for each model (used for baseline computation)
            try:
                state = self.env.reset(record.init_time, record.lead_h)
                model_forecasts = {
                    m: {
                        var: state.forecasts[m].get_std_grid(var)
                        for var in target_vars
                    }
                    for m in state.available_models
                }
                era5_gt = state.era5_gt
            except Exception as e:
                logger.warning(f"  dataload failed: {e}")
                continue

            if not era5_gt:
                logger.warning("  ERA5 truthnot available , skipping")
                continue

            # fetch the agent forecast (rebuild from the final episode state)
            # simplification: rerun the episode (should be restored from trajectory in production)
            try:
                agent_state = self.env.reset(record.init_time, record.lead_h)
                # apply weights recorded in the trajectory
                if traj.steps:
                    last_weights_step = None
                    for step in traj.steps:
                        if step.tool_name == "set_ensemble_weights" and step.tool_args:
                            last_weights_step = step.tool_args.get("weights", {})
                    if last_weights_step:
                        from tools.ensemble_tools import set_ensemble_weights
                        set_ensemble_weights(agent_state, last_weights_step)
                agent_forecast = agent_state.blended_forecast
            except Exception as e:
                logger.warning(f"  agent forecast reconstruction failed: {e} , using equal-weight mean instead")
                agent_forecast = None

            # compute metrics for all baselines and the agent
            eval_results = self.baseline_eval.evaluate_all_baselines(
                forecasts=model_forecasts,
                era5_gt=era5_gt,
                lat=_STD_LAT,
                lead_h=record.lead_h,
                agent_forecast=agent_forecast,
            )

            # record results
            for method, metrics in eval_results.items():
                if method == "agent_skill_scores":
                    continue
                for var, m in metrics.items():
                    if not isinstance(m, dict):
                        continue
                    if var not in target_vars:
                        continue
                    row = {
                        "init_time": record.init_time.strftime("%Y%m%d%H"),
                        "lead_h": record.lead_h,
                        "method": method,
                        "variable": var,
                        "wrmse": m.get("wrmse", float("nan")),
                        "bias":  m.get("bias", float("nan")),
                        "mae":   m.get("mae", float("nan")),
                    }
                    all_rows.append(row)

                    # accumulate skill score
                    if method not in skill_accumulator:
                        skill_accumulator[method] = {}
                    if var not in skill_accumulator[method]:
                        skill_accumulator[method][var] = []
                    if not np.isnan(m.get("wrmse", float("nan"))):
                        skill_accumulator[method][var].append(m["wrmse"])

        # Saving CSV
        if output_csv and all_rows:
            self._save_csv(all_rows, output_csv)
            logger.info(f"[Evaluator] CSV saved to: {output_csv}")

        # summary statistics
        summary = self._compute_summary(skill_accumulator)

        if output_json:
            Path(output_json).parent.mkdir(parents=True, exist_ok=True)
            with open(output_json, "w") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
            logger.info(f"[Evaluator] summary saved to: {output_json}")

        self._print_summary(summary)
        return summary

    def _save_csv(self, rows: List[dict], path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    def _compute_summary(
        self, accumulator: Dict[str, Dict[str, List[float]]]
    ) -> dict:
        """compute mean WRMSE and skill score for each method and variable."""
        summary: dict = {"methods": {}}

        for method, var_dict in accumulator.items():
            summary["methods"][method] = {}
            for var, wrmse_list in var_dict.items():
                if wrmse_list:
                    summary["methods"][method][var] = {
                        "mean_wrmse": float(np.mean(wrmse_list)),
                        "n_cases": len(wrmse_list),
                    }

        # computerelative to equal-weight baselineskill score
        if "equal_weight" in summary["methods"] and "agent" in summary["methods"]:
            skill_scores: dict = {}
            for var in KEY_VARS:
                ew_m = summary["methods"]["equal_weight"].get(var, {}).get("mean_wrmse")
                ag_m = summary["methods"]["agent"].get(var, {}).get("mean_wrmse")
                if ew_m and ag_m and ew_m > 1e-9:
                    skill_scores[var] = 1.0 - ag_m / ew_m
            if skill_scores:
                skill_scores["mean"] = float(np.mean(list(skill_scores.values())))
            summary["agent_skill_vs_equal_weight"] = skill_scores

        return summary

    def _print_summary(self, summary: dict) -> None:
        """print evaluation summary table."""
        print("\n" + "=" * 70)
        print("AgentCast evaluation summary")
        print("=" * 70)

        methods = list(summary.get("methods", {}).keys())
        header = f"{'variable':<12}" + "".join(f"{m[:10]:>14}" for m in methods)
        print(header)
        print("-" * len(header))

        for var in KEY_VARS:
            row = f"{var:<12}"
            for method in methods:
                val = summary["methods"].get(method, {}).get(var, {}).get("mean_wrmse")
                row += f"{val:>14.3f}" if val else f"{'N/A':>14}"
            print(row)

        skill = summary.get("agent_skill_vs_equal_weight", {})
        if skill:
            print("\n  Agent skill score (relative to equal-weight baseline):")
            for var, s in skill.items():
                marker = "★" if s > 0.05 else ("△" if s > 0 else "▼")
                print(f"    {var:<12}: {s:+.3%} {marker}")

        print("=" * 70)
