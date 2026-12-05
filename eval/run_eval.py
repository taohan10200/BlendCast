#!/usr/bin/env python3
"""
eval/run_eval.py
================
evaluationcommand-line entry point.

Usage::

    python eval/run_eval.py \\
        --checkpoint checkpoints/phase2_final \\
        --split data/splits/test_cases.json \\
        --lead_times 24 72 120 168 240 \\
        --variables z_500 t_850 t2m msl \\
        --output_csv results/test_eval.csv \\
        --output_json results/test_summary.json

    # run baselines only (do not load agent)
    python eval/run_eval.py --baselines_only --split data/splits/test_cases.json
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s: %(message)s",
    )

    parser = argparse.ArgumentParser(description="AgentCast evaluation")
    parser.add_argument("--checkpoint", default=None, help="Agent checkpoint path")
    parser.add_argument(
        "--split", default="data/splits/test_cases.json",
        help="test-case directory JSON file"
    )
    parser.add_argument(
        "--lead_times", nargs="+", type=int,
        default=[24, 72, 120, 168, 240],
        help="lead times to evaluate (hours)"
    )
    parser.add_argument(
        "--variables", nargs="+",
        default=["z_500", "t_850", "t2m", "msl"],
        help="meteorological variables to evaluate"
    )
    parser.add_argument("--output_csv",  default="results/test_eval.csv")
    parser.add_argument("--output_json", default="results/test_summary.json")
    parser.add_argument(
        "--max_cases", type=int, default=None,
        help="limit number of evaluation cases (for debugging)"
    )
    parser.add_argument(
        "--cache_root", default=str(_REPO_ROOT / "precomputed"),
        help="precomputed cache directory"
    )
    parser.add_argument(
        "--era5_root", default="data/era5",
        help="ERA5 data root directory"
    )
    parser.add_argument(
        "--vllm_url", default="http://localhost:8000/v1",
        help="vLLM service URL"
    )
    parser.add_argument(
        "--baselines_only", action="store_true",
        help="run baselines onlyevaluation , do not load agent"
    )

    args = parser.parse_args()

    from eval.evaluator import AgentCastEvaluator

    evaluator = AgentCastEvaluator(
        cfg_root=_REPO_ROOT,
        checkpoint_path=Path(args.checkpoint) if args.checkpoint else None,
        cache_root=Path(args.cache_root),
        era5_root=Path(args.era5_root),
        vllm_base_url=args.vllm_url,
        temperature=0.0,  # greedy decoding during evaluation
    )

    results = evaluator.evaluate(
        split_path=args.split,
        output_csv=args.output_csv,
        output_json=args.output_json,
        max_cases=args.max_cases,
        lead_times=args.lead_times,
        variables=args.variables,
    )

    # print key metrics
    skill = results.get("agent_skill_vs_equal_weight", {})
    mean_skill = skill.get("mean", float("nan"))
    if not args.baselines_only:
        print(f"\nfinal skill score (relative to equal-weight baseline): {mean_skill:+.3%}")
        target = 0.05
        if mean_skill >= target:
            print(f"✓ target skill score reached ≥ {target:.0%}")
        else:
            print(f"✗ target skill score not reached ≥ {target:.0%} (gap: {target - mean_skill:.3%})")


if __name__ == "__main__":
    main()
