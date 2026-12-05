#!/usr/bin/env python3
"""Evaluate oracle-weight persistence baselines for rebuttal analyses.

The main diagnostic baseline directly tests the reviewer concern: for a 00Z
test forecast, use same-day 06Z oracle weights; for a 12Z test forecast, use
same-day 18Z oracle weights.  This is not an operational baseline because it
uses a later initialization, but it is the strongest way to test whether
adjacent-cycle oracle-weight coupling alone explains the reported gains.
"""

from __future__ import annotations

import argparse
import builtins
import csv
import importlib.util
import json
import logging
import math
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

# Several project files use ``no`` as a None sentinel.  Define it before import.


_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from configs.path_config import FC_INDEX_CACHE, FORECAST_ROOT  # noqa: E402
from env.config import ALL_MODELS  # noqa: E402
from env.forecast_cache import ForecastCache  # noqa: E402
_BENCHMARK_PATH = _REPO_ROOT / "eval" / "benchmark.py"
_BENCHMARK_SPEC = importlib.util.spec_from_file_location("agentcast_benchmark", _BENCHMARK_PATH)
if _BENCHMARK_SPEC is None or _BENCHMARK_SPEC.loader is None:
    raise RuntimeError(f"Cannot load benchmark module from {_BENCHMARK_PATH}")
_benchmark = importlib.util.module_from_spec(_BENCHMARK_SPEC)
_BENCHMARK_SPEC.loader.exec_module(_benchmark)

_W1D_EVAL = _benchmark._W1D_EVAL
_apply_weights = _benchmark._apply_weights
_build_model_grids = _benchmark._build_model_grids
_load_era5_native = _benchmark._load_era5_native


TABLE_VARS = ["z500", "q850", "u850", "t850", "t2m", "msl"]
TABLE_LEADS = [48, 96, 144, 192, 240]
MODEL_ORDER = ["aifs", "aurora", "fengwu", "fuxi", "graphcast", "pangu", "stormer"]


def _mean(xs: Iterable[float]) -> float:
    vals = list(xs)
    return float(sum(vals) / len(vals)) if vals else float("nan")


def _source_init(init_time: datetime, mode: str) -> Optional[datetime]:
    """Map a 00Z/12Z test init to the oracle-weight source init."""
    if mode == "same_day_future":
        if init_time.hour == 0:
            return init_time.replace(hour=6)
        if init_time.hour == 12:
            return init_time.replace(hour=18)
    elif mode == "causal_previous":
        if init_time.hour == 0:
            return (init_time - timedelta(days=1)).replace(hour=18)
        if init_time.hour == 12:
            return init_time.replace(hour=6)
    return None


def _load_oracle_weights(jsonl_path: Path) -> Dict[Tuple[str, int], Dict[str, Dict[str, float]]]:
    """Load and average duplicate oracle weight vectors from SFT JSONL metadata."""
    buckets: Dict[Tuple[str, int, str], List[List[float]]] = defaultdict(list)
    with jsonl_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            meta = rec.get("meta", {})
            init = str(meta.get("init_time", ""))
            lead = meta.get("lead_h")
            if not init or lead is None:
                continue
            lead_h = int(lead)
            per_var = meta.get("per_var_weights", {}) or {}
            for var, weights in per_var.items():
                if not isinstance(weights, dict):
                    continue
                vec = []
                ok = True
                for model in MODEL_ORDER:
                    if model not in weights:
                        ok = False
                        break
                    vec.append(float(weights[model]))
                if not ok:
                    continue
                total = sum(vec)
                if total <= 0 or not math.isfinite(total):
                    continue
                buckets[(init, lead_h, var)].append([x / total for x in vec])

    result: Dict[Tuple[str, int], Dict[str, Dict[str, float]]] = defaultdict(dict)
    for (init, lead_h, var), vecs in buckets.items():
        avg = [sum(v[i] for v in vecs) / len(vecs) for i in range(len(MODEL_ORDER))]
        total = sum(avg)
        if total <= 0:
            continue
        result[(init, lead_h)][var] = {
            model: avg[i] / total for i, model in enumerate(MODEL_ORDER)
        }
    return dict(result)


def _wrmse(pred: np.ndarray, gt: np.ndarray) -> float:
    diff = pred.astype(np.float64) - gt.astype(np.float64)
    return float(np.sqrt((_W1D_EVAL[:, None] * diff**2).mean()))


def _discover_eval_inits(cache: ForecastCache, start: datetime, end: datetime, hours: List[int]) -> List[datetime]:
    all_its = set()
    active_models = [m for m in ALL_MODELS if m in cache.models]
    for model in active_models:
        for init_time in cache.get_available_init_times(model):
            if start <= init_time <= end and init_time.hour in hours:
                all_its.add(init_time)
    return sorted(all_its)


def evaluate(
    init_start: datetime,
    init_end: datetime,
    eval_hours: List[int],
    lead_times: List[int],
    variables: List[str],
    oracle_jsonl: Path,
    output_csv: Path,
    summary_csv: Path,
    modes: List[str],
    workers: int,
    max_inits: Optional[int],
) -> None:
    t0 = time.time()
    logging.info("Loading oracle weights from %s", oracle_jsonl)
    oracle_weights = _load_oracle_weights(oracle_jsonl)
    logging.info("Loaded oracle weights for %d init/lead pairs", len(oracle_weights))

    cache = ForecastCache(
        outputs_root=FORECAST_ROOT,
        index_cache_path=FC_INDEX_CACHE,
    )
    active_models = [m for m in ALL_MODELS if m in cache.models]
    eval_inits = _discover_eval_inits(cache, init_start, init_end, eval_hours)
    if max_inits:
        eval_inits = eval_inits[:max_inits]

    logging.info("Active models: %s", active_models)
    logging.info("Eval inits: %d, leads: %s, variables: %s", len(eval_inits), lead_times, variables)
    logging.info("Persistence modes: %s", modes)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = ["mode", "init_time", "source_init_time", "lead_h", "method", "variable", "wrmse"]
    rows_written = 0
    missing_weights = 0
    missing_cases = 0

    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        with tqdm(eval_inits, desc="OraclePersist", unit="init", dynamic_ncols=True) as pbar:
            for init_time in pbar:
                pbar.set_postfix(init=init_time.strftime("%Y%m%d%H"), rows=rows_written)
                bulk = cache.load_forecast_bulk(
                    init_time,
                    lead_times,
                    vars=variables,
                    n_workers=workers * 2,
                )
                valid_times = [init_time + timedelta(hours=h) for h in lead_times]
                with ThreadPoolExecutor(max_workers=min(len(lead_times), workers)) as pool:
                    era5_bulk = dict(zip(lead_times, pool.map(_load_era5_native, valid_times)))

                for lead_h in lead_times:
                    forecasts = bulk.get(lead_h) or {}
                    era5 = era5_bulk.get(lead_h) or {}
                    if len(forecasts) < 2 or not era5:
                        missing_cases += 1
                        continue

                    model_grids_all = _build_model_grids(
                        {m: fc for m, fc in forecasts.items() if m in active_models},
                        variables,
                    )
                    if not model_grids_all:
                        missing_cases += 1
                        continue

                    for var in variables:
                        gt = era5.get(var)
                        if gt is None:
                            continue
                        model_var_grids = {
                            m: model_grids_all[m][var]
                            for m in model_grids_all
                            if var in model_grids_all[m] and model_grids_all[m][var] is not None
                        }
                        if not model_var_grids:
                            continue

                        eq_pred = np.mean(
                            [arr.astype(np.float64) for arr in model_var_grids.values()],
                            axis=0,
                        ).astype(np.float32)
                        writer.writerow({
                            "mode": "equal_weight",
                            "init_time": init_time.strftime("%Y%m%d%H"),
                            "source_init_time": "",
                            "lead_h": lead_h,
                            "method": "equal_weight",
                            "variable": var,
                            "wrmse": f"{_wrmse(eq_pred, gt):.5f}",
                        })
                        rows_written += 1

                        for mode in modes:
                            src_init = _source_init(init_time, mode)
                            if src_init is None:
                                continue
                            src_key = (src_init.strftime("%Y%m%d%H"), lead_h)
                            var_weights = oracle_weights.get(src_key, {}).get(var)
                            if not var_weights:
                                missing_weights += 1
                                continue
                            pred = _apply_weights(model_var_grids, var_weights)
                            if pred is None:
                                missing_cases += 1
                                continue
                            writer.writerow({
                                "mode": mode,
                                "init_time": init_time.strftime("%Y%m%d%H"),
                                "source_init_time": src_init.strftime("%Y%m%d%H"),
                                "lead_h": lead_h,
                                "method": f"oracle_persistence_{mode}",
                                "variable": var,
                                "wrmse": f"{_wrmse(pred, gt):.5f}",
                            })
                            rows_written += 1
                f.flush()

    logging.info("Rows written: %d", rows_written)
    logging.info("Missing weight entries: %d, missing cases: %d", missing_weights, missing_cases)

    _write_summary(output_csv, summary_csv, variables, lead_times)
    logging.info("Summary written to %s", summary_csv)
    logging.info("Done in %.1fs", time.time() - t0)


def _write_summary(raw_csv: Path, summary_csv: Path, variables: List[str], lead_times: List[int]) -> None:
    groups: Dict[Tuple[str, str, int], List[float]] = defaultdict(list)
    with raw_csv.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            var = row["variable"]
            lead = int(row["lead_h"])
            if var not in variables or lead not in lead_times:
                continue
            groups[(row["method"], var, lead)].append(float(row["wrmse"]))

    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "variable", "lead_h", "wrmse", "n"])
        writer.writeheader()
        for method, var, lead in sorted(groups):
            vals = groups[(method, var, lead)]
            writer.writerow({
                "method": method,
                "variable": var,
                "lead_h": lead,
                "wrmse": f"{_mean(vals):.8f}",
                "n": len(vals),
            })

    _print_table(summary_csv, variables, lead_times)


def _print_table(summary_csv: Path, variables: List[str], lead_times: List[int]) -> None:
    data: Dict[Tuple[str, str, int], float] = {}
    with summary_csv.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            value = float(row["wrmse"])
            if row["variable"] == "q850":
                value *= 1000.0
            data[(row["method"], row["variable"], int(row["lead_h"]))] = value

    methods = sorted({m for m, _, _ in data})
    for block_name, block_vars in [
        ("Table 1 variables", ["z500", "q850", "u850"]),
        ("Table 2 variables", ["t850", "t2m", "msl"]),
    ]:
        print("\n" + block_name)
        for method in methods:
            print(method)
            for var in block_vars:
                vals = [data.get((method, var, lead), float("nan")) for lead in lead_times]
                print(f"  {var:>4}: " + " ".join(f"{v:.2f}" for v in vals))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate oracle-persistence baseline.")
    parser.add_argument("--init-start", default="2025010100")
    parser.add_argument("--init-end", default="2025123112")
    parser.add_argument("--eval-hours", nargs="+", type=int, default=[0, 12])
    parser.add_argument("--lead-times", nargs="+", type=int, default=TABLE_LEADS)
    parser.add_argument("--variables", nargs="+", default=TABLE_VARS)
    parser.add_argument(
        "--oracle-jsonl",
        default=str(_REPO_ROOT / "data" / "sft_real_forecasts_vl_qwen3.5-397b-jan.jsonl"),
    )
    parser.add_argument(
        "--output-csv",
        default=str(_REPO_ROOT / "results" / "oracle_persistence_baseline_2025.csv"),
    )
    parser.add_argument(
        "--summary-csv",
        default=str(_REPO_ROOT / "results" / "oracle_persistence_baseline_summary_2025.csv"),
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["same_day_future", "causal_previous"],
        default=["same_day_future", "causal_previous"],
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-inits", type=int, default=None)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )

    evaluate(
        init_start=datetime.strptime(args.init_start, "%Y%m%d%H"),
        init_end=datetime.strptime(args.init_end, "%Y%m%d%H"),
        eval_hours=args.eval_hours,
        lead_times=args.lead_times,
        variables=args.variables,
        oracle_jsonl=Path(args.oracle_jsonl),
        output_csv=Path(args.output_csv),
        summary_csv=Path(args.summary_csv),
        modes=args.modes,
        workers=args.workers,
        max_inits=args.max_inits,
    )


if __name__ == "__main__":
    main()
