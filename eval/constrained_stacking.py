#!/usr/bin/env python3
"""Causal non-negative constrained stacking baseline.

Fit one global simplex weight vector per (variable, lead) on 06Z/18Z cases,
then apply the fixed weights to held-out 00Z/12Z cases.  The training objective
is aggregate latitude-weighted MSE:

    min_w  w^T G w,  subject to w >= 0 and sum(w) = 1,

where G is the mean cross-product matrix of member errors relative to ERA5.
"""

from __future__ import annotations

import argparse
import builtins
import csv
import json
import importlib.util
import logging
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from tqdm import tqdm

# The repository currently uses ``no`` as a source-level alias for ``None`` in
# several imported modules. Install the compatibility alias before imports.


_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from configs.path_config import FORECAST_ROOT
from env.config import ALL_MODELS
from env.forecast_cache import ForecastCache
# Load benchmark.py directly because eval/__init__.py imports a legacy evaluator
# whose stale symbols prevent normal package import in this repository snapshot.
_benchmark_spec = importlib.util.spec_from_file_location(
    "agentcast_benchmark", _ROOT / "eval" / "benchmark.py"
)
if _benchmark_spec is None or _benchmark_spec.loader is None:
    raise ImportError("Could not load eval/benchmark.py")
_benchmark = importlib.util.module_from_spec(_benchmark_spec)
_benchmark_spec.loader.exec_module(_benchmark)
_W1D_EVAL = _benchmark._W1D_EVAL
_apply_weights = _benchmark._apply_weights
_build_model_grids = _benchmark._build_model_grids
_load_era5_native = _benchmark._load_era5_native
_build_forecast_stat_grids = _benchmark.build_sft_forecast_stat_grids
_load_era5_stat = _benchmark.load_sft_era5_stat_grids_cached

LOGGER = logging.getLogger(__name__)
Key = Tuple[str, int]


class GramAccumulator:
    """Accumulate error cross-products without retaining forecast fields."""

    def __init__(self) -> None:
        self.pair_sum: Dict[Tuple[str, int, str, str], float] = defaultdict(float)
        self.pair_count: Dict[Tuple[str, int, str, str], int] = defaultdict(int)
        self.case_count: Dict[Key, int] = defaultdict(int)

    def update(
        self,
        variable: str,
        lead_h: int,
        member_fields: Mapping[str, np.ndarray],
        truth: np.ndarray,
    ) -> None:
        models = sorted(member_fields)
        if len(models) < 2:
            return
        truth64 = truth.astype(np.float64)
        errors = {
            model: field.astype(np.float64) - truth64
            for model, field in member_fields.items()
        }
        height = truth.shape[0]
        if height == len(_W1D_EVAL):
            latitude_weights = _W1D_EVAL
        else:
            latitude = np.linspace(90.0, -90.0, height, dtype=np.float64)
            latitude_weights = np.cos(np.deg2rad(latitude)).clip(0.0)
            latitude_weights /= latitude_weights.mean() + 1e-12
        for i, left in enumerate(models):
            for right in models[i:]:
                value = float(
                    (latitude_weights[:, None] * errors[left] * errors[right]).mean()
                )
                pair = (variable, lead_h, left, right)
                self.pair_sum[pair] += value
                self.pair_count[pair] += 1
        self.case_count[(variable, lead_h)] += 1

    def fit(
        self, variable: str, lead_h: int, ridge_fraction: float, min_weight: float
    ) -> Tuple[Dict[str, float], dict]:
        prefix = (variable, lead_h)
        models = sorted(
            {
                model
                for var, lead, left, right in self.pair_count
                if (var, lead) == prefix
                for model in (left, right)
            }
        )
        if len(models) < 2:
            return {}, {"success": False, "message": "fewer than two members"}

        matrix = np.empty((len(models), len(models)), dtype=np.float64)
        counts = np.empty_like(matrix, dtype=np.int64)
        for i, left in enumerate(models):
            for j, right in enumerate(models):
                a, b = sorted((left, right))
                pair = (variable, lead_h, a, b)
                count = self.pair_count.get(pair, 0)
                if count == 0:
                    return {}, {
                        "success": False,
                        "message": f"missing covariance for {left}/{right}",
                    }
                matrix[i, j] = self.pair_sum[pair] / count
                counts[i, j] = count

        # Symmetrize numerical noise and add a scale-aware, very small ridge.
        matrix = 0.5 * (matrix + matrix.T)
        scale = max(float(np.trace(matrix) / len(models)), 1e-12)
        ridge = ridge_fraction * scale
        # Normalize the quadratic so SLSQP tolerances behave identically for
        # Q850 (~1e-6) and geopotential/MSL (~1e5).
        regularized = matrix / scale + ridge_fraction * np.eye(len(models))

        def objective(weights: np.ndarray) -> float:
            return float(weights @ regularized @ weights)

        def gradient(weights: np.ndarray) -> np.ndarray:
            return 2.0 * regularized @ weights

        x0 = np.full(len(models), 1.0 / len(models))
        result = minimize(
            objective,
            x0,
            jac=gradient,
            method="SLSQP",
            bounds=[(min_weight, 1.0)] * len(models),
            constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0,
                         "jac": lambda w: np.ones_like(w)},
            options={"ftol": 1e-12, "maxiter": 2000},
        )
        weights = np.clip(result.x if result.success else x0, 0.0, None)
        weights /= weights.sum()
        metadata = {
            "success": bool(result.success),
            "message": str(result.message),
            "objective": float(weights @ matrix @ weights),
            "normalized_regularized_objective": objective(weights),
            "ridge": ridge,
            "models": models,
            "min_pair_count": int(counts.min()),
            "max_pair_count": int(counts.max()),
            "case_count": int(self.case_count[prefix]),
        }
        return dict(zip(models, weights.tolist())), metadata


def discover_initializations(
    cache: ForecastCache, models: List[str], start: datetime, end: datetime
) -> List[datetime]:
    result = set()
    for model in models:
        result.update(
            init
            for init in cache.get_available_init_times(model)
            if start <= init <= end
        )
    return sorted(result)


def train(
    cache: ForecastCache,
    active_models: List[str],
    initializations: List[datetime],
    leads: List[int],
    variables: List[str],
    workers: int,
) -> GramAccumulator:
    accumulator = GramAccumulator()
    with tqdm(initializations, desc="STACK-TRAIN", unit="init") as progress:
        for init in progress:
            progress.set_postfix(init=init.strftime("%Y%m%d%H"))
            forecasts_by_lead = cache.load_forecast_bulk(
                init, leads, n_workers=workers * 2
            )
            valid_times = [init + timedelta(hours=lead) for lead in leads]
            with ThreadPoolExecutor(max_workers=len(leads)) as pool:
                era5_by_lead = dict(
                    zip(leads, pool.map(_load_era5_stat, valid_times))
                )
            for lead_h in leads:
                forecasts = forecasts_by_lead.get(lead_h)
                truth = era5_by_lead.get(lead_h)
                if not forecasts or not truth:
                    continue
                forecasts = {
                    model: value
                    for model, value in forecasts.items()
                    if model in active_models
                }
                grids = _build_forecast_stat_grids(forecasts)
                for variable in variables:
                    target = truth.get(variable)
                    if target is None:
                        continue
                    members = {
                        model: grids[model][variable]
                        for model in grids
                        if variable in grids[model]
                    }
                    accumulator.update(variable, lead_h, members, target)
    return accumulator


def save_checkpoint(
    path: Path,
    weights: Mapping[Key, Mapping[str, float]],
    metadata: Mapping[Key, Mapping[str, object]],
    config: Mapping[str, object],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": config,
        "weights": {
            f"{variable}::{lead}": member_weights
            for (variable, lead), member_weights in weights.items()
        },
        "fit_metadata": {
            f"{variable}::{lead}": values
            for (variable, lead), values in metadata.items()
        },
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_checkpoint(path: Path) -> Tuple[Dict[Key, Dict[str, float]], dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    weights = {}
    for key, value in payload["weights"].items():
        variable, lead = key.split("::")
        weights[(variable, int(lead))] = {
            model: float(weight) for model, weight in value.items()
        }
    return weights, payload


def evaluate(
    cache: ForecastCache,
    active_models: List[str],
    initializations: List[datetime],
    leads: List[int],
    variables: List[str],
    stacking_weights: Mapping[Key, Mapping[str, float]],
    output: Path,
    weights_output: Path,
    workers: int,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    weights_output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["init_time", "lead_h", "method", "variable", "wrmse"]
    weight_fields = [
        "init_time", "lead_h", "method", "variable", "model", "weight"
    ]
    with output.open("w", newline="", encoding="utf-8") as metric_handle, \
         weights_output.open("w", newline="", encoding="utf-8") as weight_handle:
        writer = csv.DictWriter(metric_handle, fieldnames=fields)
        weight_writer = csv.DictWriter(weight_handle, fieldnames=weight_fields)
        writer.writeheader()
        weight_writer.writeheader()
        with tqdm(initializations, desc="STACK-EVAL", unit="init") as progress:
            for init in progress:
                progress.set_postfix(init=init.strftime("%Y%m%d%H"))
                forecasts_by_lead = cache.load_forecast_bulk(
                    init, leads, n_workers=workers * 2
                )
                valid_times = [init + timedelta(hours=lead) for lead in leads]
                with ThreadPoolExecutor(max_workers=len(leads)) as pool:
                    era5_by_lead = dict(
                        zip(leads, pool.map(_load_era5_native, valid_times))
                    )
                for lead_h in leads:
                    forecasts = forecasts_by_lead.get(lead_h)
                    truth = era5_by_lead.get(lead_h)
                    if not forecasts or not truth:
                        continue
                    forecasts = {
                        model: value
                        for model, value in forecasts.items()
                        if model in active_models
                    }
                    grids = _build_model_grids(forecasts, variables)
                    init_text = init.strftime("%Y%m%d%H")
                    for variable in variables:
                        target = truth.get(variable)
                        weights = stacking_weights.get((variable, lead_h), {})
                        if target is None or not weights:
                            continue
                        members = {
                            model: grids[model][variable]
                            for model in grids
                            if variable in grids[model]
                        }
                        blend = _apply_weights(members, dict(weights))
                        if blend is None:
                            continue
                        error = blend.astype(np.float64) - target.astype(np.float64)
                        score = float(
                            np.sqrt((_W1D_EVAL[:, None] * error ** 2).mean())
                        )
                        if not np.isfinite(score):
                            LOGGER.warning(
                                "Skipping non-finite WRMSE: %s +%dh %s",
                                init_text, lead_h, variable,
                            )
                            continue
                        writer.writerow({
                            "init_time": init_text,
                            "lead_h": lead_h,
                            "method": "constrained_stacking",
                            "variable": variable,
                            "wrmse": round(score, 5),
                        })
                        available = {
                            model: weight
                            for model, weight in weights.items()
                            if model in members
                        }
                        total = sum(available.values())
                        for model, weight in available.items():
                            weight_writer.writerow({
                                "init_time": init_text,
                                "lead_h": lead_h,
                                "method": "constrained_stacking",
                                "variable": variable,
                                "model": model,
                                "weight": round(weight / total, 8),
                            })
                metric_handle.flush()
                weight_handle.flush()


def parse_datetime(text: str) -> datetime:
    return datetime.strptime(text.ljust(10, "0"), "%Y%m%d%H")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-start", default="20250101")
    parser.add_argument("--init-end", default="20251231")
    parser.add_argument("--train-hours", nargs="+", type=int, default=[6, 18])
    parser.add_argument("--eval-hours", nargs="+", type=int, default=[0, 12])
    parser.add_argument(
        "--leads", nargs="+", type=int, default=[48, 96, 144, 192, 240]
    )
    parser.add_argument(
        "--variables",
        nargs="+",
        default=["z500", "q850", "u850", "t850", "t2m", "msl"],
    )
    parser.add_argument("--forecast-root", type=Path, default=Path(FORECAST_ROOT))
    parser.add_argument(
        "--checkpoint", type=Path,
        default=_ROOT / "results/constrained_stacking_2025.json",
    )
    parser.add_argument(
        "--output", type=Path,
        default=_ROOT / "results/constrained_stacking_2025.csv",
    )
    parser.add_argument(
        "--weights-output", type=Path,
        default=_ROOT / "results/constrained_stacking_weights_2025.csv",
    )
    parser.add_argument("--ridge-fraction", type=float, default=1e-6)
    parser.add_argument("--min-weight", type=float, default=0.03)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-train-inits", type=int)
    parser.add_argument("--max-eval-inits", type=int)
    parser.add_argument("--force-train", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    started = time.time()
    cache = ForecastCache(outputs_root=args.forecast_root)
    active_models = [model for model in ALL_MODELS if model in cache.models]
    all_initializations = discover_initializations(
        cache, active_models, parse_datetime(args.init_start),
        parse_datetime(args.init_end),
    )
    train_initializations = [
        init for init in all_initializations if init.hour in args.train_hours
    ]
    eval_initializations = [
        init for init in all_initializations if init.hour in args.eval_hours
    ]
    if args.max_train_inits:
        train_initializations = train_initializations[:args.max_train_inits]
    if args.max_eval_inits:
        eval_initializations = eval_initializations[:args.max_eval_inits]

    if args.checkpoint.exists() and not args.force_train:
        stacking_weights, payload = load_checkpoint(args.checkpoint)
        LOGGER.info("Loaded stacking checkpoint %s", args.checkpoint)
        LOGGER.info("Checkpoint config: %s", payload.get("config", {}))
    else:
        accumulator = train(
            cache, active_models, train_initializations, args.leads,
            args.variables, args.workers,
        )
        stacking_weights: Dict[Key, Dict[str, float]] = {}
        fit_metadata = {}
        for variable in args.variables:
            for lead_h in args.leads:
                weights, metadata = accumulator.fit(
                    variable, lead_h, args.ridge_fraction, args.min_weight
                )
                if not weights:
                    raise RuntimeError(
                        f"Could not fit stacking weights for {variable} +{lead_h}h: "
                        f"{metadata}"
                    )
                stacking_weights[(variable, lead_h)] = weights
                fit_metadata[(variable, lead_h)] = metadata
                LOGGER.info(
                    "%s +%dh objective=%.6g cases=%d weights=%s",
                    variable, lead_h, metadata["objective"],
                    metadata["case_count"],
                    {k: round(v, 4) for k, v in weights.items()},
                )
        save_checkpoint(
            args.checkpoint, stacking_weights, fit_metadata,
            {
                "init_start": args.init_start,
                "init_end": args.init_end,
                "train_hours": args.train_hours,
                "leads": args.leads,
                "variables": args.variables,
                "ridge_fraction": args.ridge_fraction,
                "min_weight": args.min_weight,
                "training_grid": "oracle_statistics_0.5deg",
                "n_train_initializations": len(train_initializations),
                "active_models": active_models,
            },
        )

    evaluate(
        cache, active_models, eval_initializations, args.leads, args.variables,
        stacking_weights, args.output, args.weights_output, args.workers,
    )
    LOGGER.info("Finished in %.1f minutes", (time.time() - started) / 60.0)


if __name__ == "__main__":
    main()
