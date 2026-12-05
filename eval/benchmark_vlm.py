"""
eval/eval_vlm.py
================
VLM ensemble-forecast ablation evaluation: inference-count × Temperaturecomparison.

Core concept
--------
In each JSONL file , the same (init_time, lead_h) may have multiple records (multiple inference runs).
The script supports: 
  - n_samples=1 : use only the first inference weights
  - n_samples=K : use the first K inference weights , average weights before blending forecasts

via --configs specify a set of experiment configs , each item has format: 

    name:path[:n_samples]

    name        — experiment name , shown in the result table
    path        — JSONL filePaths
    n_samples   — optional , default 1

the same JSONL path is loaded only once , different n_samples share the same in-memory data.

Typical usage
--------
# inference-countablation (same JSONL , different n_samples)
python eval/benchmark_vlm.py \\
    --configs \\
        "qwen3.5-n1:data/sft_qwen3.5-jan.jsonl:1" \\
        "qwen3.5-n3:data/sft_qwen3.5-jan.jsonl:3" \\
        "qwen3.5-n5:data/sft_qwen3.5-jan.jsonl:5" \\
    --output results/nsample_ablation.csv

# Temperatureablation (different JSONL , each n_samples=1)
python eval/benchmark_vlm.py \\
    --configs \\
        "t0.3:data/sft_qwen3.5-t0.3.jsonl" \\
        "t0.7:data/sft_qwen3.5-t0.7.jsonl" \\
        "t1.0:data/sft_qwen3.5-t1.0.jsonl" \\
    --output results/temperature_ablation.csv

# combinedablation
python eval/benchmark_vlm.py \\
    --configs \\
        "t0.7-n1:data/sft_t0.7.jsonl:1" \\
        "t0.7-n5:data/sft_t0.7.jsonl:5" \\
        "t1.0-n1:data/sft_t1.0.jsonl:1" \\
        "t1.0-n5:data/sft_t1.0.jsonl:5" \\
    --output results/combined_ablation.csv

output CSV columns: run_name, init_time, lead_h, variable, wrmse
optional     columns: run_name, init_time, lead_h, variable, model, weight  (--weights-output)

Quick start
--------
# BlendCast-SFT (ckpt-3400, t=0.7, n=1, without running baselines):
python ./eval/benchmark_vlm.py \\
    --configs "BlendCast-SFT:./results/agentcast_ckpt3400_t0.7_n1.jsonl:1" \\
    --baselines \\
    --output ./results/blendcast_sft_eval.csv \\
    --lead-times 24 48 72 96 120 144 168 192 216 240 \\
    --eval-hours 0 12
"""

from __future__ import annotations

import os
import argparse
import csv
import logging
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from configs.path_config import FORECAST_ROOT
from env.config import ALL_MODELS, KEY_VARS
from env.forecast_cache import ForecastCache
from eval.benchmark import (
    _load_era5_native,
    _build_model_grids,
    _W1D_EVAL,
    _apply_weights,
    _MODEL_ALIAS,
)

logger = logging.getLogger(__name__)

DEFAULT_WORKERS = 4


# ── VLM multi-sample weight loading ────────────────────────────────────────────────────────

# {(init_time_str, lead_h) → [{var → {model → weight}}, ...]}
Multiweights = Dict[Tuple[str, int], List[Dict[str, Dict[str, float]]]]


def load_vlm_weights_multi(jsonl_path: Path) -> Multiweights:
    """Load VLM weights preserving multiple inference samples per (init_time, lead_h).

    Returns {(init_time_str, lead_h) → [sample_0, sample_1, ...]}
    where each sample is {var → {model → weight}}.

    If the JSONL has only one record per case (n_samples=1), each list has length 1.
    Alias resolution and normalization happen in _apply_weights (imported from benchmark).
    """
    result: Multiweights = defaultdict(list)
    if not jsonl_path.exists():
        logger.warning("VLM JSONL not found: %s", jsonl_path)
        return dict(result)

    import json
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec  = json.loads(line)
                meta = rec.get("meta", {})
                it   = meta.get("init_time", "")
                lh   = int(meta.get("lead_h", 0))
                pw   = meta.get("per_var_weights", {})
                if it and lh and pw:
                    result[(it, lh)].append(pw)
            except Exception:
                pass

    n_cases   = len(result)
    max_samps = max((len(v) for v in result.values()), default=0)
    logger.info("  Loaded: %d (init, lead) pairs, max %d samples/case  ← %s",
                n_cases, max_samps, jsonl_path)
    return dict(result)


def _average_var_weights(
    samples: List[Dict[str, Dict[str, float]]],
    n: int,
    var: str,
) -> Dict[str, float]:
    """Average per-model weights across up to n samples for one variable.

    Returns {} if no sample has weights for this variable.
    """
    chosen = [s[var] for s in samples[:n] if var in s]
    if not chosen:
        return {}

    all_models = set()
    for d in chosen:
        all_models.update(d.keys())

    avg: Dict[str, float] = {}
    for m in all_models:
        vals = [d[m] for d in chosen if m in d]
        avg[m] = float(np.mean(vals))

    total = sum(avg.values()) + 1e-12
    return {m: w / total for m, w in avg.items()}


# ── Experiment config ─────────────────────────────────────────────────────────

@dataclass
class VLMConfig:
    name: str
    jsonl_path: Path
    n_samples: int = 1          # how many inference passes to average


def _parse_config(s: str) -> VLMConfig:
    """Parse 'name:path[:n_samples]' into a VLMConfig."""
    parts = s.split(":")
    if len(parts) == 1:
        # bare path
        p = Path(parts[0])
        return VLMConfig(name=p.stem, jsonl_path=p, n_samples=1)
    if len(parts) == 2:
        # name:path
        try:
            # could be path:n if name looks like a number?  No — always name:path
            name, path_str = parts
            return VLMConfig(name=name, jsonl_path=Path(path_str), n_samples=1)
        except Exception:
            pass
    # name:path:n
    name      = parts[0]
    n_samples = int(parts[-1])
    path_str  = ":".join(parts[1:-1])   # handles Windows absolute paths (C:\...)
    return VLMConfig(name=name, jsonl_path=Path(path_str), n_samples=n_samples)


# ── Metric ────────────────────────────────────────────────────────────────────

def _wrmse(arr: np.ndarray, gt64: np.ndarray) -> float:
    d = arr.astype(np.float64) - gt64
    return float(np.sqrt((_W1D_EVAL[:, None] * d ** 2).mean()))


# ── Main evaluation loop ──────────────────────────────────────────────────────

def run_vlm_eval(
    configs: List[VLMConfig],
    init_start: datetime,
    init_end: datetime,
    lead_times: List[int],
    eval_hours: List[int],
    output_csv: Path,
    baselines: List[str],
    forecast_root: Path,
    weights_csv: Optional[Path] = None,
    vars: Optional[List[str]] = None,
    n_workers: int = DEFAULT_WORKERS,
) -> None:
    """evaluation multiple VLM inference configurations.

    All configs sharing the same JSONL path load it once.
    All configs share a single model-forecast + ERA5 load per init_time.
    """
    eval_vars = vars or KEY_VARS

    logger.info("Configs      : %s",
                [(c.name, c.n_samples) for c in configs])
    logger.info("Baselines    : %s", baselines)
    logger.info("Init range   : %s – %s",
                init_start.strftime("%Y%m%d"), init_end.strftime("%Y%m%d"))
    logger.info("Eval  hours  : %s", eval_hours)
    logger.info("Lead times   : %s", lead_times)
    logger.info("variables    : %s", eval_vars)
    logger.info("Forecast root: %s", forecast_root)
    logger.info("Workers      : %d (forecast load threads: %d)",
                n_workers, n_workers * 2)

    # ── Forecast cache ────────────────────────────────────────────────────────
    cache = ForecastCache(outputs_root=forecast_root, index_cache_path=os.environ.get("AGENTCAST_FC_INDEX_CACHE"))
    active_models = [m for m in ALL_MODELS if m in cache.models]
    logger.info("Active models (%d): %s", len(active_models), active_models)

    # ── Load VLM weights — deduplicated by path ───────────────────────────────
    path_cache: Dict[Path, Multiweights] = {}
    for cfg in configs:
        if cfg.jsonl_path not in path_cache:
            path_cache[cfg.jsonl_path] = load_vlm_weights_multi(cfg.jsonl_path)

    # Attach loaded weights to each config
    # cfg_weights[i] = Multiweights for configs[i]
    cfg_weights = [path_cache[cfg.jsonl_path] for cfg in configs]

    # ── Eval init_times ───────────────────────────────────────────────────────
    all_its: set = set()
    for m in active_models:
        for it in cache.get_available_init_times(m):
            if init_start <= it <= init_end:
                all_its.add(it)
    eval_its_all = sorted(it for it in all_its if it.hour in eval_hours)

    lead_order = {h: i for i, h in enumerate(lead_times)}
    weighted_leads_by_init = defaultdict(set)
    for cw in cfg_weights:
        for (it_str, lead_h), samples in cw.items():
            has_requested_weights = any(
                sample.get(var) for sample in samples for var in eval_vars
            )
            if has_requested_weights and lead_h in lead_order:
                weighted_leads_by_init[it_str].add(lead_h)

    eval_its = [
        it for it in eval_its_all
        if it.strftime("%Y%m%d%H") in weighted_leads_by_init
    ]
    n_weighted_pairs = sum(
        len(weighted_leads_by_init[it.strftime("%Y%m%d%H")])
        for it in eval_its
    )
    n_skipped_its = len(eval_its_all) - len(eval_its)
    logger.info("Eval init_times: %d with VLM weights (%d skipped without weights)",
                len(eval_its), n_skipped_its)
    logger.info("Eval init/lead pairs with VLM weights: %d", n_weighted_pairs)

    if not eval_its:
        logger.warning(
            "No VLM weights found in the requested init/hour/lead window; "
            "forecast and ERA5 reads will be skipped."
        )

    # ── Output files ──────────────────────────────────────────────────────────
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    metric_fields = ["run_name", "init_time", "lead_h", "variable", "wrmse"]
    weight_fields = ["run_name", "init_time", "lead_h", "variable", "model", "weight"]
    if weights_csv:
        weights_csv.parent.mkdir(parents=True, exist_ok=True)

    class _NullCtx:
        def __enter__(self): return self
        def __exit__(self, *_): pass

    t0      = time.time()
    written = w_written = 0

    with open(output_csv, "w", newline="", encoding="utf-8") as fcsv, \
         (open(weights_csv, "w", newline="", encoding="utf-8")
          if weights_csv else _NullCtx()) as fwcsv:

        writer  = csv.DictWriter(fcsv,  fieldnames=metric_fields)
        writer.writeheader()
        wwriter = csv.DictWriter(fwcsv, fieldnames=weight_fields) if weights_csv else None
        if wwriter:
            wwriter.writeheader()

        # Per-config QC counters: model-count mismatch and weight-sum ≠ 1
        _qc = {cfg.name: {"miss": 0, "woff": 0, "total": 0} for cfg in configs}

        with tqdm(eval_its, desc="EVAL ", unit="init", dynamic_ncols=True) as pbar:
            for it in pbar:
                it_str = it.strftime("%Y%m%d%H")
                active_leads = sorted(
                    weighted_leads_by_init[it_str],
                    key=lambda h: lead_order[h],
                )
                # Build compact postfix: rows + per-config miss/woff counts
                _post: dict = {"rows": written}
                for _cfg_name, _s in _qc.items():
                    _tag = _cfg_name[:8]
                    _post[f"{_tag}/miss"] = _s["miss"]
                    _post[f"{_tag}/woff"] = _s["woff"]
                pbar.set_postfix(**_post)

                # Load model forecasts once (shared by all configs)
                bulk = cache.load_forecast_bulk(it, active_leads, n_workers=n_workers * 2)

                # ERA5 parallel prefetch (all lead times at once)
                valid_times = [it + timedelta(hours=h) for h in active_leads]
                with ThreadPoolExecutor(max_workers=len(active_leads)) as _pool:
                    era5_bulk = dict(zip(
                        active_leads, _pool.map(_load_era5_native, valid_times)
                    ))

                for lead_h in active_leads:
                    forecasts = bulk.get(lead_h)
                    era5      = era5_bulk.get(lead_h)
                    if not forecasts or not era5:
                        continue

                    forecasts = {m: fc for m, fc in forecasts.items()
                                 if m in active_models}
                    if len(forecasts) < 2:
                        continue

                    # Build model grids once — reused by all configs
                    grids_all = _build_model_grids(forecasts, eval_vars)
                    if not grids_all:
                        continue

                    mrows: List[dict] = []
                    wrows: List[dict] = []

                    for var in eval_vars:
                        gt = era5.get(var)
                        if gt is None:
                            continue

                        model_var_grids = {
                            m: grids_all[m][var]
                            for m in grids_all
                            if var in grids_all[m]
                        }
                        if not model_var_grids:
                            continue

                        gt64 = gt.astype(np.float64)

                        def _mrow(name: str, score: float) -> dict:
                            return {"run_name": name, "init_time": it_str,
                                    "lead_h": lead_h, "variable": var,
                                    "wrmse": round(score, 5)}

                        def _wrow(name: str, model: str, weight: float) -> dict:
                            return {"run_name": name, "init_time": it_str,
                                    "lead_h": lead_h, "variable": var,
                                    "model": model, "weight": round(weight, 6)}

                        # ── Baselines ─────────────────────────────────────
                        if "individual" in baselines:
                            for m, arr in model_var_grids.items():
                                mrows.append(_mrow(m, _wrmse(arr, gt64)))

                        if "equal_weight" in baselines:
                            eq = np.mean(
                                [a.astype(np.float64)
                                 for a in model_var_grids.values()], axis=0
                            )
                            mrows.append(_mrow("equal_weight", _wrmse(eq, gt64)))

                        # ── VLM configs ───────────────────────────────────
                        for cfg, cw in zip(configs, cfg_weights):
                            samples = cw.get((it_str, lead_h), [])
                            if not samples:
                                continue
                            # Average weights across first n_samples inference passes
                            avg_w = _average_var_weights(samples, cfg.n_samples, var)
                            if not avg_w:
                                continue

                            # ── QC checks (both on matched weights only) ───
                            qc = _qc[cfg.name]
                            qc["total"] += 1
                            # resolve aliases, keep only keys present in model_var_grids
                            matched = {
                                _MODEL_ALIAS.get(m, m): w
                                for m, w in avg_w.items()
                                if _MODEL_ALIAS.get(m, m) in model_var_grids
                            }
                            n_avail = len(model_var_grids)
                            # 1. model count mismatch
                            if len(matched) != n_avail:
                                qc["miss"] += 1
                                logger.debug(
                                    "[miss] %s %s +%dh %s: got %d/%d models  weights=%s",
                                    cfg.name, it_str, lead_h, var,
                                    len(matched), n_avail, matched,
                                )
                            # 2. matched weight sum ≠ 1
                            matched_sum = sum(matched.values())
                            if abs(matched_sum - 1.0) > 0.05:
                                qc["woff"] += 1
                                logger.debug(
                                    "[woff] %s %s +%dh %s: matched_sum=%.3f  weights=%s",
                                    cfg.name, it_str, lead_h, var,
                                    matched_sum, matched,
                                )

                            blend = _apply_weights(model_var_grids, avg_w)
                            if blend is None:
                                continue
                            mrows.append(_mrow(cfg.name, _wrmse(blend, gt64)))
                            if wwriter:
                                for m, w in avg_w.items():
                                    wrows.append(_wrow(cfg.name, m, w))

                    if mrows:
                        writer.writerows(mrows)
                        fcsv.flush()
                        written += len(mrows)
                    if wrows and wwriter:
                        wwriter.writerows(wrows)
                        fwcsv.flush()
                        w_written += len(wrows)

    logger.info("done. Metrics: %d rows → %s (%.0fs)", written, output_csv, time.time() - t0)
    if weights_csv:
        logger.info("      weights: %d rows → %s", w_written, weights_csv)
    for cfg_name, s in _qc.items():
        t = s["total"] or 1
        logger.info(
            "  [QC] %-20s  total=%d  model_miss=%d (%.1f%%)  wsum_off=%d (%.1f%%)",
            cfg_name, s["total"],
            s["miss"], 100.0 * s["miss"] / t,
            s["woff"], 100.0 * s["woff"] / t,
        )
    _print_summary(output_csv, eval_vars, [c.name for c in configs])


# ── Summary table ─────────────────────────────────────────────────────────────

def _print_summary(csv_path: Path, vars: List[str], vlm_names: List[str]) -> None:
    """Print mean WRMSE table and skill scores vs equal_weight."""
    sums: Dict[Tuple[str, str], float] = defaultdict(float)
    cnts: Dict[Tuple[str, str], int]   = defaultdict(int)

    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                sums[(row["run_name"], row["variable"])] += float(row["wrmse"])
                cnts[(row["run_name"], row["variable"])] += 1
            except (KeyError, ValueError):
                pass

    all_runs    = sorted(set(k[0] for k in sums))
    individuals = sorted(r for r in all_runs
                         if r not in vlm_names and r != "equal_weight")
    ordered = (individuals
               + (["equal_weight"] if "equal_weight" in all_runs else [])
               + [r for r in vlm_names if r in all_runs])

    col_w  = max(18, max((len(r) for r in ordered), default=0) + 2)
    sep    = "=" * (col_w + 8 * len(vars))
    header = f"{'run':<{col_w}}" + "".join(f"{v:>8}" for v in vars)

    print(f"\n{sep}")
    print(header)
    print("-" * (col_w + 8 * len(vars)))
    for run in ordered:
        row_str = f"{run:<{col_w}}"
        for v in vars:
            k = (run, v)
            row_str += f"{sums[k]/cnts[k]:>8.2f}" if cnts[k] else f"{'N/A':>8}"
        print(row_str)
    print(sep)

    ew_avail = any(cnts[("equal_weight", v)] > 0 for v in vars)
    if ew_avail and vlm_names:
        print("\nskill score (relative to equal-weight baseline , higher is better): ")
        for run in vlm_names:
            if run not in all_runs:
                continue
            scores = []
            for v in vars:
                ew_cnt = cnts[("equal_weight", v)]
                r_cnt  = cnts[(run, v)]
                if ew_cnt > 0 and r_cnt > 0:
                    scores.append(
                        1.0 - (sums[(run, v)] / r_cnt)
                            / (sums[("equal_weight", v)] / ew_cnt)
                    )
            if scores:
                s = float(np.mean(scores))
                marker = "★" if s > 0.02 else ("△" if s > 0 else "▼")
                print(f"  {run:<{col_w-2}}: {s:+.3%} {marker}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(
        description="VLM ensemble-forecast ablation evaluation (inference-count × Temperature)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""config format: name:path[:n_samples]
  n_samples default 1; the same path is loaded only once.

Examples:
  # inference-countablation
  python eval/eval_vlm.py \\
      --configs \\
          qwen3.5-n1:data/sft_qwen3.5-jan.jsonl:1 \\
          qwen3.5-n3:data/sft_qwen3.5-jan.jsonl:3 \\
          qwen3.5-n5:data/sft_qwen3.5-jan.jsonl:5 \\
      --output results/nsample_ablation.csv

  # Temperatureablation
  python eval/eval_vlm.py \\
      --configs \\
          t0.3:data/sft_qwen3.5-t0.3.jsonl \\
          t0.7:data/sft_qwen3.5-t0.7.jsonl \\
          t1.0:data/sft_qwen3.5-t1.0.jsonl \\
      --output results/temperature_ablation.csv""",
    )

    parser.add_argument(
        "--configs", nargs="+", required=True, metavar="NAME:PATH[:N]",
        help="VLM experiment config , format name:path[:n_samples] , can be repeated",
    )
    parser.add_argument("--baselines", nargs="*",
                        default=["equal_weight", "individual"],
                        choices=["equal_weight", "individual"],
                        help="comparison baselines (default: equal_weight individual; pass an empty list to skip baselines)")
    parser.add_argument("--init-start",    default="20250101",
                        help="evaluation start init_time YYYYMMDD[HH]")
    parser.add_argument("--init-end",      default="20251231",
                        help="evaluation end init_time YYYYMMDD[HH]")
    parser.add_argument("--eval-hours",    nargs="+", type=int, default=[0, 12])
    parser.add_argument("--lead-times",    nargs="+", type=int,
                        default=[24, 48, 72, 96, 120, 144, 168, 192, 216, 240])
    parser.add_argument("--variables",     nargs="+", default=None,
                        help=f"variables to evaluate (default: all {KEY_VARS})")
    parser.add_argument("--forecast-root", default=str(FORECAST_ROOT))
    parser.add_argument("--output",        default="results/vlm_ablation.csv")
    parser.add_argument("--weights-output", default=None,
                        help="optional: per-row weights CSV (run_name/init_time/lead_h/variable/model/weight)")
    parser.add_argument("--workers",       type=int, default=DEFAULT_WORKERS)

    args = parser.parse_args()

    def _parse_dt(s: str) -> datetime:
        return datetime.strptime(s.ljust(10, "0"), "%Y%m%d%H")

    run_vlm_eval(
        configs       = [_parse_config(s) for s in args.configs],
        init_start    = _parse_dt(args.init_start),
        init_end      = _parse_dt(args.init_end),
        lead_times    = args.lead_times,
        eval_hours    = args.eval_hours,
        output_csv    = Path(args.output),
        baselines     = args.baselines,
        forecast_root = Path(args.forecast_root),
        weights_csv   = Path(args.weights_output) if args.weights_output else None,
        vars          = args.variables,
        n_workers     = args.workers,
    )


if __name__ == "__main__":
    main()
