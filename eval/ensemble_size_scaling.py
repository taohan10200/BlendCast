"""
eval/ensemble_size_scaling.py
==============================
Analysis 1: How does ensemble size affect equal-weight vs. optimal WRMSE?

For each k in 1..7:
  - Enumerate all C(7,k) model subsets
  - For a stratified test sample, compute equal_weight and optimal WRMSE per subset
  - Aggregate mean ± std across subsets

Motivation: if the optimal-weight curve drops faster than equal-weight as k grows,
there is increasing value in learning optimal weights.

Usage::

    python eval/ensemble_size_scaling.py \\
        --sample-every 5 \\
        --lead-times 72 120 240 \\
        --vars z500 t850 \\
        --workers 8 \\
        --output results/ensemble_scaling.csv

    python eval/ensemble_size_scaling.py --plot-only results/ensemble_scaling.csv
"""
from __future__ import annotations

import argparse
import csv
import itertools
import logging
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from configs.path_config import FORECAST_ROOT
from env.config import ALL_MODELS
from env.forecast_cache import ForecastCache
from scripts.prepare_sft_from_real_forecasts import (
    area_weighted_rmse,
    build_forecast_stat_grids as _build_stat_grids,
    find_optimal_weights_per_var as _find_optimal,
    load_era5_stat_grids_cached as _load_era5_stat,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ── Per-case subset sweep ─────────────────────────────────────────────────────

def process_case(
    init_time: datetime,
    lead_h: int,
    cache: ForecastCache,
    all_models: List[str],
    vars: List[str],
    subsets_by_k: Dict[int, List[Tuple[str, ...]]],
) -> List[dict]:
    """
    Load forecasts once, regrid to 0.5° stat grid via the SFT pipeline,
    then sweep all k-subsets using the identical solver as benchmark.py.
    Returns list of dicts: {k, subset_id, var, equal_wrmse, opt_wrmse}.
    """
    valid_time = init_time + timedelta(hours=lead_h)
    it_str = init_time.strftime("%Y%m%d%H")

    # Load and regrid forecasts to 0.5° stat grid — same as benchmark.py
    forecasts = cache.load_all_models(init_time, lead_h, n_workers=4)
    if not forecasts:
        return []
    forecasts = {m: fc for m, fc in forecasts.items() if m in all_models}
    fc_stat = _build_stat_grids(forecasts)   # {model → {var → (361,720)}}

    # Load ERA5 at 0.5° stat grid — same as benchmark.py
    era5_stat = _load_era5_stat(valid_time)  # {var → (361,720)}

    if not fc_stat or not era5_stat:
        return []

    rows = []
    for k, subsets in subsets_by_k.items():
        for s_id, subset in enumerate(subsets):
            # Restrict forecast_stat to this subset's available models
            avail_stat = {m: fc_stat[m] for m in subset if m in fc_stat}
            if not avail_stat:
                continue

            # Optimal weights via the exact same solver as benchmark.py
            try:
                opt_weights, _ = _find_optimal(
                    avail_stat, era5_stat, n_restarts=3, min_weight=0.03
                )
            except Exception as e:
                logger.debug("Optimal solver failed %s +%dh k=%d s%d: %s",
                             it_str, lead_h, k, s_id, e)
                opt_weights = {}

            for v in vars:
                if v not in era5_stat:
                    continue
                e5 = era5_stat[v]

                # Models in this subset that have data for variable v
                var_grids = {m: avail_stat[m][v]
                             for m in avail_stat if v in avail_stat[m]}
                if not var_grids:
                    continue

                # Equal-weight blend and WRMSE
                eq_blend = np.mean(
                    np.stack([g.astype(np.float64) for g in var_grids.values()], axis=0),
                    axis=0,
                ).astype(np.float32)
                eq_score = area_weighted_rmse(eq_blend, e5)

                # Optimal-weight blend and WRMSE
                w_dict = opt_weights.get(v, {})
                if w_dict and any(w_dict.get(m, 0.0) > 0 for m in var_grids):
                    blend = np.zeros((361, 720), dtype=np.float64)
                    total_w = 0.0
                    for m, g in var_grids.items():
                        w = w_dict.get(m, 0.0)
                        if w > 0:
                            blend += w * g.astype(np.float64)
                            total_w += w
                    opt_score = area_weighted_rmse(
                        (blend / total_w).astype(np.float32), e5
                    ) if total_w > 1e-9 else eq_score
                else:
                    opt_score = eq_score  # fallback: equal weight

                rows.append({
                    "init_time": it_str,
                    "lead_h": lead_h,
                    "k": k,
                    "subset_id": s_id,
                    "subset": "+".join(sorted(subset)),
                    "variable": v,
                    "equal_wrmse": round(eq_score, 5),
                    "opt_wrmse":   round(opt_score, 5),
                })
    return rows


# ── Main ──────────────────────────────────────────────────────────────────────

def run(args):
    cache = ForecastCache(outputs_root=Path(FORECAST_ROOT))
    all_models = [m for m in ALL_MODELS if m in cache.models]
    logger.info("Available models (%d): %s", len(all_models), all_models)

    if len(all_models) < 2:
        logger.error("Need at least 2 models")
        return

    # Build subsets for each k
    subsets_by_k: Dict[int, List[Tuple[str, ...]]] = {}
    for k in range(1, len(all_models) + 1):
        all_subsets = list(itertools.combinations(all_models, k))
        # Cap at max_subsets_per_k to limit runtime
        if len(all_subsets) > args.max_subsets:
            rng = np.random.default_rng(0)
            idx = rng.choice(len(all_subsets), size=args.max_subsets, replace=False)
            subsets_by_k[k] = [all_subsets[i] for i in sorted(idx)]
        else:
            subsets_by_k[k] = all_subsets
        logger.info("k=%d: %d subsets (total C(7,%d)=%d)",
                    k, len(subsets_by_k[k]), k, len(all_subsets))

    # Discover test init_times filtered by requested hours
    eval_hours = set(args.eval_hours)
    all_its: set = set()
    for m in all_models:
        for it in cache.get_available_init_times(m):
            if it.hour in eval_hours:
                all_its.add(it)
    all_its_sorted = sorted(all_its)

    # Stratified sample: every Nth date
    sampled = all_its_sorted[::args.sample_every]
    if args.max_cases:
        sampled = sampled[:args.max_cases]
    logger.info("Test init_times sampled: %d (every %d)", len(sampled), args.sample_every)

    vars = args.vars
    lead_times = args.lead_times

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    all_rows = []
    cases = [(it, lh) for it in sampled for lh in lead_times]

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(process_case, it, lh, cache, all_models, vars, subsets_by_k): (it, lh)
            for it, lh in cases
        }
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Cases"):
            try:
                rows = fut.result()
                all_rows.extend(rows)
            except Exception as e:
                it, lh = futs[fut]
                logger.debug("Case %s +%dh failed: %s", it.strftime("%Y%m%d%H"), lh, e)

    if not all_rows:
        logger.error("No results collected")
        return

    # Write CSV
    fieldnames = ["init_time", "lead_h", "k", "subset_id", "subset", "variable",
                  "equal_wrmse", "opt_wrmse"]
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)
    logger.info("Saved %d rows → %s", len(all_rows), out_path)

    _plot(out_path, vars, lead_times)


def _plot(csv_path: Path, vars: List[str], lead_times: List[int]):
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Nimbus Sans", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
    })

    df = pd.read_csv(csv_path)

    # Aggregate: mean over (init_time, subset_id) for each (k, var, lead_h)
    # First average over init_times per subset, then over subsets per k
    agg = (df.groupby(["k", "subset_id", "variable", "lead_h"])[["equal_wrmse", "opt_wrmse"]]
             .mean()
             .reset_index())
    agg2 = (agg.groupby(["k", "variable", "lead_h"])[["equal_wrmse", "opt_wrmse"]]
               .agg(["mean", "std"])
               .reset_index())
    agg2.columns = ["k", "variable", "lead_h",
                    "eq_mean", "eq_std", "opt_mean", "opt_std"]

    n_vars = len(vars)
    n_leads = len(lead_times)
    fig, axes = plt.subplots(n_vars, n_leads, figsize=(3.65 * n_leads, 2.75 * n_vars),
                             sharex=True, squeeze=False)

    colors = {"equal_weight": "#2166ac", "optimal": "#d6604d"}

    for vi, v in enumerate(vars):
        for li, lh in enumerate(lead_times):
            ax = axes[vi][li]
            sub = agg2[(agg2["variable"] == v) & (agg2["lead_h"] == lh)].sort_values("k")
            if sub.empty:
                continue

            ks = sub["k"].values
            ax.plot(ks, sub["eq_mean"], "o-", color=colors["equal_weight"],
                    label="Equal weight", lw=1.6, ms=4)
            ax.fill_between(ks,
                            sub["eq_mean"] - sub["eq_std"],
                            sub["eq_mean"] + sub["eq_std"],
                            alpha=0.15, color=colors["equal_weight"])

            ax.plot(ks, sub["opt_mean"], "s-", color=colors["optimal"],
                    label="Optimal", lw=1.6, ms=4)
            ax.fill_between(ks,
                            sub["opt_mean"] - sub["opt_std"],
                            sub["opt_mean"] + sub["opt_std"],
                            alpha=0.15, color=colors["optimal"])

            ax.set_xticks(ks)
            ax.set_xlabel("Ensemble size k", fontsize=8)
            ax.set_title(f"{v.upper()}  T+{lh}h", fontsize=9, pad=2)
            ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))
            if li == 0:
                ax.set_ylabel("WRMSE", fontsize=8)
            if vi == 0 and li == n_leads - 1:
                ax.legend(fontsize=6.8, loc="upper right", frameon=True,
                          borderpad=0.25, handlelength=1.4, handletextpad=0.4)
            ax.tick_params(labelsize=7)
            ax.grid(True, ls="--", lw=0.5, alpha=0.5)

    fig.suptitle("Ensemble size vs. WRMSE: equal-weight and oracle optimal",
                 fontsize=9.5, y=0.962)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93], pad=0.35, w_pad=0.85, h_pad=0.45)

    fig_path = Path(str(csv_path).replace(".csv", ".pdf"))
    fig.savefig(fig_path, bbox_inches="tight", pad_inches=0.02)
    fig_path2 = fig_path.with_suffix(".png")
    fig.savefig(fig_path2, dpi=150, bbox_inches="tight", pad_inches=0.02)
    logger.info("Figure saved → %s", fig_path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Ensemble size scaling analysis")
    ap.add_argument("--output", default="results/ensemble_scaling.csv")
    ap.add_argument("--lead-times", nargs="+", type=int, default=[72, 120, 240])
    ap.add_argument("--vars", nargs="+", default=["z500", "t850"])
    ap.add_argument("--eval-hours", nargs="+", type=int, default=[0],
                    help="Init hours to evaluate (default: 0 = 00Z only)")
    ap.add_argument("--sample-every", type=int, default=1,
                    help="Sample every Nth test init_time (1 = all dates)")
    ap.add_argument("--max-cases", type=int, default=None)
    ap.add_argument("--max-subsets", type=int, default=35,
                    help="Max subsets per k (C(7,4)=35; use 35 for all subsets)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--plot-only", default=None,
                    help="Skip computation; re-plot from existing CSV at this path")
    args = ap.parse_args()

    if args.plot_only:
        p = Path(args.plot_only)
        import pandas as pd
        df = pd.read_csv(p)
        vars_found = df["variable"].unique().tolist()
        leads_found = sorted(df["lead_h"].unique().tolist())
        _plot(p, vars_found, leads_found)
    else:
        run(args)


if __name__ == "__main__":
    main()
