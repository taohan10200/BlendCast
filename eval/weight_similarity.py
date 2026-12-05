"""
eval/weight_similarity.py
==========================
Analysis 2: How similar are predicted/baseline weight distributions to oracle optimal?

Compares per-(init_time, lead_h, variable) model weight vectors from:
  - Oracle optimal weights  (from benchmark run with --methods optimal)
  - BlendCast weights       (from inference JSONL)
  - Equal-weight and optional BMA/EMOS baseline weights

Similarity metrics per (init_time, lead_h, var):
  - L1 distance to oracle: Σ|w_pred - w_opt| ∈ [0, 2]
  - Spearman rank correlation of weight vectors with oracle
  - Top-1 accuracy: I(top_oracle ∈ top_pred), tie-normalised

Usage::

    python eval/weight_similarity.py \\
        --optimal-weights  results/optimal_weights.csv \\
        --blendcast-jsonl  results/agentcast_ckpt3400_t0.7_n1.jsonl \\
        --include-bma \\
        --bma-checkpoint   results/bma_2025.json \\
        --output           results/weight_similarity.csv
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from env.config import ALL_MODELS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Canonical model order
MODELS = list(ALL_MODELS)  # ["pangu","stormer","fengwu","fuxi","graphcast","aurora","aifs"]

# BlendCast uses abbreviated names — remap to canonical
_BLENDCAST_ALIAS = {
    "feng":    "fengwu",
    "feng2":   "fengwu",
    "fux":     "fuxi",
    "graph":   "graphcast",
    "grapher": "graphcast",
    "pangu":   "pangu",
    "stormer": "stormer",
    "aurora":  "aurora",
    "aifs":    "aifs",
}


def _normalize_weights(raw: Dict[str, float], models: List[str]) -> np.ndarray:
    """Map {model→weight} to canonical vector; normalize to sum=1."""
    vec = np.array([raw.get(m, 0.0) for m in models], dtype=np.float64)
    total = vec.sum()
    return vec / total if total > 1e-9 else np.ones(len(models)) / len(models)


def _load_jsonl_weights(
    path: Path,
    alias: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """
    Load VLM weight JSONL → long-format DataFrame:
    columns: init_time (str), lead_h (int), variable (str), model (str), weight (float)
    """
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                meta = rec.get("meta", {})
                it = str(meta.get("init_time", ""))
                lh = int(meta.get("lead_h", 0))
                pw: Dict[str, Dict[str, float]] = meta.get("per_var_weights", {})
                if not it or not lh or not pw:
                    continue
                for var, model_weights in pw.items():
                    for m_raw, w in model_weights.items():
                        m = alias.get(m_raw, m_raw) if alias else m_raw
                        if m not in MODELS:
                            continue
                        rows.append({"init_time": it, "lead_h": lh,
                                     "variable": var, "model": m, "weight": float(w)})
            except Exception:
                continue
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # Merge duplicate canonical members introduced by aliases before normalising.
    df = (df.groupby(["init_time", "lead_h", "variable", "model"], as_index=False)["weight"]
            .sum())
    # Normalize per (init_time, lead_h, variable)
    group_sum = df.groupby(["init_time", "lead_h", "variable"])["weight"].transform("sum")
    df["weight"] = df["weight"] / group_sum.clip(lower=1e-9)
    return df


def _l1_distance(w1: np.ndarray, w2: np.ndarray) -> float:
    return float(np.abs(w1 - w2).sum())


def _spearman(w1: np.ndarray, w2: np.ndarray) -> float:
    from scipy.stats import spearmanr
    if np.all(w1 == w1[0]) or np.all(w2 == w2[0]):
        return 0.0  # degenerate (all same weight)
    corr, _ = spearmanr(w1, w2)
    return float(corr) if np.isfinite(corr) else 0.0


def _top1_acc(w1: np.ndarray, w2: np.ndarray) -> float:
    """Tie-normalised top-1 match.

    The oracle top member is treated as a single argmax. If the predicted method has
    a tied maximum (equal-weight/EMOS), it allocates equal probability over the tied
    members rather than arbitrarily choosing the first model.
    """
    oracle_top = int(np.argmax(w1))
    pred_ties = np.flatnonzero(np.isclose(w2, np.max(w2), rtol=0.0, atol=1e-12))
    if len(pred_ties) == 0:
        return 0.0
    return float(oracle_top in pred_ties) / float(len(pred_ties))


def _make_uniform_weights(reference_df: pd.DataFrame, models: Sequence[str]) -> pd.DataFrame:
    """
    Build equal coefficients over the members available for each
    (init_time, lead_h, variable) case in the oracle reference.
    """
    rows = []
    ref = reference_df[reference_df["model"].isin(models)]
    for (it, lh, var), group in ref.groupby(["init_time", "lead_h", "variable"]):
        avail = [m for m in models if m in set(group["model"])]
        if not avail:
            continue
        w = 1.0 / len(avail)
        for m in avail:
            rows.append({
                "init_time": str(it),
                "lead_h": int(lh),
                "variable": var,
                "model": m,
                "weight": w,
            })
    return pd.DataFrame(rows)


def _split_checkpoint_key(key: str) -> Tuple[str, int, str]:
    var, lead_h, model = key.split("\x00")
    return var, int(lead_h), model


def _load_bma_weights_from_checkpoint(
    path: Path,
    reference_df: pd.DataFrame,
    models: Sequence[str],
) -> pd.DataFrame:
    """
    Convert benchmark.py's BMA checkpoint (sse/cnt) into long-format weights.

    benchmark.py defines BMA weights as inverse-RMSE per (variable, lead, model):
      w_m = (1 / RMSE_m) / sum_j (1 / RMSE_j)
    The weights are static across initialization times, so we expand them onto every
    oracle-reference case for the same (variable, lead).
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    sse = {_split_checkpoint_key(k): float(v) for k, v in data.get("sse", {}).items()}
    cnt = {_split_checkpoint_key(k): int(v) for k, v in data.get("cnt", {}).items()}

    rows = []
    ref = reference_df[reference_df["model"].isin(models)]
    for (it, lh, var), group in ref.groupby(["init_time", "lead_h", "variable"]):
        avail = [m for m in models if m in set(group["model"])]
        rmse = {}
        for m in avail:
            key = (var, int(lh), m)
            n = cnt.get(key, 0)
            if n > 0 and key in sse:
                rmse[m] = (sse[key] / n) ** 0.5

        if rmse:
            inv = {m: 1.0 / (r + 1e-9) for m, r in rmse.items()}
            total = sum(inv.values())
            weights = {m: inv[m] / total for m in inv}
        else:
            weights = {m: 1.0 / len(avail) for m in avail}

        for m, w in weights.items():
            rows.append({
                "init_time": str(it),
                "lead_h": int(lh),
                "variable": var,
                "model": m,
                "weight": float(w),
            })
    return pd.DataFrame(rows)


def compute_similarity(
    opt_df: pd.DataFrame,       # long-format optimal weights
    pred_df: pd.DataFrame,      # long-format predicted weights
    models: List[str],
    label: str,
) -> pd.DataFrame:
    """
    For each (init_time, lead_h, variable) in the intersection,
    compute L1, Spearman, top-1 between pred and optimal.
    """
    # Pivot to wide format: index=(init_time, lead_h, variable), columns=model
    def _pivot(df):
        return (df.pivot_table(index=["init_time", "lead_h", "variable"],
                               columns="model", values="weight", fill_value=0.0)
                  .reindex(columns=models, fill_value=0.0))

    opt_wide  = _pivot(opt_df[opt_df["model"].isin(models)])
    pred_wide = _pivot(pred_df[pred_df["model"].isin(models)])

    # Align on common keys
    common_idx = opt_wide.index.intersection(pred_wide.index)
    if common_idx.empty:
        logger.warning("No overlapping (init_time, lead_h, variable) for %s", label)
        return pd.DataFrame()

    opt_arr  = opt_wide.loc[common_idx].values   # (N, M)
    pred_arr = pred_wide.loc[common_idx].values  # (N, M)

    l1   = [_l1_distance(opt_arr[i], pred_arr[i]) for i in range(len(common_idx))]
    sp   = [_spearman(opt_arr[i], pred_arr[i])    for i in range(len(common_idx))]
    top1 = [_top1_acc(opt_arr[i], pred_arr[i])    for i in range(len(common_idx))]

    result = pd.DataFrame({"l1": l1, "spearman": sp, "top1_acc": top1},
                          index=common_idx).reset_index()
    result["method"] = label
    return result


def compute_confusion_matrix(
    opt_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    models: List[str],
) -> np.ndarray:
    """
    Build a row-normalised 7×7 confusion matrix.

    Rows = oracle top-1 model index, Cols = predicted top-1 model index.
    Cell (i, j) = P(predicted top-1 = models[j] | oracle top-1 = models[i]).
    """
    n = len(models)
    m2i = {m: i for i, m in enumerate(models)}

    def _pivot(df):
        return (df[df["model"].isin(models)]
                .pivot_table(index=["init_time", "lead_h", "variable"],
                             columns="model", values="weight", fill_value=0.0)
                .reindex(columns=models, fill_value=0.0))

    opt_wide  = _pivot(opt_df)
    pred_wide = _pivot(pred_df)
    common    = opt_wide.index.intersection(pred_wide.index)
    if common.empty:
        return np.zeros((n, n))

    opt_arr  = opt_wide.loc[common].values   # (N, M)
    pred_arr = pred_wide.loc[common].values  # (N, M)

    matrix = np.zeros((n, n), dtype=np.float64)
    for opt_row, pred_row in zip(opt_arr, pred_arr):
        i = int(np.argmax(opt_row))
        pred_ties = np.flatnonzero(np.isclose(pred_row, np.max(pred_row), rtol=0.0, atol=1e-12))
        if len(pred_ties) == 0:
            continue
        for j in pred_ties:
            matrix[i, int(j)] += 1.0 / len(pred_ties)

    # Row-normalise: each row = conditional distribution over predicted top-1
    row_sums = matrix.sum(axis=1, keepdims=True).clip(min=1.0)
    return matrix / row_sums


def _plot_confusion_matrices(
    matrices: Dict[str, np.ndarray],   # {method_label: (7,7) row-normalised}
    models: List[str],
    sim_df: pd.DataFrame,
    out_dir: Path,
    basename: str = "weight_confusion",
    title: Optional[str] = None,
):
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    labels = [m.capitalize() for m in models]
    methods = list(matrices.keys())
    n_panels = len(methods)

    n_cols = n_panels if n_panels <= 3 else 2
    n_rows = int(np.ceil(n_panels / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.2 * n_cols, 5.8 * n_rows))
    axes = np.atleast_1d(axes).ravel()

    cmap = "Blues"

    for ax, method in zip(axes, methods):
        mat = matrices[method]
        im = ax.imshow(mat, vmin=0.0, vmax=1.0, cmap=cmap, aspect="equal")

        # Cell annotations
        for i in range(len(models)):
            for j in range(len(models)):
                val = mat[i, j]
                color = "white" if val > 0.55 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=11.5, color=color)

        ax.set_xticks(range(len(models)))
        ax.set_yticks(range(len(models)))
        ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=13)
        ax.set_yticklabels(labels, fontsize=13)
        ax.set_xlabel("Predicted top-1 member", fontsize=14)
        ax.set_ylabel("Oracle top-1 member", fontsize=14)

        # L1, Spearman, and tie-aware top-1 from sim_df
        sub = sim_df[sim_df["method"] == method]
        l1_m  = sub["l1"].mean()   if not sub.empty else float("nan")
        sp_m  = sub["spearman"].mean() if not sub.empty else float("nan")
        acc_m = sub["top1_acc"].mean() if not sub.empty else float("nan")

        panel_title = (f"({chr(ord('a') + methods.index(method))}) {method}\n"
                       f"Top-1 acc $\\uparrow$ = {acc_m*100:.1f}%   "
                       f"L1 $\\downarrow$ = {l1_m:.3f}   "
                       f"Spearman $\\uparrow$ = {sp_m:.3f}")
        ax.set_title(panel_title, fontsize=14, pad=10)

        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("P(predicted | oracle)", fontsize=14)
        cbar.ax.tick_params(labelsize=12)

    for ax in axes[n_panels:]:
        ax.axis("off")

    fig.suptitle(
        title
        or "Top-1 member prediction vs. oracle "
        "(row-normalised confusion matrix; ties distributed uniformly)",
        fontsize=14, y=1.01,
    )
    fig.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{basename}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{basename}.png", dpi=150, bbox_inches="tight")
    logger.info("Confusion matrix figure → %s/%s.pdf", out_dir, basename)
    plt.close(fig)


def _parse_labeled_path(value: str) -> Tuple[str, Path]:
    if ":" not in value:
        raise argparse.ArgumentTypeError(
            "Expected LABEL:PATH, e.g. Kimi-K2.5:results/weights/baseline_kimi-k2.5_t0.7.jsonl"
        )
    label, path = value.split(":", 1)
    label = label.strip()
    path = path.strip()
    if not label or not path:
        raise argparse.ArgumentTypeError("Both LABEL and PATH are required")
    return label, Path(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--optimal-weights",  required=True,
                    help="CSV from benchmark run (columns: init_time,lead_h,method,variable,model,weight)")
    ap.add_argument("--blendcast-jsonl",  required=True,
                    help="BlendCast inference JSONL (agentcast_ckpt*.jsonl)")
    ap.add_argument("--qwen-jsonl",       default=None,
                    help="Deprecated: Qwen3.5-397B weight JSONL (ignored unless --include-qwen)")
    ap.add_argument("--include-qwen", action="store_true",
                    help="Optionally include --qwen-jsonl as an extra comparison panel")
    ap.add_argument("--extra-jsonl", action="append", type=_parse_labeled_path, default=[],
                    metavar="LABEL:PATH",
                    help="Additional VLM/baseline weight JSONL to include in the CSV and appendix confusion figure. Can be repeated.")
    ap.add_argument("--extra-confusion-name", default="weight_confusion_llm",
                    help="Basename for the additional confusion figure generated from --extra-jsonl inputs.")
    ap.add_argument("--include-bma", action="store_true",
                    help="Optionally include BMA inverse-RMSE weights as an extra diagnostic panel")
    ap.add_argument("--include-bma-emos", action="store_true",
                    help="Optionally include BMA and EMOS as extra diagnostic panels")
    ap.add_argument("--bma-checkpoint", default="results/bma_2025.json",
                    help="BMA checkpoint JSON with sse/cnt from benchmark.py; used only with --include-bma-emos")
    ap.add_argument("--output",           default="results/weight_similarity.csv")
    ap.add_argument("--vars",             nargs="+", default=None,
                    help="Variables to include (default: all in optimal weights)")
    ap.add_argument("--lead-times",       nargs="+", type=int, default=None,
                    help="Lead times to include (default: all)")
    args = ap.parse_args()

    # Load optimal weights
    logger.info("Loading optimal weights from %s", args.optimal_weights)
    opt_all = pd.read_csv(args.optimal_weights)
    opt_df = opt_all[opt_all["method"] == "optimal"].copy()
    if args.vars:
        opt_df = opt_df[opt_df["variable"].isin(args.vars)]
    if args.lead_times:
        opt_df = opt_df[opt_df["lead_h"].isin(args.lead_times)]
    opt_df["init_time"] = opt_df["init_time"].astype(str)
    logger.info("Optimal weights: %d rows, %d unique (init,lead,var)",
                len(opt_df),
                opt_df.groupby(["init_time", "lead_h", "variable"]).ngroups)

    # Load BlendCast weights
    logger.info("Loading BlendCast weights from %s", args.blendcast_jsonl)
    blendcast_df = _load_jsonl_weights(Path(args.blendcast_jsonl), alias=_BLENDCAST_ALIAS)
    if args.vars:
        blendcast_df = blendcast_df[blendcast_df["variable"].isin(args.vars)]
    if args.lead_times:
        blendcast_df = blendcast_df[blendcast_df["lead_h"].isin(args.lead_times)]
    logger.info("BlendCast weights: %d rows", len(blendcast_df))

    # Deterministic equal-weight baseline.
    logger.info("Building equal-weight coefficient baseline from oracle coverage")
    equal_df = _make_uniform_weights(opt_df, MODELS)
    if args.vars:
        equal_df = equal_df[equal_df["variable"].isin(args.vars)]
    if args.lead_times:
        equal_df = equal_df[equal_df["lead_h"].isin(args.lead_times)]
    logger.info("Equal-weight rows: %d", len(equal_df))

    bma_df = pd.DataFrame()
    emos_df = pd.DataFrame()
    if args.include_bma or args.include_bma_emos:
        logger.info("Loading optional BMA checkpoint from %s", args.bma_checkpoint)
        bma_df = _load_bma_weights_from_checkpoint(Path(args.bma_checkpoint), opt_df, MODELS)
        if args.vars:
            bma_df = bma_df[bma_df["variable"].isin(args.vars)]
        if args.lead_times:
            bma_df = bma_df[bma_df["lead_h"].isin(args.lead_times)]
        logger.info("BMA rows: %d", len(bma_df))
    if args.include_bma_emos:
        # EMOS in benchmark.py applies per-member bias correction and then averages
        # corrected members uniformly, so its mixture coefficients are the same as
        # equal-weight coefficients for the available members.
        emos_df = _make_uniform_weights(opt_df, MODELS)
        if args.vars:
            emos_df = emos_df[emos_df["variable"].isin(args.vars)]
        if args.lead_times:
            emos_df = emos_df[emos_df["lead_h"].isin(args.lead_times)]
        logger.info("EMOS rows: %d", len(emos_df))

    # Load Qwen weights (optional)
    qwen_df = pd.DataFrame()
    if args.include_qwen and args.qwen_jsonl:
        logger.info("Loading Qwen weights from %s", args.qwen_jsonl)
        qwen_df = _load_jsonl_weights(Path(args.qwen_jsonl))
        if args.vars:
            qwen_df = qwen_df[qwen_df["variable"].isin(args.vars)]
        if args.lead_times:
            qwen_df = qwen_df[qwen_df["lead_h"].isin(args.lead_times)]
        logger.info("Qwen weights: %d rows", len(qwen_df))

    # Compute similarity
    frames = []
    sim_bc = compute_similarity(opt_df, blendcast_df, MODELS, "BlendCast")
    if not sim_bc.empty:
        frames.append(sim_bc)
        logger.info("BlendCast similarity — L1=%.4f  Spearman=%.4f  Top-1=%.3f",
                    sim_bc["l1"].mean(), sim_bc["spearman"].mean(), sim_bc["top1_acc"].mean())

    comparisons = [("Equal-weight", equal_df)]
    if args.include_bma or args.include_bma_emos:
        comparisons.append(("BMA", bma_df))
    if args.include_bma_emos:
        comparisons.append(("EMOS", emos_df))

    for label, pred_df in comparisons:
        sim = compute_similarity(opt_df, pred_df, MODELS, label)
        if not sim.empty:
            frames.append(sim)
            logger.info("%-12s similarity — L1=%.4f  Spearman=%.4f  Top-1=%.3f",
                        label, sim["l1"].mean(), sim["spearman"].mean(), sim["top1_acc"].mean())

    if not qwen_df.empty:
        sim_q = compute_similarity(opt_df, qwen_df, MODELS, "Qwen3.5-397B")
        if not sim_q.empty:
            frames.append(sim_q)
            logger.info("Qwen similarity     — L1=%.4f  Spearman=%.4f  Top-1=%.3f",
                        sim_q["l1"].mean(), sim_q["spearman"].mean(), sim_q["top1_acc"].mean())

    extra_dfs: Dict[str, pd.DataFrame] = {}
    for label, path in args.extra_jsonl:
        logger.info("Loading extra weights %-16s from %s", label, path)
        extra_df = _load_jsonl_weights(path, alias=_BLENDCAST_ALIAS)
        if args.vars:
            extra_df = extra_df[extra_df["variable"].isin(args.vars)]
        if args.lead_times:
            extra_df = extra_df[extra_df["lead_h"].isin(args.lead_times)]
        logger.info("%s weights: %d rows", label, len(extra_df))
        if extra_df.empty:
            continue
        extra_dfs[label] = extra_df
        sim_extra = compute_similarity(opt_df, extra_df, MODELS, label)
        if not sim_extra.empty:
            frames.append(sim_extra)
            logger.info("%-16s similarity — L1=%.4f  Spearman=%.4f  Top-1=%.3f",
                        label, sim_extra["l1"].mean(), sim_extra["spearman"].mean(),
                        sim_extra["top1_acc"].mean())

    if not frames:
        logger.error("No similarity results computed")
        return

    sim_df = pd.concat(frames, ignore_index=True)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sim_df.to_csv(out_path, index=False)
    logger.info("Saved similarity results → %s", out_path)

    # Per-variable summary
    print("\n── Similarity summary by variable ──")
    summary = (sim_df.groupby(["method", "variable"])[["l1", "spearman", "top1_acc"]]
                     .mean()
                     .round(4))
    print(summary.to_string())

    # Confusion matrices
    matrices: Dict[str, np.ndarray] = {}
    mat_bc = compute_confusion_matrix(opt_df, blendcast_df, MODELS)
    matrices["BlendCast"] = mat_bc
    matrices["Equal-weight"] = compute_confusion_matrix(opt_df, equal_df, MODELS)
    if args.include_bma or args.include_bma_emos:
        matrices["BMA"] = compute_confusion_matrix(opt_df, bma_df, MODELS)
    if args.include_bma_emos:
        matrices["EMOS"] = compute_confusion_matrix(opt_df, emos_df, MODELS)
    if not qwen_df.empty:
        mat_q = compute_confusion_matrix(opt_df, qwen_df, MODELS)
        matrices["Qwen3.5-397B"] = mat_q
    extra_matrices: Dict[str, np.ndarray] = {}
    for label, pred_df in extra_dfs.items():
        extra_matrices[label] = compute_confusion_matrix(opt_df, pred_df, MODELS)

    print("\n── Tie-aware top-1 accuracy per method ──")
    for label in list(matrices) + list(extra_matrices):
        sub = sim_df[sim_df["method"] == label]
        if not sub.empty:
            print(f"  {label}: {sub['top1_acc'].mean()*100:.1f}%")

    _plot_confusion_matrices(matrices, MODELS, sim_df, out_path.parent)
    if extra_matrices:
        _plot_confusion_matrices(
            extra_matrices,
            MODELS,
            sim_df,
            out_path.parent,
            basename=args.extra_confusion_name,
            title=(
                "External VLM top-1 member prediction vs. oracle "
                "(row-normalised; ties distributed uniformly)"
            ),
        )


if __name__ == "__main__":
    main()
