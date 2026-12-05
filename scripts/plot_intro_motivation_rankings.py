#!/usr/bin/env python3
"""Create introduction motivation figures from per-initialization metrics.

The figures are designed to support three claims:

1. The best AI NWP member changes with forecast lead time.
2. The best member changes with initialization time.
3. The best member changes with the verified weather time.

The script reads compact CSV metrics from NWP-Benchmark's ``metrics/by_init`` folder
and writes both publication-style figures and the intermediate summary tables.
"""

from __future__ import annotations

import argparse
import calendar
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch, Rectangle
from matplotlib.transforms import Bbox
import pandas as pd

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Nimbus Sans", "Helvetica", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


DEFAULT_METRICS_DIR = Path(
    "external/NWP-Benchmark/nwp_outputs/era5_monthly_202506_v2/metrics/by_init"
)
DEFAULT_OUTPUT_DIR = Path("./manuscript/figures/motivation")
DEFAULT_CACHE_FILENAME = "compact_metrics_used_for_motivation_figures.csv"
DEFAULT_INDIVIDUAL_CACHE_FILENAME = "individual_metrics_used_for_motivation_figures.csv"

DEFAULT_MODELS = ["aifs", "aurora", "fengwu", "fuxi", "graphcast", "pangu", "stormer"]
DEFAULT_LEADS = list(range(24, 241, 24))

MODEL_LABELS = {
    "aifs": "AIFS",
    "aurora": "Aurora",
    "fengwu": "FengWu",
    "fuxi": "FuXi",
    "graphcast": "GraphCast",
    "pangu": "Pangu",
    "stormer": "Stormer",
}

MODEL_COLORS = {
    "aifs": "#6F4E7C",
    "aurora": "#17A589",
    "fengwu": "#4E9F50",
    "fuxi": "#9B59B6",
    "graphcast": "#D95F02",
    "pangu": "#E69F00",
    "stormer": "#377EB8",
}

CASE_RELATIVE_CMAP = LinearSegmentedColormap.from_list(
    "case_relative_wrmse",
    ["#2C7FB8", "#7FCDBB", "#C7E9B4", "#F7F4A6", "#FDD49E"],
)

VARIABLE_LABELS = {
    "t2m": "T2m",
    "z_500": "Z500",
    "z500": "Z500",
    "q_850": "Q850",
    "q850": "Q850",
    "t_850": "T850",
    "t850": "T850",
    "u_850": "U850",
    "u850": "U850",
    "u10": "U10",
    "v10": "V10",
    "msl": "MSL",
}

VARIABLE_ALIASES = {
    "z500": "z_500",
    "z850": "z_850",
    "q850": "q_850",
    "q700": "q_700",
    "t850": "t_850",
    "t500": "t_500",
    "u850": "u_850",
    "u500": "u_500",
    "v850": "v_850",
    "v500": "v_500",
}

FILENAME_RE = re.compile(r"^(?P<model>[a-z0-9]+)_(?P<init>\d{10})\.csv$")


@dataclass(frozen=True)
class FigureInputs:
    metrics_dir: Path
    individual_csv: Path | None
    equal_optimal_csv: Path | None
    output_dir: Path
    cache_file: Path | None
    resume_cache: bool
    resume_derived_cache: bool
    plots: list[str]
    year: int
    month: int
    calendar_month_count: int
    models: list[str]
    lead_hours: list[int]
    init_hours: list[int]
    calendar_hours: list[int]
    variables: list[str]
    calendar_variable: str
    metric: str
    case_init_time: str | None


def _parse_int_list(values: Iterable[str]) -> list[int]:
    return [int(v) for item in values for v in str(item).replace(",", " ").split()]


def _parse_str_list(values: Iterable[str]) -> list[str]:
    return [v for item in values for v in str(item).replace(",", " ").split() if v]


def _normalize_variable_name(variable: str) -> str:
    return VARIABLE_ALIASES.get(variable.lower(), variable)


def _dedupe_keep_order(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for value in values:
        if value in seen:
            continue
        deduped.append(value)
        seen.add(value)
    return deduped


def _filename_variable_token(variable: str) -> str:
    label = VARIABLE_LABELS.get(variable, variable).lower()
    return re.sub(r"[^a-z0-9]+", "_", label).strip("_")


def parse_args() -> FigureInputs:
    parser = argparse.ArgumentParser(
        description="Plot BlendCast introduction motivation ranking figures."
    )
    parser.add_argument("--metrics-dir", type=Path, default=DEFAULT_METRICS_DIR)
    parser.add_argument(
        "--individual-csv",
        type=Path,
        default=None,
        help=(
            "Optional single-file individual result table with columns "
            "init_time, lead_h, method, variable, and metric."
        ),
    )
    parser.add_argument(
        "--equal-optimal-csv",
        type=Path,
        default=Path("./results/equal_and_optimal_wrmse_2025.csv"),
        help="Equal-weight versus optimal-weight WRMSE table for the oracle potential figure.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--cache-file",
        type=Path,
        default=None,
        help=(
            "Compact metrics cache path. Defaults to "
            f"<output-dir>/{DEFAULT_CACHE_FILENAME}."
        ),
    )
    parser.add_argument(
        "--resume-cache",
        action="store_true",
        help=(
            "Load compact metrics from --cache-file and only redraw figures. "
            "If the cache is missing or does not cover the requested variables, "
            "the script falls back to rebuilding it from raw by-init CSVs."
        ),
    )
    parser.add_argument(
        "--resume-derived-cache",
        action="store_true",
        help=(
            "For calendar figures, load already-computed ranking tables from the "
            "output directory when available."
        ),
    )
    parser.add_argument(
        "--plots",
        nargs="+",
        choices=[
            "lead_frequency",
            "init_calendar",
            "valid_calendar",
            "intro_combined",
            "variable_case",
            "oracle_potential",
            "case_oracle_combined",
            "all",
        ],
        default=["all"],
        help="Select which figures to draw. Defaults to all figures.",
    )
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--month", type=int, default=6)
    parser.add_argument(
        "--calendar-month-count",
        type=int,
        default=1,
        help="Number of consecutive months to show in daily calendar plots.",
    )
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--lead-hours", nargs="+", default=[str(x) for x in DEFAULT_LEADS])
    parser.add_argument("--init-hours", nargs="+", default=["0", "12"])
    parser.add_argument(
        "--calendar-hours",
        nargs="+",
        default=None,
        help=(
            "Initialization/valid hours to show as bands in calendar plots. "
            "Defaults to --init-hours."
        ),
    )
    parser.add_argument("--variables", nargs="+", default=["t2m"])
    parser.add_argument("--calendar-variable", default="t2m")
    parser.add_argument(
        "--case-init-time",
        default=None,
        help=(
            "Optional initialization time for the variable-case heatmap, formatted as "
            "YYYYMMDDHH. If omitted, the script selects a case with diverse winners."
        ),
    )
    parser.add_argument("--metric", default="wrmse")
    args = parser.parse_args()

    models = _parse_str_list(args.models)
    variables = _dedupe_keep_order(
        _normalize_variable_name(variable) for variable in _parse_str_list(args.variables)
    )
    calendar_variable = _normalize_variable_name(args.calendar_variable)
    if calendar_variable not in variables:
        variables.append(calendar_variable)
    init_hours = _parse_int_list(args.init_hours)
    calendar_hours = (
        _parse_int_list(args.calendar_hours) if args.calendar_hours is not None else init_hours
    )

    return FigureInputs(
        metrics_dir=args.metrics_dir,
        individual_csv=args.individual_csv,
        equal_optimal_csv=args.equal_optimal_csv,
        output_dir=args.output_dir,
        cache_file=args.cache_file,
        resume_cache=args.resume_cache,
        resume_derived_cache=args.resume_derived_cache,
        plots=_parse_str_list(args.plots),
        year=args.year,
        month=args.month,
        calendar_month_count=args.calendar_month_count,
        models=models,
        lead_hours=_parse_int_list(args.lead_hours),
        init_hours=init_hours,
        calendar_hours=calendar_hours,
        variables=variables,
        calendar_variable=calendar_variable,
        metric=args.metric,
        case_init_time=str(args.case_init_time).zfill(10) if args.case_init_time else None,
    )


def get_cache_path(cfg: FigureInputs) -> Path:
    if cfg.cache_file is not None:
        return cfg.cache_file
    if cfg.individual_csv is not None:
        return cfg.output_dir / DEFAULT_INDIVIDUAL_CACHE_FILENAME
    return cfg.output_dir / DEFAULT_CACHE_FILENAME


def discover_metric_files(cfg: FigureInputs) -> list[tuple[Path, str, pd.Timestamp]]:
    files: list[tuple[Path, str, pd.Timestamp]] = []
    for path in sorted(cfg.metrics_dir.glob("*.csv")):
        match = FILENAME_RE.match(path.name)
        if not match:
            continue
        model = match.group("model")
        if model not in cfg.models:
            continue
        init = pd.to_datetime(match.group("init"), format="%Y%m%d%H")
        if init.year != cfg.year or init.hour not in cfg.init_hours:
            continue
        files.append((path, model, init))
    return files


def normalize_metric_frame(df: pd.DataFrame, cfg: FigureInputs) -> pd.DataFrame:
    required_cols = ["init_time", "valid_time", "lead_hours", "variable", cfg.metric, "model"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Metric table is missing required columns: {missing}")

    df = df.copy()
    df["init_time"] = df["init_time"].astype(str).str.zfill(10)
    df["valid_time"] = df["valid_time"].astype(str)
    df["lead_hours"] = pd.to_numeric(df["lead_hours"], errors="coerce")
    df[cfg.metric] = pd.to_numeric(df[cfg.metric], errors="coerce")
    df = df.dropna(subset=["lead_hours", cfg.metric])
    df["init_dt"] = pd.to_datetime(df["init_time"], format="%Y%m%d%H")
    df["valid_dt"] = pd.to_datetime(df["valid_time"])

    return df[
        (df["init_dt"].dt.year == cfg.year)
        & (df["init_dt"].dt.hour.isin(cfg.init_hours))
        & (df["model"].isin(cfg.models))
        & (df["variable"].isin(cfg.variables))
        & (df["lead_hours"].isin(cfg.lead_hours))
    ].copy()


def normalize_individual_frame(df: pd.DataFrame, cfg: FigureInputs) -> pd.DataFrame:
    rename_map = {
        "lead_h": "lead_hours",
        "method": "model",
    }
    df = df.rename(columns=rename_map).copy()
    required_cols = ["init_time", "lead_hours", "variable", cfg.metric, "model"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Individual result table is missing required columns: {missing}")

    df["init_time"] = df["init_time"].astype(str).str.zfill(10)
    df["lead_hours"] = pd.to_numeric(df["lead_hours"], errors="coerce")
    df[cfg.metric] = pd.to_numeric(df[cfg.metric], errors="coerce")
    df["variable"] = df["variable"].astype(str).map(_normalize_variable_name)
    df = df.dropna(subset=["lead_hours", cfg.metric])
    df["init_dt"] = pd.to_datetime(df["init_time"], format="%Y%m%d%H")
    df["valid_dt"] = df["init_dt"] + pd.to_timedelta(df["lead_hours"], unit="h")
    df["valid_time"] = df["valid_dt"].dt.strftime("%Y-%m-%d %H:%M:%S")

    return df[
        (df["init_dt"].dt.year == cfg.year)
        & (df["init_dt"].dt.hour.isin(cfg.init_hours))
        & (df["model"].isin(cfg.models))
        & (df["variable"].isin(cfg.variables))
        & (df["lead_hours"].isin(cfg.lead_hours))
    ][
        [
            "init_time",
            "valid_time",
            "lead_hours",
            "variable",
            cfg.metric,
            "model",
            "init_dt",
            "valid_dt",
        ]
    ].copy()


def cache_covers_request(df: pd.DataFrame, cfg: FigureInputs) -> bool:
    variables = set(df["variable"].unique())
    models = set(df["model"].unique())
    leads = set(int(x) for x in df["lead_hours"].unique())
    missing_variables = sorted(set(cfg.variables) - variables)
    missing_models = sorted(set(cfg.models) - models)
    missing_leads = sorted(set(cfg.lead_hours) - leads)

    if missing_variables:
        print(f"cache does not cover requested variables: {missing_variables}")
    if missing_models:
        print(f"cache does not cover requested models: {missing_models}")
    if missing_leads:
        print(f"cache does not cover requested lead hours: {missing_leads}")

    return not (missing_variables or missing_models or missing_leads)


def load_cached_metrics(cfg: FigureInputs, cache_path: Path) -> pd.DataFrame | None:
    if not cache_path.exists():
        print(f"cache not found: {cache_path}")
        return None

    data = pd.read_csv(cache_path, dtype={"init_time": str})
    data = normalize_metric_frame(data, cfg)
    if data.empty:
        print("cache exists but has no rows after applying the requested filters")
        return None
    if not cache_covers_request(data, cfg):
        return None
    return data


def load_metrics(cfg: FigureInputs) -> pd.DataFrame:
    if cfg.individual_csv is not None:
        return load_individual_metrics(cfg)

    files = discover_metric_files(cfg)
    if not files:
        raise FileNotFoundError(f"No matching metric files found in {cfg.metrics_dir}")

    required_cols = ["init_time", "valid_time", "lead_hours", "variable", cfg.metric]
    optional_cols = ["model"]
    usecols = required_cols + optional_cols
    chunks: list[pd.DataFrame] = []
    variable_set = set(cfg.variables)
    lead_set = set(cfg.lead_hours)

    for idx, (path, file_model, _) in enumerate(files, start=1):
        try:
            df = pd.read_csv(path, usecols=usecols)
        except ValueError:
            df = pd.read_csv(path)
            missing = [col for col in required_cols if col not in df.columns]
            if missing:
                print(f"skip {path.name}: missing columns {missing}")
                continue
            keep_cols = required_cols + [col for col in optional_cols if col in df.columns]
            df = df[keep_cols]
        if "model" not in df.columns:
            df["model"] = file_model
        df = df[df["variable"].isin(variable_set) & df["lead_hours"].isin(lead_set)]
        if df.empty:
            continue
        df = normalize_metric_frame(df, cfg)
        if df.empty:
            continue
        chunks.append(df)
        if idx % 1000 == 0:
            print(f"loaded {idx}/{len(files)} files")

    if not chunks:
        raise ValueError("Metric files were found, but no rows matched the filters.")
    return pd.concat(chunks, ignore_index=True)


def load_individual_metrics(cfg: FigureInputs) -> pd.DataFrame:
    if cfg.individual_csv is None:
        raise ValueError("No individual CSV path was provided.")
    if not cfg.individual_csv.exists():
        raise FileNotFoundError(f"Individual CSV not found: {cfg.individual_csv}")
    df = pd.read_csv(cfg.individual_csv)
    data = normalize_individual_frame(df, cfg)
    if data.empty:
        raise ValueError("Individual CSV was found, but no rows matched the filters.")
    return data


def best_model_by_group(
    df: pd.DataFrame,
    group_cols: list[str],
    metric: str,
    models: list[str],
    complete_only: bool = True,
) -> pd.DataFrame:
    rows = []
    for key, group in df.groupby(group_cols, sort=True):
        model_scores = group.groupby("model", sort=False)[metric].mean()
        if complete_only and set(model_scores.index) != set(models):
            continue
        if model_scores.empty:
            continue
        best = model_scores.idxmin()
        if not isinstance(key, tuple):
            key = (key,)
        rows.append(
            {
                **dict(zip(group_cols, key)),
                "best_model": best,
                "best_score": float(model_scores.loc[best]),
                "n_models": int(model_scores.shape[0]),
            }
        )
    return pd.DataFrame(rows)


def compute_best_frequency_by_lead(
    df: pd.DataFrame,
    cfg: FigureInputs,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    best_parts: list[pd.DataFrame] = []
    required_pairs = {(model, lead) for model in cfg.models for lead in cfg.lead_hours}
    for variable in cfg.variables:
        var_df = df[df["variable"] == variable]
        coverage = var_df.groupby("init_time").apply(
            lambda g: set(zip(g["model"], g["lead_hours"])) >= required_pairs,
            include_groups=False,
        )
        common_inits = set(coverage[coverage].index)
        filtered = var_df[var_df["init_time"].isin(common_inits)]
        print(f"{variable}: {len(common_inits)} complete full-trajectory starts for lead-frequency plot")
        var_best = best_model_by_group(
            filtered,
            ["variable", "init_time", "lead_hours"],
            cfg.metric,
            cfg.models,
            complete_only=True,
        )
        best_parts.append(var_best)
    best = pd.concat(best_parts, ignore_index=True) if best_parts else pd.DataFrame()
    if best.empty:
        raise ValueError("No complete groups available for lead-frequency plot.")

    summary = (
        best.groupby(["variable", "lead_hours", "best_model"])
        .size()
        .rename("count")
        .reset_index()
    )
    totals = summary.groupby(["variable", "lead_hours"])["count"].transform("sum")
    summary["frequency"] = summary["count"] / totals
    return summary, best


def _draw_lead_frequency_panel(
    ax,
    summary: pd.DataFrame,
    cfg: FigureInputs,
    *,
    variable_fontsize: float = 7.0,
    tick_fontsize: float = 9.0,
    label_fontsize: float = 8.0,
    lead_spacing: float = 0.62,
    group_width: float = 0.50,
) -> None:
    variables = cfg.variables
    lead_positions = [idx * lead_spacing for idx in range(len(cfg.lead_hours))]
    n_variables = max(len(variables), 1)
    bar_width = group_width / n_variables
    variable_offsets = [
        (idx - (n_variables - 1) / 2) * bar_width for idx in range(n_variables)
    ]

    for var_idx, variable in enumerate(variables):
        sub = summary[summary["variable"] == variable]
        pivot = (
            sub.pivot_table(
                index="lead_hours",
                columns="best_model",
                values="frequency",
                fill_value=0.0,
            )
            .reindex(cfg.lead_hours)
            .fillna(0.0)
        )
        x_positions = [x + variable_offsets[var_idx] for x in lead_positions]
        bottom = [0.0] * len(pivot.index)
        for model in cfg.models:
            if model in pivot.columns:
                values = [float(v) for v in pivot[model].to_list()]
            else:
                values = [0.0] * len(pivot.index)
            ax.bar(
                x_positions,
                values,
                bottom=bottom,
                width=bar_width * 0.88,
                color=MODEL_COLORS.get(model, "#999999"),
                edgecolor="white",
                linewidth=0.4,
            )
            bottom = [b + v for b, v in zip(bottom, values)]

        variable_label = VARIABLE_LABELS.get(variable, variable.upper())
        for x in x_positions:
            text = ax.text(
                x,
                0.052,
                variable_label,
                ha="center",
                va="center",
                rotation=90,
                rotation_mode="anchor",
                fontsize=variable_fontsize,
                color="#222222",
                transform=ax.get_xaxis_transform(),
                clip_on=True,
            )
            text.set_path_effects(
                [path_effects.withStroke(linewidth=2.2, foreground="white", alpha=0.75)]
            )

    ax.set_ylim(0, 1)
    ax.set_ylabel("Best-model frequency", fontsize=label_fontsize)
    ax.tick_params(axis="x", pad=3)
    ax.tick_params(axis="both", labelsize=tick_fontsize)
    ax.set_xlabel("lead time", labelpad=4, fontsize=label_fontsize)
    ax.set_xticks(lead_positions)
    ax.set_xticklabels([f"{int(h)}h" for h in cfg.lead_hours])
    ax.set_xlim(lead_positions[0] - 0.31, lead_positions[-1] + 0.31)
    ax.grid(axis="y", alpha=0.2, linewidth=0.6)
    ax.yaxis.set_major_formatter(lambda x, _: f"{int(x * 100)}%")
    for left, right in zip(lead_positions[:-1], lead_positions[1:]):
        boundary = (left + right) / 2
        ax.axvline(boundary, color="#E6E6E6", linewidth=0.6, zorder=0)


def _model_legend_handles(cfg: FigureInputs) -> list[Patch]:
    return [
        Patch(facecolor=MODEL_COLORS.get(m, "#999999"), label=MODEL_LABELS.get(m, m))
        for m in cfg.models
    ]


def plot_best_frequency_by_lead(df: pd.DataFrame, cfg: FigureInputs) -> pd.DataFrame:
    summary, best = compute_best_frequency_by_lead(df, cfg)

    fig, ax = plt.subplots(figsize=(5.8, 3.55))
    _draw_lead_frequency_panel(ax, summary, cfg)

    handles = [
        Patch(facecolor=MODEL_COLORS.get(m, "#999999"), label=MODEL_LABELS.get(m, m))
        for m in cfg.models
    ]
    fig.suptitle(
        "Best-model frequency by lead time and variable",
        x=0.5,
        y=0.935,
        ha="center",
        fontsize=8,
        fontweight="semibold",
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.885),
        ncol=min(len(handles), 7),
        frameon=False,
        fontsize=7.2,
        handlelength=1.25,
        columnspacing=0.85,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.84], pad=0.2)

    filename_variables = [_filename_variable_token(variable) for variable in variables]
    out_base = cfg.output_dir / f"fig_intro_best_frequency_by_lead_{'_'.join(filename_variables)}"
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    summary.to_csv(cfg.output_dir / "best_frequency_by_lead.csv", index=False)
    best.to_csv(cfg.output_dir / "best_model_by_init_lead.csv", index=False)
    return summary


def compute_best_by_init_trajectory(df: pd.DataFrame, cfg: FigureInputs) -> pd.DataFrame:
    sub = df[df["variable"] == cfg.calendar_variable]
    scores = (
        sub.groupby(["init_dt", "init_time", "model"], as_index=False)
        .agg(score=(cfg.metric, "mean"), n_leads=("lead_hours", "nunique"))
    )
    scores = scores[scores["n_leads"] == len(cfg.lead_hours)]
    best = best_model_by_group(
        scores.rename(columns={"score": cfg.metric}),
        ["init_dt", "init_time"],
        cfg.metric,
        cfg.models,
        complete_only=True,
    )
    if best.empty:
        raise ValueError("No complete groups available for initialization calendar.")
    best["dt"] = pd.to_datetime(best["init_dt"])
    best["hour"] = best["dt"].dt.hour
    best["date"] = best["dt"].dt.date
    best.to_csv(cfg.output_dir / "best_model_by_init_trajectory.csv", index=False)
    return best


def compute_best_by_init_day(df: pd.DataFrame, cfg: FigureInputs) -> pd.DataFrame:
    sub = df[df["variable"] == cfg.calendar_variable].copy()
    sub["init_date"] = sub["init_dt"].dt.normalize()
    sub["init_hour"] = sub["init_dt"].dt.hour
    required_pairs = {(hour, lead) for hour in cfg.init_hours for lead in cfg.lead_hours}

    rows = []
    for (init_date, model), group in sub.groupby(["init_date", "model"], sort=True):
        pairs = set(zip(group["init_hour"].astype(int), group["lead_hours"].astype(int)))
        if not required_pairs.issubset(pairs):
            continue
        rows.append(
            {
                "init_date": init_date,
                "model": model,
                cfg.metric: float(group[cfg.metric].mean()),
                "n_init_hours": int(group["init_hour"].nunique()),
                "n_leads": int(group["lead_hours"].nunique()),
                "n_samples": int(group.shape[0]),
            }
        )

    scores = pd.DataFrame(rows)
    best = best_model_by_group(
        scores,
        ["init_date"],
        cfg.metric,
        cfg.models,
        complete_only=True,
    )
    if best.empty:
        raise ValueError("No complete daily groups available for initialization calendar.")
    best["dt"] = pd.to_datetime(best["init_date"])
    best["hour"] = 0
    best["date"] = best["dt"].dt.date
    best.to_csv(cfg.output_dir / "best_model_by_init_day.csv", index=False)
    scores.to_csv(cfg.output_dir / "daily_init_model_scores.csv", index=False)
    return best


def load_best_by_init_day_cache(cfg: FigureInputs) -> pd.DataFrame | None:
    cache_path = cfg.output_dir / "best_model_by_init_day.csv"
    if not cache_path.exists():
        print(f"daily initialization calendar cache not found: {cache_path}")
        return None
    best = pd.read_csv(cache_path)
    required = {"init_date", "best_model", "best_score", "n_models"}
    missing = sorted(required - set(best.columns))
    if missing:
        print(f"daily initialization calendar cache is missing columns: {missing}")
        return None
    best["dt"] = pd.to_datetime(best["init_date"])
    best["hour"] = 0
    best["date"] = best["dt"].dt.date
    return best


def compute_best_by_valid_time(df: pd.DataFrame, cfg: FigureInputs) -> pd.DataFrame:
    sub = df[df["variable"] == cfg.calendar_variable]
    scores = (
        sub.groupby(["valid_dt", "model"], as_index=False)
        .agg(score=(cfg.metric, "mean"), n_samples=("lead_hours", "count"))
    )
    best = best_model_by_group(
        scores.rename(columns={"score": cfg.metric}),
        ["valid_dt"],
        cfg.metric,
        cfg.models,
        complete_only=True,
    )
    if best.empty:
        raise ValueError("No complete groups available for valid-time calendar.")
    best["dt"] = pd.to_datetime(best["valid_dt"])
    best["hour"] = best["dt"].dt.hour
    best["date"] = best["dt"].dt.date
    best.to_csv(cfg.output_dir / "best_model_by_valid_time.csv", index=False)
    return best


def _month_grid(year: int, month: int) -> list[list[int]]:
    cal = calendar.Calendar(firstweekday=0)
    return cal.monthdayscalendar(year, month)


def _month_sequence(year: int, month: int, count: int) -> list[tuple[int, int]]:
    months: list[tuple[int, int]] = []
    for offset in range(max(count, 1)):
        month_index = month - 1 + offset
        months.append((year + month_index // 12, month_index % 12 + 1))
    return months


def _draw_calendar(
    records: pd.DataFrame,
    cfg: FigureInputs,
    title: str,
    subtitle: str,
    filename: str,
) -> None:
    records = records.copy()
    records["dt"] = pd.to_datetime(records["dt"])
    records = records[(records["dt"].dt.year == cfg.year) & (records["dt"].dt.month == cfg.month)]

    weeks = _month_grid(cfg.year, cfg.month)
    n_rows = len(weeks)
    fig, ax = plt.subplots(figsize=(11.5, 1.35 * n_rows + 1.8))
    ax.set_xlim(0, 7)
    ax.set_ylim(0, n_rows + 0.35)
    ax.set_aspect("equal")
    ax.axis("off")

    weekday_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    for i, name in enumerate(weekday_names):
        ax.text(i + 0.5, n_rows + 0.12, name, ha="center", va="bottom", fontsize=8)

    by_day_hour = {
        (row.dt.day, int(row.hour)): row.best_model
        for row in records.itertuples(index=False)
    }
    hours = sorted(set(cfg.init_hours))
    if not hours:
        hours = [0, 12]

    for r, week in enumerate(weeks):
        y = n_rows - r - 1
        for c, day in enumerate(week):
            ax.add_patch(
                Rectangle((c, y), 1, 1, facecolor="#F7F7F7", edgecolor="#D0D0D0", linewidth=0.8)
            )
            if day == 0:
                continue

            slot_height = 1.0 / max(len(hours), 1)
            for slot, hour in enumerate(hours):
                model = by_day_hour.get((day, hour))
                color = MODEL_COLORS.get(model, "#E8E8E8") if model else "#E8E8E8"
                yy = y + 1 - (slot + 1) * slot_height
                ax.add_patch(
                    Rectangle(
                        (c + 0.02, yy + 0.02),
                        0.96,
                        slot_height - 0.04,
                        facecolor=color,
                        edgecolor="white",
                        linewidth=0.6,
                    )
                )
                if model:
                    label = MODEL_LABELS.get(model, model)[:2]
                    ax.text(c + 0.5, yy + slot_height / 2, label, ha="center", va="center", fontsize=7, color="white")
                else:
                    ax.text(c + 0.5, yy + slot_height / 2, f"{hour:02d}", ha="center", va="center", fontsize=7, color="#999999")

            ax.text(c + 0.05, y + 0.93, str(day), ha="left", va="top", fontsize=8, color="#222222")

    handles = [
        Patch(facecolor=MODEL_COLORS.get(m, "#999999"), label=MODEL_LABELS.get(m, m))
        for m in cfg.models
    ]
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 7), frameon=False)
    fig.suptitle(title, y=0.98, fontsize=8, fontweight="semibold")
    fig.text(0.08, 0.925, subtitle, ha="left", va="top", fontsize=8)
    fig.tight_layout(rect=[0.02, 0.08, 0.98, 0.88])

    out_base = cfg.output_dir / filename
    fig.savefig(out_base.with_suffix(".png"), dpi=300)
    fig.savefig(out_base.with_suffix(".pdf"))
    plt.close(fig)


def _draw_daily_calendar(
    records: pd.DataFrame,
    cfg: FigureInputs,
    title: str,
    subtitle: str,
    filename: str,
) -> None:
    records = records.copy()
    records["dt"] = pd.to_datetime(records["dt"])
    months = _month_sequence(cfg.year, cfg.month, cfg.calendar_month_count)
    month_keys = set(months)
    records = records[
        records["dt"].apply(lambda dt: (int(dt.year), int(dt.month)) in month_keys)
    ]

    n_months = len(months)
    panel_cols = 1 if n_months == 1 else 2
    panel_rows = (n_months + panel_cols - 1) // panel_cols
    month_width = 7.0
    month_rows = 6
    header_height = 0.68
    panel_height = month_rows + header_height
    x_gap = 0.48
    y_gap = 0.48
    total_width = panel_cols * month_width + max(panel_cols - 1, 0) * x_gap
    total_height = panel_rows * panel_height + max(panel_rows - 1, 0) * y_gap

    fig = plt.figure(figsize=(3.85, 3.30))
    ax = fig.add_axes([0.015, 0.025, 0.97, 0.70])
    ax.set_xlim(0, total_width)
    ax.set_ylim(0, total_height)
    ax.set_aspect("equal")
    ax.axis("off")

    weekday_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    for idx, (year, month) in enumerate(months):
        panel_col = idx % panel_cols
        panel_row = idx // panel_cols
        x0 = panel_col * (month_width + x_gap)
        y0 = (panel_rows - panel_row - 1) * (panel_height + y_gap)
        month_records = records[(records["dt"].dt.year == year) & (records["dt"].dt.month == month)]
        weeks = _month_grid(year, month)
        while len(weeks) < month_rows:
            weeks.append([0] * 7)

        ax.text(
            x0 + month_width / 2,
            y0 + month_rows + 0.53,
            f"{calendar.month_name[month]} {year}",
            ha="center",
            va="bottom",
            fontsize=5.7,
        )
        for i, name in enumerate(weekday_names):
            ax.text(x0 + i + 0.5, y0 + month_rows + 0.08, name, ha="center", va="bottom", fontsize=4.4)

        by_day = {row.dt.day: row.best_model for row in month_records.itertuples(index=False)}

        for r, week in enumerate(weeks[:month_rows]):
            y = y0 + month_rows - r - 1
            for c, day in enumerate(week):
                x = x0 + c
                model = by_day.get(day)
                facecolor = MODEL_COLORS.get(model, "#F7F7F7") if model else "#F7F7F7"
                ax.add_patch(
                    Rectangle(
                        (x, y),
                        1,
                        1,
                        facecolor="#F7F7F7",
                        edgecolor="#D0D0D0",
                        linewidth=0.32,
                    )
                )
                if day == 0:
                    continue

                ax.add_patch(
                    Rectangle(
                        (x + 0.035, y + 0.055),
                        0.93,
                        0.89,
                        facecolor=facecolor,
                        edgecolor="white",
                        linewidth=0.35,
                    )
                )
                ax.text(x + 0.07, y + 0.91, str(day), ha="left", va="top", fontsize=3.7, color="#222222")
                if model:
                    label = MODEL_LABELS.get(model, model)[:2]
                    ax.text(x + 0.5, y + 0.5, label, ha="center", va="center", fontsize=5.0, color="white")

    handles = [
        Patch(facecolor=MODEL_COLORS.get(m, "#999999"), label=MODEL_LABELS.get(m, m))
        for m in cfg.models
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.905),
        ncol=min(len(handles), 4),
        frameon=False,
        fontsize=6.3,
        handlelength=1.1,
        columnspacing=0.62,
        labelspacing=0.35,
    )
    fig.suptitle(title, x=0.5, y=0.96, ha="center", fontsize=8, fontweight="semibold")
    fig.text(0.5, 0.79, subtitle, ha="center", va="top", fontsize=5.6)

    out_base = cfg.output_dir / filename
    fig.savefig(out_base.with_suffix(".png"), dpi=300)
    fig.canvas.draw()
    tight_bbox = fig.get_tightbbox(fig.canvas.get_renderer())
    fig_width, fig_height = fig.get_size_inches()
    pdf_bbox = Bbox.from_extents(
        max(0.0, tight_bbox.x0 - 0.02),
        0.0,
        min(fig_width, tight_bbox.x1 + 0.02),
        fig_height,
    )
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches=pdf_bbox)
    plt.close(fig)


def _draw_daily_calendar_panel(
    ax,
    records: pd.DataFrame,
    cfg: FigureInputs,
    *,
    month_fontsize: float = 5.7,
    weekday_fontsize: float = 4.4,
    day_fontsize: float = 3.7,
    model_fontsize: float = 5.0,
    x_gap: float = 0.48,
    y_gap: float = 0.48,
    show_year: bool = True,
) -> None:
    records = records.copy()
    records["dt"] = pd.to_datetime(records["dt"])
    months = _month_sequence(cfg.year, cfg.month, cfg.calendar_month_count)
    month_keys = set(months)
    records = records[
        records["dt"].apply(lambda dt: (int(dt.year), int(dt.month)) in month_keys)
    ]

    n_months = len(months)
    panel_cols = 1 if n_months == 1 else 2
    panel_rows = (n_months + panel_cols - 1) // panel_cols
    month_width = 7.0
    month_rows = 6
    header_height = 0.68
    panel_height = month_rows + header_height
    total_width = panel_cols * month_width + max(panel_cols - 1, 0) * x_gap
    total_height = panel_rows * panel_height + max(panel_rows - 1, 0) * y_gap

    ax.set_xlim(0, total_width)
    ax.set_ylim(0, total_height)
    ax.set_aspect("equal")
    ax.axis("off")

    weekday_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    for idx, (year, month) in enumerate(months):
        panel_col = idx % panel_cols
        panel_row = idx // panel_cols
        x0 = panel_col * (month_width + x_gap)
        y0 = (panel_rows - panel_row - 1) * (panel_height + y_gap)
        month_records = records[(records["dt"].dt.year == year) & (records["dt"].dt.month == month)]
        weeks = _month_grid(year, month)
        while len(weeks) < month_rows:
            weeks.append([0] * 7)

        month_title = calendar.month_name[month]
        if show_year:
            month_title = f"{month_title} {year}"
        ax.text(
            x0 + month_width / 2,
            y0 + month_rows + 0.53,
            month_title,
            ha="center",
            va="bottom",
            fontsize=month_fontsize,
        )
        for i, name in enumerate(weekday_names):
            ax.text(
                x0 + i + 0.5,
                y0 + month_rows + 0.08,
                name,
                ha="center",
                va="bottom",
                fontsize=weekday_fontsize,
            )

        by_day = {row.dt.day: row.best_model for row in month_records.itertuples(index=False)}

        for r, week in enumerate(weeks[:month_rows]):
            y = y0 + month_rows - r - 1
            for c, day in enumerate(week):
                x = x0 + c
                model = by_day.get(day)
                facecolor = MODEL_COLORS.get(model, "#F7F7F7") if model else "#F7F7F7"
                ax.add_patch(
                    Rectangle(
                        (x, y),
                        1,
                        1,
                        facecolor="#F7F7F7",
                        edgecolor="#D0D0D0",
                        linewidth=0.32,
                    )
                )
                if day == 0:
                    continue

                ax.add_patch(
                    Rectangle(
                        (x + 0.035, y + 0.055),
                        0.93,
                        0.89,
                        facecolor=facecolor,
                        edgecolor="white",
                        linewidth=0.35,
                    )
                )
                ax.text(
                    x + 0.07,
                    y + 0.91,
                    str(day),
                    ha="left",
                    va="top",
                    fontsize=day_fontsize,
                    color="#222222",
                )
                if model:
                    label = MODEL_LABELS.get(model, model)[:2]
                    ax.text(
                        x + 0.5,
                        y + 0.5,
                        label,
                        ha="center",
                        va="center",
                        fontsize=model_fontsize,
                        color="white",
                    )


def load_or_compute_best_by_init_day(data_loader, cfg: FigureInputs) -> pd.DataFrame:
    if cfg.resume_derived_cache:
        cached = load_best_by_init_day_cache(cfg)
        if cached is not None:
            print("loaded daily initialization ranking cache")
            return cached
    return compute_best_by_init_day(data_loader(), cfg)


def _init_month_token(cfg: FigureInputs) -> str:
    init_months = _month_sequence(cfg.year, cfg.month, cfg.calendar_month_count)
    if len(init_months) == 1:
        return f"{init_months[0][0]}{init_months[0][1]:02d}"
    return (
        f"{init_months[0][0]}{init_months[0][1]:02d}_"
        f"{init_months[-1][0]}{init_months[-1][1]:02d}"
    )


def compute_variable_case(
    df: pd.DataFrame,
    cfg: FigureInputs,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    scores = (
        df.groupby(["init_time", "init_dt", "variable", "model"], as_index=False)
        .agg(score=(cfg.metric, "mean"), n_leads=("lead_hours", "nunique"))
    )
    scores = scores[scores["n_leads"] == len(cfg.lead_hours)].copy()

    complete_pairs = (
        scores.groupby(["init_time", "variable"])["model"]
        .nunique()
        .rename("n_models")
        .reset_index()
    )
    complete_pairs = complete_pairs[complete_pairs["n_models"] == len(cfg.models)][
        ["init_time", "variable"]
    ]
    scores = scores.merge(complete_pairs, on=["init_time", "variable"], how="inner")

    complete_inits = (
        scores.groupby("init_time")["variable"]
        .nunique()
        .rename("n_variables")
        .reset_index()
    )
    complete_inits = complete_inits[
        complete_inits["n_variables"] == len(cfg.variables)
    ]["init_time"]
    scores = scores[scores["init_time"].isin(complete_inits)].copy()
    if scores.empty:
        raise ValueError("No complete initialization has all requested variables and models.")

    winner_rows = []
    for (init_time, variable), group in scores.groupby(["init_time", "variable"], sort=True):
        ordered = group.sort_values("score", kind="mergesort").reset_index(drop=True)
        best = ordered.iloc[0]
        second_score = float(ordered.iloc[1]["score"]) if len(ordered) > 1 else float(best["score"])
        winner_rows.append(
            {
                "init_time": init_time,
                "init_dt": best["init_dt"],
                "variable": variable,
                "best_model": best["model"],
                "best_score": float(best["score"]),
                "second_score": second_score,
                "margin": second_score / float(best["score"]) - 1.0,
            }
        )
    winners = pd.DataFrame(winner_rows)

    case_summary = (
        winners.groupby("init_time", as_index=False)
        .agg(
            init_dt=("init_dt", "first"),
            n_unique_winners=("best_model", "nunique"),
            mean_margin=("margin", "mean"),
            min_margin=("margin", "min"),
        )
        .sort_values(
            ["n_unique_winners", "mean_margin", "min_margin", "init_time"],
            ascending=[False, False, False, True],
        )
    )

    if cfg.case_init_time is not None:
        if cfg.case_init_time not in set(case_summary["init_time"]):
            raise ValueError(
                f"Requested case init time {cfg.case_init_time} is not complete for all variables."
            )
        chosen_init = cfg.case_init_time
    else:
        chosen_init = str(case_summary.iloc[0]["init_time"])

    selected_scores = scores[scores["init_time"] == chosen_init].copy()
    selected_winners = winners[winners["init_time"] == chosen_init].copy()
    selected_scores = selected_scores.merge(
        selected_winners[["variable", "best_model", "best_score"]],
        on="variable",
        how="left",
    )
    selected_scores["relative_wrmse"] = selected_scores["score"] / selected_scores["best_score"]
    return selected_scores, selected_winners, case_summary, chosen_init


def _draw_variable_case_panel(
    fig: plt.Figure,
    ax,
    cax,
    scores: pd.DataFrame,
    chosen_init: str,
    cfg: FigureInputs,
    *,
    title_fontsize: float = 8.0,
    subtitle_fontsize: float = 6.2,
    ytick_fontsize: float = 6.4,
    xtick_fontsize: float = 6.0,
    value_fontsize: float = 5.5,
    badge_fontsize: float = 4.7,
    cbar_label_fontsize: float = 6.2,
    cbar_tick_fontsize: float = 5.8,
    title_y: float = 1.18,
    subtitle_y: float = 1.075,
) -> None:
    case_dt = pd.to_datetime(chosen_init, format="%Y%m%d%H")
    init_label = case_dt.strftime("%Y-%m-%d %HZ")

    matrix = (
        scores.pivot_table(
            index="variable",
            columns="model",
            values="relative_wrmse",
            aggfunc="first",
        )
        .reindex(index=cfg.variables, columns=cfg.models)
    )
    value_series = matrix.stack().dropna()
    vmax = min(max(1.08, float(value_series.quantile(0.95))), 1.35)
    rank_by_cell: dict[tuple[str, str], int] = {}
    for variable, group in scores.groupby("variable", sort=False):
        ordered = group.sort_values(["score", "model"], kind="mergesort").reset_index(drop=True)
        for rank, row in enumerate(ordered.itertuples(index=False), start=1):
            if rank > 3:
                break
            rank_by_cell[(variable, row.model)] = rank

    im = ax.imshow(
        matrix.to_numpy(),
        cmap="RdYlGn_r",
        vmin=1.0,
        vmax=vmax,
        aspect="auto",
    )
    cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
    cbar.set_label("WRMSE / best", fontsize=cbar_label_fontsize, labelpad=1.5)
    cbar.ax.tick_params(labelsize=cbar_tick_fontsize, length=2)

    n_variables = len(cfg.variables)
    n_models = len(cfg.models)
    ax.set_yticks(range(n_variables))
    ax.set_yticklabels([VARIABLE_LABELS.get(v, v.upper()) for v in cfg.variables], fontsize=ytick_fontsize)
    ax.set_xticks(range(n_models))
    ax.set_xticklabels(
        [MODEL_LABELS.get(m, m) for m in cfg.models],
        rotation=35,
        ha="right",
        fontsize=xtick_fontsize,
    )
    ax.tick_params(axis="both", length=0)
    ax.set_xticks([x - 0.5 for x in range(n_models + 1)], minor=True)
    ax.set_yticks([y - 0.5 for y in range(n_variables + 1)], minor=True)
    ax.grid(which="minor", color="white", linewidth=0.9)
    ax.tick_params(which="minor", bottom=False, left=False)

    text_values = matrix.to_dict(orient="index")
    rank_badges = {
        1: ("#D4AF37", "1"),
        2: ("#AEB6BF", "2"),
        3: ("#B87333", "3"),
    }
    for row_idx, variable in enumerate(cfg.variables):
        for col_idx, model in enumerate(cfg.models):
            value = text_values.get(variable, {}).get(model)
            if pd.isna(value):
                continue
            rank = rank_by_cell.get((variable, model))
            ax.text(
                col_idx,
                row_idx,
                f"{float(value):.2f}",
                ha="center",
                va="center",
                fontsize=value_fontsize,
                fontweight="semibold" if rank == 1 else "normal",
                color="#111111",
            )
            if rank in rank_badges:
                badge_color, badge_label = rank_badges[rank]
                badge_x = col_idx + 0.33
                badge_y = row_idx - 0.30
                ax.scatter(
                    [badge_x],
                    [badge_y],
                    s=54,
                    marker="o",
                    color=badge_color,
                    edgecolors="white",
                    linewidths=0.45,
                    zorder=4,
                )
                ax.text(
                    badge_x,
                    badge_y,
                    badge_label,
                    ha="center",
                    va="center",
                    fontsize=badge_fontsize,
                    fontweight="bold",
                    color="white",
                    zorder=5,
                )

    ax.set_xlim(-0.5, n_models - 0.5)
    ax.set_ylim(n_variables - 0.5, -0.5)

    ax.text(
        0.5,
        title_y,
        "Variable-wise best model at one initialization",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=title_fontsize,
        fontweight="semibold",
        clip_on=False,
    )
    ax.text(
        0.5,
        subtitle_y,
        (
            f"Init {init_label}; ranked by Avg. WRMSE over "
            f"T+{min(cfg.lead_hours)}h--T+{max(cfg.lead_hours)}h"
        ),
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=subtitle_fontsize,
        clip_on=False,
    )


def plot_variable_case(df: pd.DataFrame, cfg: FigureInputs) -> None:
    scores, winners, case_summary, chosen_init = compute_variable_case(df, cfg)
    fig = plt.figure(figsize=(6.2, 3.25))
    ax = fig.add_axes([0.105, 0.205, 0.725, 0.625])
    cax = fig.add_axes([0.275, 0.075, 0.34, 0.030])
    _draw_variable_case_panel(fig, ax, cax, scores, chosen_init, cfg)

    token = "_".join(_filename_variable_token(v) for v in cfg.variables)
    out_base = cfg.output_dir / f"fig_intro_variable_case_{token}_{chosen_init}"
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    scores.to_csv(cfg.output_dir / f"variable_case_model_scores_{chosen_init}.csv", index=False)
    winners.to_csv(cfg.output_dir / f"variable_case_best_models_{chosen_init}.csv", index=False)
    case_summary.to_csv(cfg.output_dir / "variable_case_selection_summary.csv", index=False)
    plt.close(fig)


def compute_oracle_potential(
    cfg: FigureInputs,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, float]:
    if cfg.equal_optimal_csv is None:
        raise ValueError("No equal/optimal WRMSE CSV was provided.")
    if not cfg.equal_optimal_csv.exists():
        raise FileNotFoundError(f"Equal/optimal WRMSE CSV not found: {cfg.equal_optimal_csv}")

    df = pd.read_csv(cfg.equal_optimal_csv).copy()
    required = {"init_time", "lead_h", "method", "variable", cfg.metric}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Equal/optimal WRMSE table is missing columns: {missing}")

    df["variable"] = df["variable"].astype(str).map(_normalize_variable_name)
    df["lead_h"] = pd.to_numeric(df["lead_h"], errors="coerce")
    df[cfg.metric] = pd.to_numeric(df[cfg.metric], errors="coerce")
    df = df.dropna(subset=["lead_h", cfg.metric])
    df = df[
        df["variable"].isin(cfg.variables)
        & df["lead_h"].isin(cfg.lead_hours)
        & df["method"].isin(["equal_weight", "optimal"])
    ].copy()
    if df.empty:
        raise ValueError("No rows matched the requested variables and lead hours.")

    per_init_scores = (
        df.pivot_table(
            index=["init_time", "variable", "lead_h"],
            columns="method",
            values=cfg.metric,
            aggfunc="mean",
        )
        .reset_index()
    )
    missing_methods = sorted({"equal_weight", "optimal"} - set(per_init_scores.columns))
    if missing_methods:
        raise ValueError(f"Missing required methods after pivot: {missing_methods}")
    per_init_scores = per_init_scores.dropna(subset=["equal_weight", "optimal"])
    per_init_scores = per_init_scores[per_init_scores["equal_weight"] > 0].copy()
    per_init_scores["gain_pct"] = (
        (per_init_scores["equal_weight"] - per_init_scores["optimal"])
        / per_init_scores["equal_weight"]
        * 100.0
    )
    per_init_scores["gain_pct"] = per_init_scores["gain_pct"].clip(lower=0.0)

    mean_scores = (
        per_init_scores.groupby(["variable", "lead_h"], as_index=False)
        .agg(
            equal_weight=("equal_weight", "mean"),
            optimal=("optimal", "mean"),
            gain_pct=("gain_pct", "mean"),
            n_init=("init_time", "nunique"),
        )
    )

    matrix = (
        mean_scores.pivot_table(
            index="variable",
            columns="lead_h",
            values="gain_pct",
            aggfunc="first",
        )
        .reindex(index=cfg.variables, columns=cfg.lead_hours)
    )
    if matrix.isna().all(axis=None):
        raise ValueError("Oracle potential matrix is empty after filtering.")

    vmax = max(5.0, float(matrix.max().max()))
    vmax = min(20.0, ((vmax + 1.0) // 2.0 + 1.0) * 2.0)
    variable_means = matrix.mean(axis=1)
    return mean_scores, matrix, variable_means, vmax


def _draw_oracle_potential_panel(
    fig: plt.Figure,
    ax,
    bar_ax,
    cax,
    matrix: pd.DataFrame,
    variable_means: pd.Series,
    vmax: float,
    cfg: FigureInputs,
    *,
    title_fontsize: float = 8.0,
    subtitle_fontsize: float = 6.2,
    ytick_fontsize: float = 6.4,
    xtick_fontsize: float = 5.8,
    value_fontsize: float = 5.3,
    mean_fontsize: float = 5.5,
    cbar_label_fontsize: float = 6.2,
    cbar_tick_fontsize: float = 5.8,
    title_y: float = 1.18,
    subtitle_y: float = 1.075,
) -> None:
    im = ax.imshow(
        matrix.to_numpy(),
        cmap="YlGnBu",
        vmin=0.0,
        vmax=vmax,
        aspect="auto",
    )
    cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
    cbar.set_label(
        "WRMSE reduction vs. equal weighting (%)",
        fontsize=cbar_label_fontsize,
        labelpad=1.5,
    )
    cbar.ax.tick_params(labelsize=cbar_tick_fontsize, length=2)

    n_variables = len(cfg.variables)
    n_leads = len(cfg.lead_hours)
    ax.set_yticks(range(n_variables))
    ax.set_yticklabels([VARIABLE_LABELS.get(v, v.upper()) for v in cfg.variables], fontsize=ytick_fontsize)
    ax.set_xticks(range(n_leads))
    ax.set_xticklabels(
        [f"{int(lead)}h" for lead in cfg.lead_hours],
        rotation=35,
        ha="right",
        fontsize=xtick_fontsize,
    )
    ax.tick_params(axis="both", length=0)
    ax.set_xticks([x - 0.5 for x in range(n_leads + 1)], minor=True)
    ax.set_yticks([y - 0.5 for y in range(n_variables + 1)], minor=True)
    ax.grid(which="minor", color="white", linewidth=0.9)
    ax.tick_params(which="minor", bottom=False, left=False)

    for row_idx, variable in enumerate(cfg.variables):
        for col_idx, lead in enumerate(cfg.lead_hours):
            value = matrix.loc[variable, lead]
            if pd.isna(value):
                continue
            color = "white" if value >= vmax * 0.58 else "#111111"
            ax.text(
                col_idx,
                row_idx,
                f"{float(value):.1f}",
                ha="center",
                va="center",
                fontsize=value_fontsize,
                color=color,
            )

    bar_colors = ["#2C7FB8" if value > 0.05 else "#D7DEE8" for value in variable_means]
    bar_ax.barh(range(n_variables), variable_means.to_numpy(), height=0.58, color=bar_colors)
    for row_idx, value in enumerate(variable_means):
        if pd.isna(value):
            continue
        bar_ax.text(
            float(value) + vmax * 0.025,
            row_idx,
            f"{float(value):.1f}",
            ha="left",
            va="center",
            fontsize=mean_fontsize,
        )
    bar_ax.set_xlim(0, max(vmax * 0.62, float(variable_means.max()) * 1.25))
    bar_ax.set_ylim(n_variables - 0.5, -0.5)
    bar_ax.set_title("Mean", fontsize=subtitle_fontsize, pad=3)
    bar_ax.set_yticks([])
    bar_ax.tick_params(axis="both", which="both", left=False, right=False, bottom=False, labelleft=False, labelbottom=False)
    for spine in bar_ax.spines.values():
        spine.set_visible(False)

    ax.text(
        0.5,
        title_y,
        "Oracle gain over equal weighting",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=title_fontsize,
        fontweight="semibold",
        clip_on=False,
    )
    ax.text(
        0.5,
        subtitle_y,
        "Potential = relative WRMSE reduction of optimal weighting",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=subtitle_fontsize,
        clip_on=False,
    )


def plot_oracle_potential(cfg: FigureInputs) -> None:
    mean_scores, matrix, variable_means, vmax = compute_oracle_potential(cfg)

    fig = plt.figure(figsize=(6.6, 3.35))
    ax = fig.add_axes([0.105, 0.215, 0.675, 0.625])
    bar_ax = fig.add_axes([0.805, 0.215, 0.105, 0.625])
    cax = fig.add_axes([0.245, 0.080, 0.360, 0.030])
    _draw_oracle_potential_panel(fig, ax, bar_ax, cax, matrix, variable_means, vmax, cfg)

    out_base = cfg.output_dir / "fig_intro_oracle_gain_equal_vs_optimal_2025"
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    mean_scores.to_csv(cfg.output_dir / "oracle_gain_equal_vs_optimal_2025.csv", index=False)
    plt.close(fig)


def plot_case_oracle_combined(data_loader, cfg: FigureInputs) -> None:
    data = data_loader()
    case_variables = [variable for variable in cfg.variables if variable != "q_850"]
    if not case_variables:
        raise ValueError("The variable-case panel needs at least one non-Q850 variable.")
    case_cfg = replace(cfg, variables=case_variables)

    scores, winners, case_summary, chosen_init = compute_variable_case(data, case_cfg)
    mean_scores, matrix, variable_means, vmax = compute_oracle_potential(cfg)

    fig = plt.figure(figsize=(8.15, 2.78))
    case_ax = fig.add_axes([0.055, 0.250, 0.390, 0.610])
    case_cax = fig.add_axes([0.160, 0.088, 0.195, 0.030])
    oracle_ax = fig.add_axes([0.525, 0.250, 0.325, 0.610])
    oracle_bar_ax = fig.add_axes([0.875, 0.250, 0.060, 0.610])
    oracle_cax = fig.add_axes([0.598, 0.088, 0.215, 0.030])

    _draw_variable_case_panel(
        fig,
        case_ax,
        case_cax,
        scores,
        chosen_init,
        case_cfg,
        title_fontsize=8.7,
        subtitle_fontsize=7.2,
        ytick_fontsize=7.6,
        xtick_fontsize=7.2,
        value_fontsize=6.8,
        badge_fontsize=6.0,
        cbar_label_fontsize=7.2,
        cbar_tick_fontsize=6.8,
        title_y=1.135,
        subtitle_y=1.065,
    )
    _draw_oracle_potential_panel(
        fig,
        oracle_ax,
        oracle_bar_ax,
        oracle_cax,
        matrix,
        variable_means,
        vmax,
        cfg,
        title_fontsize=8.7,
        subtitle_fontsize=7.2,
        ytick_fontsize=7.6,
        xtick_fontsize=6.9,
        value_fontsize=6.5,
        mean_fontsize=6.7,
        cbar_label_fontsize=7.2,
        cbar_tick_fontsize=6.8,
        title_y=1.135,
        subtitle_y=1.065,
    )

    fig.text(0.250, -0.070, "(c)", ha="center", va="center", fontsize=7.7)
    fig.text(0.703, -0.070, "(d)", ha="center", va="center", fontsize=7.7)

    case_token = "_".join(_filename_variable_token(v) for v in case_cfg.variables)
    oracle_token = "_".join(_filename_variable_token(v) for v in cfg.variables)
    out_base = (
        cfg.output_dir
        / f"fig_intro_case_oracle_combined_{case_token}_{oracle_token}_{chosen_init}"
    )
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    scores.to_csv(cfg.output_dir / f"variable_case_model_scores_{chosen_init}.csv", index=False)
    winners.to_csv(cfg.output_dir / f"variable_case_best_models_{chosen_init}.csv", index=False)
    case_summary.to_csv(cfg.output_dir / "variable_case_selection_summary.csv", index=False)
    mean_scores.to_csv(cfg.output_dir / "oracle_gain_equal_vs_optimal_2025.csv", index=False)
    plt.close(fig)


def plot_intro_combined(data_loader, cfg: FigureInputs) -> None:
    summary, _ = compute_best_frequency_by_lead(data_loader(), cfg)
    best_init = load_or_compute_best_by_init_day(data_loader, cfg)
    panel_fontsize = 7.6
    legend_fontsize = 7.1
    calendar_inner_fontsize = 6.4
    calendar_model_fontsize = 4.5

    fig = plt.figure(figsize=(8.7, 3.65))
    lead_ax = fig.add_axes([0.055, 0.175, 0.470, 0.665])
    cal_ax = fig.add_axes([0.565, 0.175, 0.390, 0.665])

    _draw_lead_frequency_panel(
        lead_ax,
        summary,
        cfg,
        variable_fontsize=panel_fontsize,
        tick_fontsize=panel_fontsize,
        label_fontsize=panel_fontsize,
        lead_spacing=0.50,
        group_width=0.30,
    )
    _draw_daily_calendar_panel(
        cal_ax,
        best_init,
        cfg,
        month_fontsize=panel_fontsize,
        weekday_fontsize=calendar_inner_fontsize,
        day_fontsize=calendar_inner_fontsize,
        model_fontsize=calendar_model_fontsize,
        x_gap=1.10,
        y_gap=0.95,
        show_year=False,
    )

    fig.text(
        0.485,
        0.990,
        "Best-model frequency distribution and selected-month best-model calendars in 2025",
        ha="center",
        va="top",
        fontsize=8.6,
        fontweight="semibold",
    )
    fig.legend(
        handles=_model_legend_handles(cfg),
        loc="upper center",
        bbox_to_anchor=(0.500, 0.945),
        ncol=min(len(cfg.models), 7),
        frameon=False,
        fontsize=legend_fontsize,
        handlelength=1.2,
        columnspacing=0.8,
    )
    fig.text(0.315, 0.035, "(a)", ha="center", va="center", fontsize=panel_fontsize)
    fig.text(0.738, 0.035, "(b)", ha="center", va="center", fontsize=panel_fontsize)

    filename_variables = [_filename_variable_token(variable) for variable in cfg.variables]
    out_base = (
        cfg.output_dir
        / f"fig_intro_motivation_combined_{'_'.join(filename_variables)}_{_init_month_token(cfg)}"
    )
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main() -> None:
    cfg = parse_args()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = get_cache_path(cfg)

    data: pd.DataFrame | None = None

    def get_data() -> pd.DataFrame:
        nonlocal data
        if data is not None:
            return data
        if cfg.resume_cache:
            print(f"loading compact metric cache from {cache_path}...")
            data = load_cached_metrics(cfg, cache_path)
            if data is not None:
                print(f"loaded {len(data):,} cached rows")

        if data is None:
            if cfg.individual_csv is not None:
                print(f"loading compact metric rows from {cfg.individual_csv}...")
            else:
                print("loading compact metric rows from raw by-init CSVs...")
            data = load_metrics(cfg)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            data.to_csv(cache_path, index=False)
            print(f"loaded {len(data):,} rows")
            print(f"saved compact metric cache to {cache_path}")
        return data

    selected_plots = set(cfg.plots)
    if "all" in selected_plots:
        selected_plots = {"lead_frequency", "init_calendar", "valid_calendar"}

    if "lead_frequency" in selected_plots:
        print("plotting best-model frequency by lead...")
        plot_best_frequency_by_lead(get_data(), cfg)

    if "intro_combined" in selected_plots:
        print("plotting combined introduction motivation figure...")
        plot_intro_combined(get_data, cfg)

    if "variable_case" in selected_plots:
        print("plotting variable-wise case figure...")
        plot_variable_case(get_data(), cfg)

    if "oracle_potential" in selected_plots:
        print("plotting oracle potential figure...")
        plot_oracle_potential(cfg)

    if "case_oracle_combined" in selected_plots:
        print("plotting combined variable-case and oracle-potential figure...")
        plot_case_oracle_combined(get_data, cfg)

    month_name = calendar.month_name[cfg.month]
    lead_span = f"T+{min(cfg.lead_hours)}h--T+{max(cfg.lead_hours)}h"
    hour_text = "/".join(f"{h:02d}Z" for h in sorted(cfg.init_hours))
    init_months = _month_sequence(cfg.year, cfg.month, cfg.calendar_month_count)
    init_month_label = (
        f"{calendar.month_abbr[init_months[0][1]]} {init_months[0][0]}"
        if len(init_months) == 1
        else (
            f"{calendar.month_abbr[init_months[0][1]]}-"
            f"{calendar.month_abbr[init_months[-1][1]]} {init_months[-1][0]}"
        )
    )
    init_month_token = (
        f"{init_months[0][0]}{init_months[0][1]:02d}"
        if len(init_months) == 1
        else (
            f"{init_months[0][0]}{init_months[0][1]:02d}_"
            f"{init_months[-1][0]}{init_months[-1][1]:02d}"
        )
    )

    if "init_calendar" in selected_plots:
        print("plotting initialization calendar...")
        best_init = load_or_compute_best_by_init_day(get_data, cfg)
        _draw_daily_calendar(
            best_init,
            cfg,
            title=f"Best model by initialization date ({cfg.calendar_variable})",
            subtitle=(
                f"Ranked by Avg. {cfg.metric.upper()} over {hour_text} starts x {lead_span}"
            ),
            filename=f"fig_intro_calendar_by_init_{cfg.calendar_variable}_{init_month_token}",
        )

    if "valid_calendar" in selected_plots:
        print("plotting valid-time calendar...")
        best_valid = compute_best_by_valid_time(get_data(), cfg)
        _draw_calendar(
            best_valid,
            cfg,
            title=f"Best model by verified weather time ({cfg.calendar_variable})",
            subtitle=(
                f"{month_name} {cfg.year}; {hour_text} valid hours; top/bottom bands show "
                "00Z/12Z; score averages all selected forecasts verifying at each time"
            ),
            filename=f"fig_intro_calendar_by_valid_time_{cfg.calendar_variable}_{cfg.year}{cfg.month:02d}",
        )

    print(f"done. figures written to {cfg.output_dir}")


if __name__ == "__main__":
    main()
