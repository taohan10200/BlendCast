#!/usr/bin/env python3
"""Parse VL-GRPO training logs and produce appendix diagnostics."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


STEP_RE = re.compile(
    r"^(?P<time>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+ .*?"
    r"step=\s*(?P<step>\d+)/(?P<total_steps>\d+)\s+"
    r"loss=(?P<loss>[-+0-9.eE]+)\s+"
    r"R_total=(?P<r_total>[-+0-9.eE]+)±(?P<r_total_std>[-+0-9.eE]+)\s+"
    r"R_wrmse=(?P<r_wrmse>[-+0-9.eE]+)\s+"
    r"R_fmt=(?P<r_fmt>[-+0-9.eE]+)\s+"
    r"R_geo=(?P<r_geo>[-+0-9.eE]+)\s+"
    r"lead=(?P<lead_h>\d+)h\(w=(?P<lead_weight>[-+0-9.eE]+)\)\s+"
    r"gen_tok=(?P<gen_tok>\d+)\s+"
    r"t/step=(?P<t_step>[-+0-9.eE]+)s\s+"
    r"\[prompt=(?P<t_prompt>[-+0-9.eE]+)\s+"
    r"rollout=(?P<t_rollout>[-+0-9.eE]+)\s+"
    r"reward=(?P<t_reward>[-+0-9.eE]+)\s+"
    r"bwd=(?P<t_bwd>[-+0-9.eE]+)\]\s+"
    r"lr=(?P<lr>[-+0-9.eE]+)\s+"
    r"per-var:\s+(?P<per_var>.*)$"
)

KV_RE = re.compile(r"([A-Za-z0-9_]+)=([-+0-9.eE]+)")

VARIABLES = ["z500", "q850", "u850", "t850", "t2m", "u10", "v10", "msl"]


def parse_log(path: Path) -> tuple[pd.DataFrame, dict]:
    rows = []
    meta: dict[str, object] = {"log_path": str(path)}
    checkpoint_steps: list[int] = []

    for line in path.read_text(errors="replace").splitlines():
        if "Training records:" in line:
            m = re.search(r"Training records:\s*(\d+)", line)
            if m:
                meta["training_records"] = int(m.group(1))
        if "Starting MV-GRPO" in line:
            m = re.search(r"Starting MV-GRPO:\s*(\d+) steps\s+G=(\d+)\s+β=([0-9.eE+-]+)\s+world_size=(\d+)", line)
            if m:
                meta.update(
                    {
                        "planned_steps": int(m.group(1)),
                        "group_size": int(m.group(2)),
                        "beta": float(m.group(3)),
                        "world_size": int(m.group(4)),
                    }
                )
        if "trainable params" in line:
            m = re.search(r"Full-param RL:\s*(\d+)\s*/\s*(\d+) trainable params \(([^)]+)\)", line)
            if m:
                meta.update(
                    {
                        "trainable_params": int(m.group(1)),
                        "total_params": int(m.group(2)),
                        "trainable_fraction": m.group(3),
                    }
                )
        if "Saved checkpoint:" in line:
            m = re.search(r"checkpoint-(\d+)", line)
            if m:
                checkpoint_steps.append(int(m.group(1)))

        match = STEP_RE.match(line)
        if not match:
            continue

        row = match.groupdict()
        per_var = {k: float(v) for k, v in KV_RE.findall(row.pop("per_var"))}
        for key in [
            "step",
            "total_steps",
            "lead_h",
            "gen_tok",
        ]:
            row[key] = int(row[key])
        for key in [
            "loss",
            "r_total",
            "r_total_std",
            "r_wrmse",
            "r_fmt",
            "r_geo",
            "lead_weight",
            "t_step",
            "t_prompt",
            "t_rollout",
            "t_reward",
            "t_bwd",
            "lr",
        ]:
            row[key] = float(row[key])
        row["time"] = pd.to_datetime(row["time"])
        for var in VARIABLES:
            row[f"r_{var}"] = per_var.get(var, np.nan)
        rows.append(row)

    df = pd.DataFrame(rows).sort_values("step").reset_index(drop=True)
    meta["checkpoint_steps"] = checkpoint_steps
    if not df.empty:
        meta["observed_steps"] = int(df["step"].max())
        meta["first_time"] = df["time"].min().isoformat()
        meta["last_time"] = df["time"].max().isoformat()
        meta["wallclock_hours"] = float((df["time"].max() - df["time"].min()).total_seconds() / 3600.0)
        meta["mean_step_seconds"] = float(df["t_step"].mean())
    return df, meta


def add_rolling(df: pd.DataFrame, window: int) -> pd.DataFrame:
    df = df.copy()
    metric_cols = [
        "loss",
        "r_total",
        "r_total_std",
        "r_wrmse",
        "r_fmt",
        "r_geo",
        "gen_tok",
        "t_step",
        "t_prompt",
        "t_rollout",
        "t_reward",
        "t_bwd",
    ] + [f"r_{var}" for var in VARIABLES]
    for col in metric_cols:
        df[f"{col}_ma{window}"] = df[col].rolling(window, min_periods=1).mean()
    return df


def style_axes(ax) -> None:
    ax.grid(True, axis="y", color="#DDDDDD", linewidth=0.6, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def savefig(fig: plt.Figure, out_base: Path) -> None:
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def plot_training_curves(df: pd.DataFrame, out_dir: Path, window: int) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.9), sharex=True)
    x = df["step"]

    ax = axes[0, 0]
    ax.plot(x, df["r_total"], color="#9E9E9E", linewidth=0.8, alpha=0.55, label="per step")
    ax.plot(x, df[f"r_total_ma{window}"], color="#1B6CA8", linewidth=1.8, label=f"{window}-step mean")
    ax.fill_between(
        x,
        df[f"r_total_ma{window}"] - df[f"r_total_std_ma{window}"],
        df[f"r_total_ma{window}"] + df[f"r_total_std_ma{window}"],
        color="#1B6CA8",
        alpha=0.14,
        linewidth=0,
    )
    ax.axhline(0, color="#333333", linewidth=0.7, linestyle="--")
    ax.set_title("Total reward", fontsize=9.5, fontweight="semibold")
    ax.set_ylabel("reward")
    ax.legend(frameon=False, fontsize=7)
    style_axes(ax)

    ax = axes[0, 1]
    ax.plot(x, df["r_wrmse"], color="#C9A227", linewidth=0.8, alpha=0.45)
    ax.plot(x, df[f"r_wrmse_ma{window}"], color="#C57B00", linewidth=1.8)
    ax.axhline(0, color="#333333", linewidth=0.7, linestyle="--")
    ax.set_title("WRMSE reward", fontsize=9.5, fontweight="semibold")
    style_axes(ax)

    ax = axes[1, 0]
    ax.plot(x, df["loss"], color="#5E3C99", linewidth=0.8, alpha=0.55)
    ax.plot(x, df[f"loss_ma{window}"], color="#5E3C99", linewidth=1.8)
    ax.axhline(0, color="#333333", linewidth=0.7, linestyle="--")
    ax.set_title("Policy loss", fontsize=9.5, fontweight="semibold")
    ax.set_xlabel("GRPO step")
    ax.set_ylabel("loss")
    style_axes(ax)

    ax = axes[1, 1]
    ax.plot(x, df["r_total_std"], color="#777777", linewidth=0.8, alpha=0.5)
    ax.plot(x, df[f"r_total_std_ma{window}"], color="#2A9D8F", linewidth=1.8)
    ax.set_title("Within-group reward std", fontsize=9.5, fontweight="semibold")
    ax.set_xlabel("GRPO step")
    style_axes(ax)

    fig.suptitle("MV-GRPO training dynamics", fontsize=11, fontweight="semibold", y=0.99)
    fig.tight_layout()
    savefig(fig, out_dir / "appendix_grpo_training_dynamics")


def plot_timing(df: pd.DataFrame, out_dir: Path, window: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.85))
    x = df["step"]
    ax = axes[0]
    parts = [
        ("prompt", "t_prompt", "#B7C9E2"),
        ("rollout", "t_rollout", "#5B8DB8"),
        ("reward", "t_reward", "#E9C46A"),
        ("backward", "t_bwd", "#E76F51"),
    ]
    bottom = np.zeros(len(df))
    for label, col, color in parts:
        vals = df[f"{col}_ma{window}"].to_numpy()
        ax.fill_between(x, bottom, bottom + vals, label=label, color=color, alpha=0.85, linewidth=0)
        bottom += vals
    ax.plot(x, df[f"t_step_ma{window}"], color="#222222", linewidth=1.0, label="logged total")
    ax.set_title("Step-time decomposition", fontsize=9.5, fontweight="semibold")
    ax.set_xlabel("GRPO step")
    ax.set_ylabel("seconds")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    style_axes(ax)

    ax = axes[1]
    ax.plot(x, df["gen_tok"], color="#A0A0A0", linewidth=0.8, alpha=0.55)
    ax.plot(x, df[f"gen_tok_ma{window}"], color="#3A7CA5", linewidth=1.8)
    ax.set_title("Generated tokens", fontsize=9.5, fontweight="semibold")
    ax.set_xlabel("GRPO step")
    ax.set_ylabel("tokens")
    style_axes(ax)

    fig.tight_layout()
    savefig(fig, out_dir / "appendix_grpo_timing_tokens")


def plot_variable_rewards(df: pd.DataFrame, out_dir: Path, window: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.25))
    x = df["step"]
    ax = axes[0]
    colors = plt.cm.tab10(np.linspace(0, 1, len(VARIABLES)))
    for var, color in zip(VARIABLES, colors):
        ax.plot(x, df[f"r_{var}_ma{window}"], label=var.upper(), color=color, linewidth=1.15)
    ax.axhline(0, color="#333333", linewidth=0.7, linestyle="--")
    ax.set_title("Per-variable reward, rolling mean", fontsize=9.5, fontweight="semibold")
    ax.set_xlabel("GRPO step")
    ax.set_ylabel("reward")
    ax.legend(frameon=False, fontsize=6.6, ncol=2)
    style_axes(ax)

    ax = axes[1]
    lead_counts = df["lead_h"].value_counts().sort_index()
    ax.bar([str(int(v)) for v in lead_counts.index], lead_counts.values, color="#6C8EBF", width=0.7)
    ax.set_title("Lead-time coverage in this log", fontsize=9.5, fontweight="semibold")
    ax.set_xlabel("lead time (h)")
    ax.set_ylabel("steps")
    ax.tick_params(axis="x", labelrotation=35, labelsize=8)
    style_axes(ax)

    fig.tight_layout()
    savefig(fig, out_dir / "appendix_grpo_variable_rewards")


def write_summary(df: pd.DataFrame, meta: dict, out_dir: Path, window: int) -> None:
    last_window = df.tail(window) if len(df) >= window else df
    variable_means = {
        var: float(df[f"r_{var}"].mean())
        for var in VARIABLES
    }
    summary = {
        **meta,
        "steps_parsed": int(len(df)),
        "final_step": int(df["step"].iloc[-1]),
        "mean_total_reward": float(df["r_total"].mean()),
        "last_window_total_reward": float(last_window["r_total"].mean()),
        "mean_wrmse_reward": float(df["r_wrmse"].mean()),
        "last_window_wrmse_reward": float(last_window["r_wrmse"].mean()),
        "mean_reward_std": float(df["r_total_std"].mean()),
        "last_window_reward_std": float(last_window["r_total_std"].mean()),
        "mean_gen_tok": float(df["gen_tok"].mean()),
        "mean_step_seconds": float(df["t_step"].mean()),
        "mean_rollout_seconds": float(df["t_rollout"].mean()),
        "mean_backward_seconds": float(df["t_bwd"].mean()),
        "mean_reward_seconds": float(df["t_reward"].mean()),
        "variable_reward_mean": variable_means,
        "lead_counts": {str(k): int(v) for k, v in df["lead_h"].value_counts().sort_index().items()},
    }
    (out_dir / "appendix_grpo_training_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, default=Path("./logs/vl_grpo_20260506_034602.log"))
    parser.add_argument("--output-dir", type=Path, default=Path("./manuscript/figures"))
    parser.add_argument("--window", type=int, default=10)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    df, meta = parse_log(args.log)
    if df.empty:
        raise ValueError(f"No GRPO step records parsed from {args.log}")
    df = add_rolling(df, args.window)
    df.to_csv(args.output_dir / "appendix_grpo_training_metrics.csv", index=False)
    write_summary(df, meta, args.output_dir, args.window)
    plot_training_curves(df, args.output_dir, args.window)
    plot_timing(df, args.output_dir, args.window)
    plot_variable_rewards(df, args.output_dir, args.window)
    print(f"parsed {len(df)} steps from {args.log}")
    print(f"figures written to {args.output_dir}")


if __name__ == "__main__":
    main()
