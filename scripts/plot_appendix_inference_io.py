#!/usr/bin/env python3
"""Create appendix visualizations for inference inputs and raw model outputs."""

from __future__ import annotations

import json
import re
import textwrap
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
INPUT_JSONL = ROOT / "data" / "sft_real_forecasts_vl_qwen3.5-397b-jan.jsonl"
RAW_ROOT = ROOT / "results" / "raw_outputs"
OUT_DIR = ROOT / "manuscript" / "figures"
DEFAULT_CASES = [
    ("2025010800", 192),
    ("2025011212", 144),
    ("2025011800", 120),
]

VARIABLES = ["z500", "q850", "u850", "t850", "t2m", "u10", "v10", "msl"]
MODELS = ["pangu", "stormer", "fengwu", "fuxi", "graphcast", "aurora", "aifs"]
IMAGE_COLUMNS = [
    ("emean", "Ens. mean"),
    ("spread", "Spread"),
    ("pangu_anom", "Pangu"),
    ("stormer_anom", "Stormer"),
    ("fengwu_anom", "FengWu"),
    ("fuxi_anom", "FuXi"),
    ("graphcast_anom", "GraphCast"),
    ("aurora_anom", "Aurora"),
    ("aifs_anom", "AIFS"),
]
ALIASES = {
    "pangu": "pangu",
    "stormer": "stormer",
    "feng": "fengwu",
    "fengwu": "fengwu",
    "fux": "fuxi",
    "fuxi": "fuxi",
    "graph": "graphcast",
    "grapher": "graphcast",
    "graphcast": "graphcast",
    "aurora": "aurora",
    "aifs": "aifs",
}
MODEL_REGISTRY = {
    "agentcast_grpo": ("BlendCast-SFT+GRPO", RAW_ROOT / "agentcast_grpo"),
    "ckpt3400": ("BlendCast", RAW_ROOT / "ckpt3400"),
    "kimi-k2.5": ("Kimi-K2.5", RAW_ROOT / "kimi-k2.5"),
    "qwen3.5-397b": ("Qwen3.5-397B", RAW_ROOT / "qwen3.5-397b"),
    "intern-s1-pro": ("InternVL-S1-Pro", RAW_ROOT / "intern-s1-pro"),
}
DEFAULT_COMPARISONS = [
    "grpo_vs_blendcast:agentcast_grpo,ckpt3400",
    "grpo_vs_external:agentcast_grpo,kimi-k2.5,qwen3.5-397b,intern-s1-pro",
]
TEXT_REPLACEMENTS = {
    "\u2013": "--",
    "\u2014": "--",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2264": "<=",
    "\u2265": ">=",
    "\u2192": "->",
    "\u00d7": "x",
    "\u00b2": "2",
    "\u00b0": "deg",
    "\u26a0": "WARNING",
}


def parse_case(value: str) -> tuple[str, int]:
    value = value.strip()
    sep = ":" if ":" in value else ","
    if sep not in value:
        raise argparse.ArgumentTypeError("case must be INIT:LEAD, e.g. 2025010800:192")
    init_time, lead = value.split(sep, 1)
    init_time = init_time.strip()
    if not re.fullmatch(r"\d{10}", init_time):
        raise argparse.ArgumentTypeError(f"invalid init time: {init_time}")
    try:
        lead_h = int(lead)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid lead hour: {lead}") from exc
    return init_time, lead_h


def parse_comparison(value: str) -> tuple[str, list[str]]:
    value = value.strip()
    if ":" in value:
        name, model_part = value.split(":", 1)
    else:
        model_part = value
        name = model_part
    model_keys = [x.strip() for x in model_part.split(",") if x.strip()]
    if not model_keys:
        raise argparse.ArgumentTypeError("comparison must include at least one model key")
    unknown = [x for x in model_keys if x not in MODEL_REGISTRY]
    if unknown:
        valid = ", ".join(MODEL_REGISTRY)
        raise argparse.ArgumentTypeError(f"unknown model key(s): {unknown}; valid keys: {valid}")
    return slug(name), model_keys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create appendix visualizations for inference inputs and raw model outputs."
    )
    parser.add_argument(
        "--case",
        dest="cases",
        action="append",
        type=parse_case,
        help="Case to plot as INIT:LEAD, e.g. 2025010800:192. Can be repeated.",
    )
    parser.add_argument(
        "--comparison",
        dest="comparisons",
        action="append",
        type=parse_comparison,
        help=(
            "Comparison as NAME:model_key,model_key. Can be repeated. "
            f"Known model keys: {', '.join(MODEL_REGISTRY)}"
        ),
    )
    parser.add_argument(
        "--input-jsonl",
        type=Path,
        default=INPUT_JSONL,
        help="Input SFT/VLM JSONL containing prompts and image paths.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=OUT_DIR,
        help="Directory for generated appendix artifacts.",
    )
    parser.add_argument(
        "--skip-image-grid",
        action="store_true",
        help="Skip plotting the visual-input grid; useful when only adding model comparisons.",
    )
    parser.add_argument(
        "--full-raw-panels",
        action="store_true",
        help="Also generate the older complete-raw-output panels. These are large and not used by default.",
    )
    return parser.parse_args()


def load_input_sample(input_jsonl: Path, case_id: str, lead_h: int) -> dict:
    with input_jsonl.open() as f:
        for line in f:
            obj = json.loads(line)
            meta = obj.get("meta", {})
            if meta.get("init_time") == case_id and int(meta.get("lead_h", -1)) == lead_h:
                return obj
    raise RuntimeError(f"No input sample found for {case_id} lead {lead_h} in {input_jsonl}")


def safe_text(text: str) -> str:
    for old, new in TEXT_REPLACEMENTS.items():
        text = text.replace(old, new)
    return text.encode("ascii", "replace").decode("ascii")


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def system_prompt(sample: dict) -> str:
    return next(m["content"] for m in sample["messages"] if m["role"] == "system")


def diagnostic_prompt(sample: dict) -> str:
    user = next(m for m in sample["messages"] if m["role"] == "user")
    text_items = [x["text"] for x in user["content"] if x.get("type") == "text"]
    return text_items[-1]


def select_raw_output(path: Path, lead_h: int) -> dict:
    with path.open() as f:
        records = json.load(f)
    matches = [r for r in records if int(r.get("lead_h", -1)) == lead_h]
    if not matches:
        raise RuntimeError(f"No lead {lead_h} output found in {path}")
    for record in matches:
        if "per_var_weights" in record.get("raw_text", ""):
            return record
    return matches[0]


def iter_json_objects(text: str):
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text[match.start() :])
        except json.JSONDecodeError:
            continue
        yield obj


def extract_weights(raw_text: str) -> dict[str, dict[str, float]]:
    for obj in iter_json_objects(raw_text):
        if not isinstance(obj, dict):
            continue
        candidates = [obj, obj.get("arguments")]
        function = obj.get("function")
        if isinstance(function, dict):
            candidates.append(function.get("arguments"))
        for candidate in candidates:
            if isinstance(candidate, str):
                try:
                    candidate = json.loads(candidate)
                except json.JSONDecodeError:
                    continue
            if isinstance(candidate, dict) and isinstance(candidate.get("per_var_weights"), dict):
                return candidate["per_var_weights"]
    return {}


def canonicalize_weights(weights: dict[str, dict[str, float]]) -> tuple[np.ndarray, list[float]]:
    matrix = np.zeros((len(VARIABLES), len(MODELS)), dtype=float)
    row_sums: list[float] = []
    for i, var in enumerate(VARIABLES):
        row = weights.get(var, {})
        total = 0.0
        if isinstance(row, dict):
            for name, value in row.items():
                key = ALIASES.get(str(name).lower())
                if key is None:
                    continue
                try:
                    val = float(value)
                except (TypeError, ValueError):
                    continue
                matrix[i, MODELS.index(key)] += val
                total += val
        row_sums.append(total)
    return matrix, row_sums


def short_reasoning(raw_text: str, words: int = 42) -> str:
    text = re.sub(r"<tool_call>.*?</tool_call>", "", raw_text, flags=re.S)
    text = re.sub(r"</?think>", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        text = "No free-form rationale emitted; the model returned only a structured tool call."
    parts = text.split()
    if len(parts) > words:
        text = " ".join(parts[:words]) + " ..."
    return text


def extract_prompt_excerpt(sample: dict) -> str:
    prompt = diagnostic_prompt(sample)
    keep = []
    for line in prompt.splitlines():
        stripped = line.strip()
        if (
            stripped.startswith("Init time:")
            or stripped.startswith("Lead time:")
            or stripped.startswith("Valid time:")
            or stripped.startswith("Models:")
            or stripped.startswith("Target vars:")
            or stripped.startswith("High-spread variables:")
            or stripped.startswith("Low-spread variables:")
        ):
            keep.append(stripped)
    return "\n".join(keep)


def get_image_paths(sample: dict) -> dict[str, Path]:
    paths = {}
    for key, rel in sample["image_paths"].items():
        paths[key] = ROOT / rel
    return paths


def add_wrapped_text(ax, title: str, body: str, width: int, fontsize: int = 8):
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=4)
    lines = []
    for para in body.splitlines():
        if not para.strip():
            lines.append("")
        else:
            lines.append(textwrap.fill(para, width=width))
    ax.text(
        0,
        1,
        "\n".join(lines),
        va="top",
        ha="left",
        fontsize=fontsize,
        family="DejaVu Sans Mono",
        linespacing=1.25,
    )


def plot_heatmap(ax, title: str, matrix: np.ndarray, row_sums: list[float], compact: bool = False):
    im = ax.imshow(matrix, vmin=0, vmax=0.6, cmap="YlGnBu", aspect="auto")
    valid = sum(abs(total - 1.0) <= 0.03 for total in row_sums)
    title_size = 7.0 if compact else 9.5
    xtick_size = 5.0 if compact else 7
    ytick_size = 6.0 if compact else 8
    value_size = 4.0 if compact else 5.5
    value_threshold = 0.12 if compact else 0.08
    ax.set_title(f"{title}\nvalid row sums: {valid}/8", fontsize=title_size, fontweight="bold")
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels(MODELS, rotation=45, ha="right", fontsize=xtick_size)
    ax.set_yticks(range(len(VARIABLES)))
    ax.set_yticklabels(VARIABLES, fontsize=ytick_size)
    ax.tick_params(length=0)
    for i in range(len(VARIABLES)):
        for j in range(len(MODELS)):
            val = matrix[i, j]
            if val >= value_threshold:
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=value_size)
    return im


def top_member_summary(matrix: np.ndarray) -> str:
    parts = []
    for var, row in zip(VARIABLES, matrix):
        if float(row.sum()) <= 0:
            parts.append(f"{var}: none")
            continue
        idx = int(np.argmax(row))
        parts.append(f"{var}: {MODELS[idx]} {row[idx]:.2f}")
    return "; ".join(parts)


def row_sum_summary(row_sums: list[float]) -> str:
    valid = sum(abs(total - 1.0) <= 0.03 for total in row_sums)
    parsed = sum(total > 0 for total in row_sums)
    if row_sums:
        return (
            f"parsed rows: {parsed}/8; valid sums: {valid}/8; "
            f"sum range: {min(row_sums):.2f}-{max(row_sums):.2f}"
        )
    return "parsed rows: 0/8; valid sums: 0/8"


def draw_decision_summary(ax, title: str, data: dict, words: int):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel = FancyBboxPatch(
        (0.0, 0.0),
        1.0,
        1.0,
        boxstyle="round,pad=0.010,rounding_size=0.012",
        linewidth=0.7,
        edgecolor="#8A8A8A",
        facecolor="#FBFBFB",
        transform=ax.transAxes,
        clip_on=False,
    )
    ax.add_patch(panel)
    ax.add_patch(
        plt.Rectangle(
            (0.0, 0.92),
            1.0,
            0.08,
            transform=ax.transAxes,
            color="#EAEFF7",
            ec="none",
            clip_on=False,
        )
    )
    body = "\n\n".join(
        [
            row_sum_summary(data["sums"]),
            "top member by variable:\n" + top_member_summary(data["matrix"]),
            "rationale excerpt:\n" + short_reasoning(data["raw_text"], words=words),
        ]
    )
    lines = wrapped_lines(body, width=37)
    ax.text(
        0.03,
        0.972,
        title,
        va="top",
        ha="left",
        fontsize=9.0,
        fontweight="bold",
        transform=ax.transAxes,
    )
    ax.text(
        0.03,
        0.885,
        "\n".join(lines),
        va="top",
        ha="left",
        fontsize=6.5,
        family="DejaVu Sans Mono",
        linespacing=1.08,
        transform=ax.transAxes,
    )


def truncated_wrapped_text(text: str, width: int, max_lines: int) -> str:
    lines = wrapped_lines(text, width=width)
    if len(lines) > max_lines:
        lines = lines[: max_lines - 1] + ["..."]
    return "\n".join(lines)


def output_sample_body(data: dict, words: int, include_top_members: bool = True) -> str:
    parts = [row_sum_summary(data["sums"])]
    if include_top_members:
        parts.append("top member choices:\n" + top_member_summary(data["matrix"]))
    parts.append("model reasoning:\n" + short_reasoning(data["raw_text"], words=words))
    return "\n\n".join(parts)


def draw_output_sample_card(
    ax,
    title: str,
    data: dict,
    *,
    width: int,
    max_lines: int,
    words: int,
    fontsize: float,
    title_size: float,
    include_top_members: bool = True,
):
    body = output_sample_body(data, words=words, include_top_members=include_top_members)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel = FancyBboxPatch(
        (0.0, 0.0),
        1.0,
        1.0,
        boxstyle="round,pad=0.010,rounding_size=0.012",
        linewidth=0.7,
        edgecolor="#8A8A8A",
        facecolor="#FBFBFB",
        transform=ax.transAxes,
        clip_on=False,
    )
    ax.add_patch(panel)
    ax.add_patch(
        plt.Rectangle(
            (0.0, 0.91),
            1.0,
            0.09,
            transform=ax.transAxes,
            color="#EAEFF7",
            ec="none",
            clip_on=False,
        )
    )
    ax.text(
        0.025,
        0.972,
        title,
        va="top",
        ha="left",
        fontsize=title_size,
        fontweight="bold",
        transform=ax.transAxes,
    )
    ax.text(
        0.025,
        0.875,
        truncated_wrapped_text(body, width=width, max_lines=max_lines),
        va="top",
        ha="left",
        fontsize=fontsize,
        family="DejaVu Sans Mono",
        linespacing=1.08,
        transform=ax.transAxes,
    )


def resolve_raw_models(model_keys: list[str], case_id: str) -> dict[str, Path]:
    raw_models = {}
    for key in model_keys:
        label, raw_dir = MODEL_REGISTRY[key]
        raw_models[label] = raw_dir / f"{case_id}.json"
    return raw_models


def load_output_data(raw_models: dict[str, Path], lead_h: int) -> dict[str, dict]:
    raw_records = {name: select_raw_output(path, lead_h) for name, path in raw_models.items()}
    output_data = {}
    for name, record in raw_records.items():
        weights = extract_weights(record.get("raw_text", ""))
        matrix, row_sums = canonicalize_weights(weights)
        output_data[name] = {
            "matrix": matrix,
            "sums": row_sums,
            "reason": short_reasoning(record.get("raw_text", "")),
            "raw_text": record.get("raw_text", ""),
        }
    return output_data


def write_text_artifacts(
    sample: dict,
    output_data: dict[str, dict],
    out_dir: Path,
    case_id: str,
    lead_h: int,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts = [
        (
            out_dir / f"appendix_io_system_prompt_{case_id}_{lead_h:03d}.txt",
            system_prompt(sample),
        ),
        (
            out_dir / f"appendix_io_diagnostic_input_{case_id}_{lead_h:03d}.txt",
            diagnostic_prompt(sample),
        ),
    ]
    for name, data in output_data.items():
        artifacts.append(
            (
                out_dir / f"appendix_io_raw_output_{slug(name)}_{case_id}_{lead_h:03d}.txt",
                data["raw_text"],
            )
        )

    paths = []
    for path, text in artifacts:
        path.write_text(safe_text(text).rstrip() + "\n")
        paths.append(path)
    return paths


def plot_image_grid(sample: dict, out_dir: Path, case_id: str, lead_h: int) -> list[Path]:
    image_paths = get_image_paths(sample)
    fig, axes = plt.subplots(
        len(VARIABLES),
        len(IMAGE_COLUMNS),
        figsize=(18.2, 14.8),
        dpi=220,
        constrained_layout=False,
    )
    fig.suptitle(
        f"All visual inputs for init {case_id}, lead +{lead_h} h",
        fontsize=17,
        fontweight="bold",
        y=0.995,
    )

    shown = 0
    for row, var in enumerate(VARIABLES):
        for col, (suffix, title) in enumerate(IMAGE_COLUMNS):
            ax = axes[row, col]
            key = f"{var}/{suffix}"
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title(title, fontsize=8.2, pad=3)
            if col == 0:
                ax.text(
                    -0.08,
                    0.5,
                    var.upper(),
                    transform=ax.transAxes,
                    rotation=90,
                    va="center",
                    ha="right",
                    fontsize=9,
                    fontweight="bold",
                )
            path = image_paths.get(key)
            if path is None:
                ax.set_facecolor("#F4F4F4")
                ax.text(
                    0.5,
                    0.5,
                    "not\navailable",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="dimgray",
                )
                continue
            img = Image.open(path)
            ax.imshow(img)
            shown += 1

    fig.text(
        0.01,
        0.012,
        f"{shown} panels are displayed: ensemble mean, ensemble spread, and anomaly maps "
        "for the seven decision members. Auxiliary NeuralGCM-only paths in the raw JSONL "
        "entry are intentionally omitted.",
        fontsize=8.6,
        color="dimgray",
    )
    fig.subplots_adjust(left=0.045, right=0.995, top=0.965, bottom=0.04, wspace=0.03, hspace=0.12)

    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"appendix_io_image_grid_{case_id}_{lead_h:03d}.png"
    pdf = out_dir / f"appendix_io_image_grid_{case_id}_{lead_h:03d}.pdf"
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return [png, pdf]


def plot_weight_heatmaps(
    output_data: dict[str, dict],
    out_dir: Path,
    case_id: str,
    lead_h: int,
    comparison_slug: str,
) -> list[Path]:
    nrows = len(output_data)
    fig, axes = plt.subplots(nrows, 1, figsize=(7.0, 2.25 * nrows + 0.8), dpi=240)
    axes = np.atleast_1d(axes)
    fig.suptitle(
        f"Parsed per-variable weight distributions: init {case_id}, lead +{lead_h} h",
        fontsize=14.5,
        fontweight="bold",
        y=1.03,
    )
    last_im = None
    for ax, (name, data) in zip(axes, output_data.items()):
        last_im = plot_heatmap(ax, name, data["matrix"], data["sums"])

    if last_im is not None:
        cbar_ax = fig.add_axes([0.905, 0.13, 0.014, 0.72])
        cbar = fig.colorbar(last_im, cax=cbar_ax)
        cbar.set_label("canonicalized emitted weight", fontsize=8.5)
        cbar.ax.tick_params(labelsize=7)

    fig.text(
        0.02,
        -0.01,
        "Weights are parsed from raw tool calls, mapped to canonical member names "
        "(feng->fengwu, fux->fuxi, graph/grapher->graphcast), and displayed without "
        "post-hoc renormalization.",
        fontsize=8.6,
        color="dimgray",
    )
    fig.subplots_adjust(left=0.095, right=0.88, top=0.90, bottom=0.11, hspace=0.62)

    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"appendix_io_weight_heatmaps_{case_id}_{lead_h:03d}_{comparison_slug}.png"
    pdf = out_dir / f"appendix_io_weight_heatmaps_{case_id}_{lead_h:03d}_{comparison_slug}.pdf"
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return [png, pdf]


def plot_comparison_sheet(
    output_data: dict[str, dict],
    out_dir: Path,
    case_id: str,
    lead_h: int,
    comparison_slug: str,
) -> list[Path]:
    nrows = len(output_data)
    fig_h = 2.35 * nrows + 1.0
    fig = plt.figure(figsize=(7.2, fig_h), dpi=240)
    gs = fig.add_gridspec(
        nrows=nrows,
        ncols=2,
        width_ratios=[1.05, 1.75],
        hspace=0.38,
        wspace=0.20,
    )
    fig.suptitle(
        f"Decision comparison: init {case_id}, lead +{lead_h} h ({comparison_slug.replace('_', ' ')})",
        fontsize=13.2,
        fontweight="bold",
        y=0.985,
    )

    last_im = None
    excerpt_words = 42 if nrows >= 4 else 58
    for idx, (name, data) in enumerate(output_data.items()):
        text_ax = fig.add_subplot(gs[idx, 0])
        draw_decision_summary(text_ax, name, data, words=excerpt_words)
        heat_ax = fig.add_subplot(gs[idx, 1])
        last_im = plot_heatmap(heat_ax, "Emitted weights", data["matrix"], data["sums"])

    if last_im is not None:
        cbar_ax = fig.add_axes([0.905, 0.13, 0.014, 0.72])
        cbar = fig.colorbar(last_im, cax=cbar_ax)
        cbar.set_label("canonicalized emitted weight", fontsize=8.2)
        cbar.ax.tick_params(labelsize=7)

    fig.text(
        0.05,
        0.022,
        "Left: compact parse status, top member choices, and a rationale excerpt. "
        "Right: the emitted per-variable weights parsed from raw tool calls. "
        "Full raw outputs are written as text artifacts.",
        fontsize=7.8,
        color="dimgray",
    )
    fig.subplots_adjust(left=0.05, right=0.88, top=0.925, bottom=0.07)

    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"appendix_io_comparison_sheet_{case_id}_{lead_h:03d}_{comparison_slug}.png"
    pdf = out_dir / f"appendix_io_comparison_sheet_{case_id}_{lead_h:03d}_{comparison_slug}.pdf"
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return [png, pdf]


def plot_two_model_output_sample(
    output_data: dict[str, dict],
    out_dir: Path,
    case_id: str,
    lead_h: int,
    comparison_slug: str,
) -> list[Path]:
    fig = plt.figure(figsize=(7.25, 8.85), dpi=240)
    gs = fig.add_gridspec(
        nrows=2,
        ncols=2,
        width_ratios=[1.03, 1.30],
        hspace=0.30,
        wspace=0.18,
    )
    fig.suptitle(
        f"Output sample comparison: init {case_id}, lead +{lead_h} h",
        fontsize=13.2,
        fontweight="bold",
        y=0.986,
    )

    last_im = None
    for row, (name, data) in enumerate(output_data.items()):
        text_ax = fig.add_subplot(gs[row, 0])
        draw_output_sample_card(
            text_ax,
            name,
            data,
            width=39,
            max_lines=30,
            words=88,
            fontsize=6.15,
            title_size=8.8,
        )
        heat_ax = fig.add_subplot(gs[row, 1])
        last_im = plot_heatmap(
            heat_ax, "Parsed emitted weights", data["matrix"], data["sums"], compact=True
        )

    if last_im is not None:
        cbar_ax = fig.add_axes([0.905, 0.16, 0.014, 0.66])
        cbar = fig.colorbar(last_im, cax=cbar_ax)
        cbar.set_label("canonicalized emitted weight", fontsize=7.2)
        cbar.ax.tick_params(labelsize=6)

    fig.text(
        0.035,
        0.024,
        "Rows show model output samples: parse status, top member choices, reasoning excerpt, "
        "and emitted per-variable weights. Full raw outputs are saved as text artifacts.",
        fontsize=6.8,
        color="dimgray",
    )
    fig.subplots_adjust(left=0.045, right=0.88, top=0.925, bottom=0.075)

    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"appendix_io_output_sample_{case_id}_{lead_h:03d}_{comparison_slug}.png"
    pdf = out_dir / f"appendix_io_output_sample_{case_id}_{lead_h:03d}_{comparison_slug}.pdf"
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return [png, pdf]


def plot_external_output_sample(
    output_data: dict[str, dict],
    out_dir: Path,
    case_id: str,
    lead_h: int,
    comparison_slug: str,
) -> list[Path]:
    items = list(output_data.items())
    primary_name, primary_data = items[0]
    external_items = items[1:]

    fig = plt.figure(figsize=(7.25, 9.35), dpi=240)
    outer = fig.add_gridspec(nrows=2, ncols=1, height_ratios=[0.92, 1.42], hspace=0.24)
    top = outer[0].subgridspec(1, 2, width_ratios=[1.03, 1.30], wspace=0.18)
    bottom = outer[1].subgridspec(1, 3, wspace=0.18)
    fig.suptitle(
        f"Output sample comparison against external VLMs: init {case_id}, lead +{lead_h} h",
        fontsize=11.8,
        fontweight="bold",
        y=0.985,
    )

    text_ax = fig.add_subplot(top[0, 0])
    draw_output_sample_card(
        text_ax,
        primary_name,
        primary_data,
        width=39,
        max_lines=18,
        words=76,
        fontsize=5.95,
        title_size=8.6,
    )
    heat_ax = fig.add_subplot(top[0, 1])
    last_im = plot_heatmap(
        heat_ax,
        "BlendCast-SFT+GRPO emitted weights",
        primary_data["matrix"],
        primary_data["sums"],
        compact=True,
    )

    for col, (name, data) in enumerate(external_items):
        cell = bottom[col].subgridspec(2, 1, height_ratios=[1.55, 1.0], hspace=0.16)
        text_ax = fig.add_subplot(cell[0, 0])
        draw_output_sample_card(
            text_ax,
            name,
            data,
            width=24,
            max_lines=22,
            words=54,
            fontsize=4.95,
            title_size=6.9,
            include_top_members=False,
        )
        heat_ax = fig.add_subplot(cell[1, 0])
        last_im = plot_heatmap(heat_ax, "Weights", data["matrix"], data["sums"], compact=True)

    if last_im is not None:
        cbar_ax = fig.add_axes([0.905, 0.15, 0.014, 0.66])
        cbar = fig.colorbar(last_im, cax=cbar_ax)
        cbar.set_label("canonicalized emitted weight", fontsize=7.2)
        cbar.ax.tick_params(labelsize=6)

    fig.text(
        0.035,
        0.024,
        "Top: BlendCast-SFT+GRPO output sample. Bottom: external VLM reasoning excerpts "
        "with their parsed weight decisions. Full raw outputs are saved as text artifacts.",
        fontsize=6.8,
        color="dimgray",
    )
    fig.subplots_adjust(left=0.045, right=0.88, top=0.925, bottom=0.075)

    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"appendix_io_output_sample_{case_id}_{lead_h:03d}_{comparison_slug}.png"
    pdf = out_dir / f"appendix_io_output_sample_{case_id}_{lead_h:03d}_{comparison_slug}.pdf"
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return [png, pdf]


def plot_output_sample(
    output_data: dict[str, dict],
    out_dir: Path,
    case_id: str,
    lead_h: int,
    comparison_slug: str,
) -> list[Path]:
    if len(output_data) == 2:
        return plot_two_model_output_sample(output_data, out_dir, case_id, lead_h, comparison_slug)
    if len(output_data) == 4:
        return plot_external_output_sample(output_data, out_dir, case_id, lead_h, comparison_slug)
    return plot_comparison_sheet(output_data, out_dir, case_id, lead_h, comparison_slug)


def wrapped_lines(text: str, width: int) -> list[str]:
    wrapper = textwrap.TextWrapper(
        width=width,
        break_long_words=True,
        break_on_hyphens=False,
        replace_whitespace=False,
        drop_whitespace=False,
    )
    lines: list[str] = []
    for raw_line in safe_text(text).splitlines():
        if not raw_line:
            lines.append("")
            continue
        lines.extend(wrapper.wrap(raw_line) or [""])
    return lines


def draw_text_panel(ax, title: str, raw_text: str, width: int = 42):
    lines = wrapped_lines(raw_text, width=width)
    body = "\n".join(lines)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel = FancyBboxPatch(
        (0.0, 0.0),
        1.0,
        1.0,
        boxstyle="round,pad=0.010,rounding_size=0.015",
        linewidth=0.7,
        edgecolor="#8A8A8A",
        facecolor="#FAFAFA",
        transform=ax.transAxes,
        clip_on=False,
    )
    ax.add_patch(panel)
    ax.add_patch(
        plt.Rectangle(
            (0.0, 0.965),
            1.0,
            0.035,
            transform=ax.transAxes,
            color="#EAEFF7",
            ec="none",
            clip_on=False,
        )
    )
    ax.text(
        0.015,
        0.990,
        title,
        va="top",
        ha="left",
        fontsize=19.0,
        fontweight="bold",
        transform=ax.transAxes,
    )
    ax.text(
        0.015,
        0.955,
        body,
        va="top",
        ha="left",
        fontsize=16.2,
        family="DejaVu Sans Mono",
        linespacing=1.04,
        transform=ax.transAxes,
    )


def plot_outputs_and_weights(
    output_data: dict[str, dict],
    out_dir: Path,
    case_id: str,
    lead_h: int,
    comparison_slug: str,
) -> list[Path]:
    ncols = len(output_data)
    fig = plt.figure(figsize=(7.35 * ncols, 35.0), dpi=220)
    gs = fig.add_gridspec(
        nrows=2,
        ncols=ncols,
        height_ratios=[8.5, 1.1],
        hspace=0.06,
        wspace=0.12,
    )
    fig.suptitle(
        f"Complete raw model outputs and parsed weights: init {case_id}, lead +{lead_h} h",
        fontsize=17,
        fontweight="bold",
        y=0.992,
    )

    last_im = None
    for idx, (name, data) in enumerate(output_data.items()):
        text_ax = fig.add_subplot(gs[0, idx])
        draw_text_panel(text_ax, name, data["raw_text"])
        heat_ax = fig.add_subplot(gs[1, idx])
        last_im = plot_heatmap(heat_ax, name, data["matrix"], data["sums"])

    if last_im is not None:
        cbar_ax = fig.add_axes([0.925, 0.055, 0.010, 0.145])
        cbar = fig.colorbar(last_im, cax=cbar_ax)
        cbar.set_label("canonicalized emitted weight", fontsize=8.5)
        cbar.ax.tick_params(labelsize=7)

    fig.text(
        0.02,
        0.012,
        "Top row: complete raw text returned by each model for the selected record, "
        "including reasoning and/or tool-call JSON. Bottom row: the corresponding "
        "per-variable weights parsed from those raw outputs, displayed without "
        "post-hoc renormalization.",
        fontsize=9,
        color="dimgray",
    )
    fig.subplots_adjust(left=0.028, right=0.912, top=0.965, bottom=0.045)

    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"appendix_io_outputs_weights_{case_id}_{lead_h:03d}_{comparison_slug}.png"
    pdf = out_dir / f"appendix_io_outputs_weights_{case_id}_{lead_h:03d}_{comparison_slug}.pdf"
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return [png, pdf]


def main() -> None:
    args = parse_args()
    cases = args.cases or DEFAULT_CASES
    comparisons = args.comparisons or [parse_comparison(x) for x in DEFAULT_COMPARISONS]
    outputs = []
    for case_id, lead_h in cases:
        sample = load_input_sample(args.input_jsonl, case_id, lead_h)
        if not args.skip_image_grid:
            outputs.extend(plot_image_grid(sample, args.out_dir, case_id, lead_h))
        for comparison_slug, model_keys in comparisons:
            raw_models = resolve_raw_models(model_keys, case_id)
            output_data = load_output_data(raw_models, lead_h)
            outputs.extend(write_text_artifacts(sample, output_data, args.out_dir, case_id, lead_h))
            outputs.extend(
                plot_weight_heatmaps(output_data, args.out_dir, case_id, lead_h, comparison_slug)
            )
            outputs.extend(plot_output_sample(output_data, args.out_dir, case_id, lead_h, comparison_slug))
            if args.full_raw_panels:
                outputs.extend(
                    plot_outputs_and_weights(
                        output_data, args.out_dir, case_id, lead_h, comparison_slug
                    )
                )
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
