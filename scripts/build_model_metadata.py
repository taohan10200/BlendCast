#!/usr/bin/env python3
"""
scripts/build_model_metadata.py
================================
Aggregate all NWP-Benchmark *_metrics.csv files across multiple init times
and update configs/model_metadata.yaml with data-driven WRMSE ranking tables.

Data discovery:
  The script scans two locations for *_metrics.csv files:
    1. --report-dir  (default: NWP-Benchmark/reports/era5_10day_2025082012/)
    2. NWP-Benchmark/outputs/{model}/metrics.csv   (run_large_scale.py default output)
  All CSVs share the same schema: init_time, valid_time, lead_hours, variable, wrmse, ...
  Rows from all files are merged and deduplicated; WRMSE is averaged across init times.

What it writes (merges into existing configs/model_metadata.yaml):
  skill_rank  — {var: {lead_Xh: {model: rank}}}   rank 1 = lowest WRMSE = best
  skill_wrmse — {var: {lead_Xh: {model: wrmse}}}  mean WRMSE across all init times
  _skill_meta — provenance (sources, init times per model, n_inits used)

Non-skill sections (models, grid, variable_support, known_biases) are preserved.

Usage:
  python scripts/build_model_metadata.py
  python scripts/build_model_metadata.py --report-dir /path/to/custom/report
  python scripts/build_model_metadata.py --dry-run
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

_BENCHMARK_ROOT = Path("external/NWP-Benchmark")
_DEFAULT_REPORT  = _BENCHMARK_ROOT / "reports" / "era5_10day_2025082012"
_OUTPUTS_ROOT    = _BENCHMARK_ROOT / "outputs"    # run_large_scale.py default outputs
_CONFIG_PATH     = _REPO_ROOT / "configs" / "model_metadata.yaml"

# Variables to rank (must match CSV column names)
KEY_VARS: List[str] = ["z_500", "t_850", "t2m", "msl"]

# Canonical lead times shown in the ranking table;
# nearest available lead is used when exact match is absent.
CANONICAL_LEADS: List[int] = [24, 48, 72, 120, 168, 240]

# If actual lead differs from canonical by more than this, annotate the label
MAX_GAP_H: int = 18


# ─── Data collection ──────────────────────────────────────────────────────────

def collect_all_csvs(report_dir: Path) -> List[Tuple[Path, str]]:
    """
    Discover all *_metrics.csv files from:
      1. report_dir (explicit report, e.g. era5_10day_2025082012/)
      2. _OUTPUTS_ROOT/{model}/metrics.csv  (run_large_scale.py per-model accumulation)
    Returns list of (csv_path, model_name).
    """
    found: List[Tuple[Path, str]] = []

    # Source 1: report directory
    for p in sorted(report_dir.glob("*_metrics.csv")):
        model = p.stem.replace("_metrics", "")
        found.append((p, model))

    # Source 2: outputs/{model}/metrics.csv
    if _OUTPUTS_ROOT.is_dir():
        for model_dir in sorted(_OUTPUTS_ROOT.iterdir()):
            if not model_dir.is_dir():
                continue
            csv_path = model_dir / "metrics.csv"
            if csv_path.exists():
                model = model_dir.name
                found.append((csv_path, model))

    return found


def load_and_merge(csv_list: List[Tuple[Path, str]]):
    """
    Load all CSVs, attach 'model' column, merge and deduplicate.
    Dedup key: (model, init_time, lead_hours, variable).
    Returns a single merged DataFrame.
    """
    try:
        import pandas as pd
    except ImportError:
        print("ERROR: pandas required.  pip install pandas", file=sys.stderr)
        sys.exit(1)

    dfs = []
    seen_keys: set = set()   # (csv_path, model) already loaded

    for csv_path, model in csv_list:
        key = (str(csv_path), model)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        try:
            df = pd.read_csv(csv_path, low_memory=False)
        except Exception as e:
            print(f"  WARNING: could not read {csv_path}: {e}")
            continue

        if "wrmse" not in df.columns:
            print(f"  WARNING: no 'wrmse' column in {csv_path} — skipping")
            continue

        df["model"] = model
        # Normalise variable names to lowercase (some CSVs use uppercase Z500 etc.)
        df["variable"] = df["variable"].str.lower()
        n_inits = df["init_time"].nunique() if "init_time" in df.columns else "?"
        print(f"  {model:12s}  {len(df):7d} rows  {n_inits} init(s)  ← {csv_path.relative_to(_BENCHMARK_ROOT)}")
        dfs.append(df)

    if not dfs:
        raise RuntimeError("No usable metrics CSVs found.")

    merged = pd.concat(dfs, ignore_index=True)

    # Deduplicate: keep first occurrence per (model, init_time, lead_hours, variable)
    dedup_cols = ["model", "init_time", "lead_hours", "variable"]
    before = len(merged)
    merged = merged.drop_duplicates(subset=dedup_cols, keep="first")
    after  = len(merged)
    if before != after:
        print(f"  Deduplicated {before - after} duplicate rows (same model+init+lead+var)")

    return merged


# ─── Ranking ──────────────────────────────────────────────────────────────────

def nearest_lead(available: List[int], target: int) -> int:
    return min(available, key=lambda x: abs(x - target))


def build_skill_tables(df, canonical_leads: List[int], key_vars: List[str]):
    """
    Average WRMSE across all init times per (model, variable, lead_hours),
    then rank models at each canonical lead.

    Returns:
        skill_rank  : {var: {lead_label: {model: int_rank}}}
        skill_wrmse : {var: {lead_label: {model: float_mean_wrmse}}}
        meta        : provenance dict
    """
    available_leads = sorted(df["lead_hours"].dropna().unique().astype(int).tolist())
    models_in_data  = sorted(df["model"].unique().tolist())

    skill_rank:  Dict = {}
    skill_wrmse: Dict = {}

    # Per-model init-time counts (for provenance)
    init_counts: Dict[str, int] = {}
    for m in models_in_data:
        n = df[df["model"] == m]["init_time"].nunique() if "init_time" in df.columns else 1
        init_counts[m] = int(n)

    for var in key_vars:
        # Normalise lookup key (t2m stays t2m; z_500 stays z_500)
        var_df = df[df["variable"] == var.lower()]
        if var_df.empty:
            print(f"  WARNING: variable '{var}' not found in any CSV — skipping")
            continue

        skill_rank[var]  = {}
        skill_wrmse[var] = {}

        for target_lead in canonical_leads:
            actual_lead = nearest_lead(available_leads, target_lead)
            gap = abs(actual_lead - target_lead)

            label = f"lead_{target_lead}h"
            if gap > MAX_GAP_H:
                label = f"lead_{target_lead}h_actual{actual_lead}h"

            lead_df = (
                var_df[var_df["lead_hours"] == actual_lead][["model", "wrmse"]]
                .dropna(subset=["wrmse"])
            )
            if lead_df.empty:
                continue

            # Mean WRMSE across init times
            model_wrmse: Dict[str, float] = (
                lead_df.groupby("model")["wrmse"].mean().to_dict()
            )

            ranked = sorted(model_wrmse.items(), key=lambda x: x[1])
            skill_rank[var][label]  = {m: r + 1 for r, (m, _) in enumerate(ranked)}
            skill_wrmse[var][label] = {m: round(w, 3) for m, w in ranked}

    meta: Dict = {
        "sources": [str(_DEFAULT_REPORT.name), f"outputs/{{model}}/metrics.csv"],
        "init_counts_per_model": init_counts,
        "available_lead_hours": available_leads,
        "models_in_data": models_in_data,
        "canonical_leads_requested": canonical_leads,
        "actual_leads_used": {
            tgt: nearest_lead(available_leads, tgt) for tgt in canonical_leads
        },
    }
    return skill_rank, skill_wrmse, meta


# ─── YAML I/O ─────────────────────────────────────────────────────────────────

def load_yaml(path: Path) -> Dict:
    try:
        import yaml
    except ImportError:
        print("ERROR: PyYAML required.  pip install pyyaml", file=sys.stderr)
        sys.exit(1)
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def dump_yaml(data: Dict) -> str:
    import yaml

    class CompactDumper(yaml.Dumper):
        pass

    def _compact_dict(dumper, d):
        # Inline small dicts with only int/float values (rank rows)
        if d and len(d) <= 10 and all(isinstance(v, (int, float)) for v in d.values()):
            return dumper.represent_mapping(
                "tag:yaml.org,2002:map", d.items(), flow_style=True
            )
        return dumper.represent_mapping(
            "tag:yaml.org,2002:map", d.items(), flow_style=False
        )

    CompactDumper.add_representer(dict, _compact_dict)
    return yaml.dump(data, Dumper=CompactDumper, allow_unicode=True,
                     sort_keys=False, default_flow_style=False, width=140)


# ─── Summary printer ──────────────────────────────────────────────────────────

def print_summary(skill_rank: Dict, skill_wrmse: Dict, meta: Dict) -> None:
    actual_map = meta.get("actual_leads_used", {})
    init_counts = meta.get("init_counts_per_model", {})
    print("\n" + "=" * 72)
    print("  Skill Rank Summary  (1 = best mean WRMSE across init times)")
    print("=" * 72)
    if init_counts:
        print("  Init counts: " + "  ".join(f"{m}={n}" for m, n in sorted(init_counts.items())))
    for var in KEY_VARS:
        if var not in skill_rank:
            print(f"\n  {var}: no data")
            continue
        print(f"\n  {var}:")
        for label, ranks in skill_rank[var].items():
            try:
                tgt = int(label.split("_")[1].replace("h", "").split("_")[0])
            except (IndexError, ValueError):
                tgt = None
            actual = actual_map.get(tgt, "?")
            ranked_str = "  ".join(
                f"{m}({r})" for m, r in sorted(ranks.items(), key=lambda x: x[1])
            )
            wrmse_row = skill_wrmse.get(var, {}).get(label, {})
            top3 = "  ".join(f"{m}={v:.2f}" for m, v in list(wrmse_row.items())[:3])
            note = f"  [actual={actual}h]" if actual != tgt else ""
            print(f"    {label:22s}{note}")
            print(f"      rank : {ranked_str}")
            print(f"      wrmse: {top3}  ...")
    print()


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build configs/model_metadata.yaml from all available benchmark metrics CSVs"
    )
    parser.add_argument(
        "--report-dir", default=str(_DEFAULT_REPORT),
        help=f"Primary report directory (default: {_DEFAULT_REPORT})",
    )
    parser.add_argument(
        "--out", default=str(_CONFIG_PATH),
        help=f"Output YAML path (default: {_CONFIG_PATH})",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print generated YAML to stdout without writing file",
    )
    args = parser.parse_args()

    report_dir = Path(args.report_dir)
    out_path   = Path(args.out)

    if not report_dir.is_dir():
        print(f"ERROR: report directory not found: {report_dir}", file=sys.stderr)
        sys.exit(1)

    # ── Discover and load all CSVs ─────────────────────────────────────────────
    print(f"\nDiscovering metrics CSVs ...")
    csv_list = collect_all_csvs(report_dir)
    print(f"  Found {len(csv_list)} CSV(s)")

    print(f"\nLoading and merging:")
    df = load_and_merge(csv_list)
    print(f"\n  Total rows after merge+dedup : {len(df)}")
    print(f"  Models    : {sorted(df['model'].unique().tolist())}")
    print(f"  Lead hours: {sorted(df['lead_hours'].dropna().unique().astype(int).tolist())}")

    # ── Compute rankings ───────────────────────────────────────────────────────
    print(f"\nComputing rankings for: {KEY_VARS}  canonical leads: {CANONICAL_LEADS}h")
    skill_rank, skill_wrmse, meta = build_skill_tables(df, CANONICAL_LEADS, KEY_VARS)

    # ── Merge into existing YAML ───────────────────────────────────────────────
    existing = load_yaml(out_path)
    existing["_skill_meta"]  = meta
    existing["skill_rank"]   = skill_rank
    existing["skill_wrmse"]  = skill_wrmse

    source_name = report_dir.name
    header = (
        "# AgentCast — model metadata and historical skill ranking\n"
        f"# skill_rank / skill_wrmse generated automatically by scripts/build_model_metadata.py\n"
        f"# data source: {source_name} + outputs/{{model}}/metrics.csv (averaged over multiple initialization hours)\n"
        "# skill_rank  : smaller rank is better (1 = lowest mean WRMSE = best)\n"
        "# skill_wrmse : mean WRMSE over multiple initialization hours (z_500: m2/s2, t: K, msl: Pa)\n\n"
    )
    output = header + dump_yaml(existing)

    if args.dry_run:
        print("\n" + "─" * 72)
        print(output)
    else:
        out_path.write_text(output, encoding="utf-8")
        print(f"\nWritten → {out_path}")

    print_summary(skill_rank, skill_wrmse, meta)


if __name__ == "__main__":
    main()
