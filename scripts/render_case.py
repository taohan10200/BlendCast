#!/usr/bin/env python3
"""
scripts/render_case.py
Standalone rendering script invoked by the inference server via subprocess.run.
Runs in a clean fresh process — matplotlib/cartopy carry no inherited state —
so output is byte-for-byte identical to the training-time renders.

Usage:
  python scripts/render_case.py <init_str> <lead_h> <case_img_dir> [var1 var2 ...]
Output: JSON {image_key: abs_path, ...} printed to stdout.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

from scripts.prepare_sft_from_real_forecasts import (
    build_forecast_stat_grids, render_var_images,
)
from serve.weather_tools import get_forecast_cache, KEY_VARS

from datetime import datetime

def main() -> None:
    init_str    = sys.argv[1]                          # e.g. "2025083000"
    lead_h      = int(sys.argv[2])                     # e.g. 192
    case_img_dir = Path(sys.argv[3])                   # absolute path
    render_vars = sys.argv[4:] or KEY_VARS        # optional override

    init_time = datetime.strptime(init_str, "%Y%m%d%H")
    case_img_dir.mkdir(parents=True, exist_ok=True)

    fc = get_forecast_cache()
    forecasts = fc.load_all_models(init_time, lead_h)
    if not forecasts:
        print(json.dumps({}))
        return

    fc_grids = build_forecast_stat_grids(forecasts)
    if not fc_grids:
        print(json.dumps({}))
        return

    image_paths = render_var_images(
        fc_grids=fc_grids,
        case_img_dir=case_img_dir,
        render_vars=render_vars,
        n_workers=0,   # 0 = auto (min(8, cpu_count)); parallelism is safe inside this standalone process
    )
    print(json.dumps(image_paths))

if __name__ == "__main__":
    main()
