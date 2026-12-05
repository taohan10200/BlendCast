# BlendCast / AgentCast

BlendCast (AgentCast in the source code) is a research system for weighting frozen AI numerical weather prediction ensemble members with a vision-language model. Forecast maps and diagnostics form the input; the model returns per-variable weights and a rationale. SFT uses offline ERA5-derived oracle labels, and MV-GRPO uses verification-based rewards. ERA5 must not enter inference-time observations.

**Availability and reproducibility.** Forecasts, ERA5 fields, training examples, and model checkpoints are not included in this repository. Checkpoint and data terms require separate review. No project license has been selected. The full paper experiments have not yet been reproduced; see [validation](VALIDATION.md).

## Layout

`agents/`, `tools/`: agent and tool interfaces; `env/`: forecast cache, diagnostics and rewards (project code, not a virtualenv); `data/`: case catalog code; `configs/`: paths and variables; `scripts/`: preparation and inference; `train/`: SFT and MV-GRPO; `eval/`: metrics and baselines; `serve/`: dashboard. Datasets, checkpoints, and generated artifacts are excluded.

## Installation

Use Python 3.10 or later in a separate environment. Create and activate it, install a PyTorch build suitable for your CUDA hardware, then install the remaining requirements:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt  # after installing the appropriate PyTorch build
```

Dependency versions are provisional; a clean installation has not been verified. Qwen3.5 requires a Transformers release with `qwen3_5` support (>= 5.2.0); functional tests used Transformers 5.5.4. Local VLM inference and training need a compatible GPU, transformers and a compatible Qwen processor/model; install optional `vllm`, `deepspeed` or `flash-attn` only for workflows that need them. Some plots need Cartopy system dependencies. NWP-Benchmark's `src` modules are optional for some paths: code reports a built-in fallback when unavailable; equivalence has not been validated. Check the individual scripts' `--help` before a run.

## Data and configuration

Obtain forecast NetCDF files and ERA5 fields through their respective authorized sources; neither data nor redistribution permission is supplied here. `configs/path_config.py` documents expected paths: forecast files use `{model}/{YYYYMMDDHH}/{YYYY-MMDD}-{lead_h}.nc`, pressure fields use `{YYYY-MM-DD}/{HH:MM:SS}-{var}-{level}.npy`, and surface fields use `{YYYY-MM-DD}/{HH:MM:SS}-{var}.npy`. Confirm grid, variable names, units and time coverage against the loaders before use. Configure paths from the repository root:

```bash
export AGENTCAST_FORECAST_ROOT=/path/to/forecasts
export AGENTCAST_ERA5_ROOT=/path/to/era5/pressure/2025
export AGENTCAST_ERA5_SINGLE_ROOT=/path/to/era5/surface/2025
export AGENTCAST_ERA5_ROOT_TRAIN=/path/to/era5
export AGENTCAST_BENCH_ROOT=/path/to/NWP-Benchmark
export AGENTCAST_BASE_MODEL_PATH=/path/to/base-model
# Optional: keep large caches and indexes outside the repository
export AGENTCAST_IMG_CACHE_DIR=/path/to/image-cache
export AGENTCAST_NPZ_CACHE_DIR=/path/to/forecast-cache
export AGENTCAST_ERA5_CACHE_DIR=/path/to/era5-cache
export AGENTCAST_FC_INDEX_CACHE=/path/to/forecast-index.json
```

Some legacy entry points have additional CLI arguments or defaults; inspect them and edit a local configuration as appropriate. Data generation may call a separately configured narrative model; `--narrative-llm-url ''` disables it. Avoid putting credentials in command history: `NARRATIVE_LLM_API_KEY` is supported. Outputs, splits and caches are ignored by Git.

A small preparation dry run (still requires matching forecast data):

```bash
python scripts/prepare_sft_from_real_forecasts.py --forecast-root "$AGENTCAST_FORECAST_ROOT" --init-start 2025010100 --init-end 2025010112 --lead-times 24 --max-samples 1 --dry-run --narrative-llm-url ''
```

The dry run still writes a log under `logs/`. A missing forecast root exits with an error, but an existing empty root exits successfully with zero samples; check the discovered model, initialization and sample counts, not just the exit status. Remove `--dry-run` and use `--multimodal --vl-output data/sft.jsonl` to generate multimodal examples only after providing ERA5, reviewing flags and arranging any teacher service. Generated data and images can be large.

## Training

Copy `train/config.yaml` to `train/config.local.yaml`, set `vl_model.local_path`, `sft_warmup.vl_data_path`, `vl_grpo.sft_checkpoint` and output paths, and review all hyperparameters and GPU requirements. The supplied configuration is intended for research runs and has not been validated as a full reproduction of the paper. The default full-parameter, 5,000-step setting follows two fields in the final paper’s released configuration, which the paper says was not rerun. The default SFT loss implements the paper’s stated split smoothing, but equivalence to the paper’s training run is unverified; the split and checkpoint-selection protocol must be confirmed before using held-out cases.

```bash
python train/train_agent.py --config train/config.local.yaml --phase sft_vl
python train/train_agent.py --config train/config.local.yaml --phase vl_grpo
```

The second phase requires a compatible SFT checkpoint and verification data. See [training notes](train/TRAINING.md). Bounded one-step tests ran with Qwen3.5-9B and a small private dataset, including full-parameter SFT and autonomous weather-reward GRPO on one-image cases. Full paper-budget and 71-image end-to-end GRPO training remain unverified. See [validation](VALIDATION.md).

## SFT checkpoint

**Access:** The model repository is currently private; downloads require authorized Hugging Face access.

The [step-8200 SFT checkpoint](https://huggingface.co/taohan10200/BlendCast-Qwen3.5-9B-SFT-8200) contains a complete Qwen3.5-9B multimodal model and processor. It merges the historical 8200-step text LoRA adapter into the base model. The vision encoder weights are unchanged from the base; the historical adapter does not demonstrate vision-encoder fine-tuning. This checkpoint has not been established as the model used for the paper results. See the model card for provenance and limitations.

Download the model with the Hugging Face Hub Python package:

```bash
python -c 'from huggingface_hub import snapshot_download; snapshot_download("taohan10200/BlendCast-Qwen3.5-9B-SFT-8200", local_dir="models/BlendCast-Qwen3.5-9B-SFT-8200")'
```

The download requires approximately 19 GB of storage. Use `models/BlendCast-Qwen3.5-9B-SFT-8200` as both `--checkpoint` and `--processor` in the inference command below. The download excludes forecast data and ERA5 verification fields.

## Inference and evaluation

Provide compatible AgentCast weights and base processor, plus forecast fields. Start with one case:

```bash
python scripts/infer_vlm_weights.py --checkpoint /path/to/agentcast-checkpoint --processor /path/to/base-model --forecast-root "$AGENTCAST_FORECAST_ROOT" --init-start 2025010100 --init-end 2025010100 --lead-times 24 --output results/weights.jsonl
python eval/benchmark_vlm.py --configs 'AgentCast:results/weights.jsonl:1' --baselines equal_weight individual --forecast-root "$AGENTCAST_FORECAST_ROOT" --init-start 2025010100 --init-end 2025010100 --lead-times 24 --output results/metrics.csv
```

For `eval/benchmark_vlm.py`, raw ERA5 paths alone are insufficient: `eval/benchmark.py` loads native-resolution arrays from `AGENTCAST_ERA5_CACHE_DIR/{YYYYMMDDHH}.npz` (default `precomputed/era5/`) and silently skips cases if they are absent. With the pressure and surface NPY roots configured above, the following can prepare the short example window (up to five 6-hourly valid times; inspect its hit/miss log):

```bash
python scripts/precompute_cache.py era5 --init-start 20250101 --init-end 20250101 --lead-times 24 --workers 2
```

The cache is expected to contain variable-named native 0.25° `(721, 1440)` arrays. Verify required variables, units, coordinates, valid times and file integrity before evaluating; the precompute path and numerical equivalence have not been tested with real data. The evaluator has no raw-ERA5 fallback on a cache miss. The current evaluator skips missing VLM predictions rather than establishing the paper’s equal-weight fallback; methods can have different case counts. Do not compare aggregate scores without checking case/lead/variable coverage. Input JSONL format, selected models and case availability must match the actual run; use `--help` to inspect further options. These commands are templates and have not been run on a case.

For the dashboard, set `BASE_MODEL` and `PROCESSOR`, then run `bash serve/start_eval.sh --host 127.0.0.1`; see [serve documentation](serve/README.md). It can bind to a network interface and has not been security hardened. The optional proxy in `scripts/llm_server.py` uses `AGENTCAST_LLM_BASE_URL` and `AGENTCAST_LLM_API_KEY`; its model mapping must match your own provider. Do not expose it to an untrusted network.

## Citation and licensing

Paper: [BlendCast: Teaching Vision-Language Models to Anticipate Member Skill in Weather Ensembles](https://openreview.net/forum?id=t52ZKfBzJk) (Han et al., NeurIPS 2026). Confirm the final publication metadata and citation before release. The project license is pending a maintainer decision. Named third-party models, datasets and dependencies have separate terms; inclusion of their names does not establish permission to redistribute them. See [third-party review](THIRD_PARTY_REVIEW.md).
