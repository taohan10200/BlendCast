# AgentCast Serve

`serve/` contains the interactive deployment and evaluation dashboard for the
fine-tuned AgentCast vision-language model.  It is not only a chat server: it rebuilds
the same multimodal inference input used during SFT, runs local or external VLMs,
parses per-variable ensemble weights, blends frozen AI NWP members, and evaluates the
result against ERA5.

## Files

| File | Role |
|------|------|
| `start_eval.sh` | Convenience launcher for the dashboard service. Selects GPU, port, checkpoint, processor path, and optional external LLM proxy. |
| `eval_app.py` | FastAPI service. Handles model loading, streaming inference, external-model calls, batch evaluation, metrics, and UI routes. |
| `weather_tools.py` | Weather/data tool layer. Scans forecast cases, renders maps, builds observations, computes oracle weights, evaluates WRMSE, and renders blended fields. |
| `static/eval.html` | Main dashboard UI for case selection, map viewing, inference, weight comparison, WRMSE evaluation, batch evaluation, and chat. |
| `static/index.html` | Older standalone chat UI. The current service entry point serves `eval.html`. |

## Launch

Default launch:

```bash
bash serve/start_eval.sh
```

Useful overrides:

```bash
bash serve/start_eval.sh --port 9091
GPU=6 bash serve/start_eval.sh
bash serve/start_eval.sh --llm-server-url http://HOST:18081/v1
```

Set `BASE_MODEL` and `PROCESSOR` to local paths before launching. The defaults are placeholders; no weights are included. For example:

```bash
BASE_MODEL=/path/to/agentcast-checkpoint PROCESSOR=/path/to/base-model bash serve/start_eval.sh --host 127.0.0.1
```

Full-parameter step checkpoints may not contain tokenizer/processor files, so
`--processor` must point to the base Qwen3.5-9B model directory.  The script also keeps
a LoRA-mode template, but that is not the default path.

## Runtime Architecture

The dashboard has three runtime layers:

1. `eval_app.py` starts FastAPI and loads the local AgentCast-VL model.
2. `weather_tools.py` prepares weather inputs and evaluates forecast outputs.
3. `static/eval.html` drives the browser workflow through REST and SSE endpoints.

At startup, `eval_app.py` starts Uvicorn first and then loads the model in the main
thread.  This makes the UI reachable while `/health` reports `loading`; once the model
is loaded, `/health` reports `ok`.

Local model loading uses:

- `AutoProcessor.from_pretrained(processor_path)`
- `vision_model_auto_class(base_model_path).from_pretrained(...)` (selects the appropriate vision-language model class)
- optional LoRA adapter loading and merge
- `--attn auto` by default, which prefers `flash_attention_2` and falls back to `sdpa`
  for faster serving; use `--attn eager` only when deterministic debugging is more
  important than speed
- a patch to allow VLM fields such as `pixel_values`, `image_grid_thw`, and
  `mm_token_type_ids`

If CUDA is available but the model lands on CPU, the service fails fast instead of
silently running inference on CPU.

## Inference Data Flow

A single dashboard inference follows this chain:

```text
selected init_time + lead_h
  -> tool_render_maps
  -> tool_build_observation
  -> tool_build_vl_messages
  -> local AgentCast-VL or external llm_server model
  -> streamed raw response
  -> parse per_var_weights
  -> render inferred blended maps
  -> optional WRMSE evaluation against ERA5
```

The most important invariant is that deployment input construction reuses the same code
paths as SFT data construction:

- `render_var_images`
- `build_forecast_stat_grids`
- `EnsembleDiagnostics.compute`
- `build_observable_prompt`
- `build_system_prompt`

This keeps image order, system prompt, diagnostic text, and map rendering aligned with
the training distribution.

## Image Handling

`tool_render_maps` first checks `data/sft_images/{YYYYMMDDHH}_{lead}` for cached PNGs.
If not found, it renders through the training-side `render_var_images` function.

Image order is meaningful.  `tool_build_vl_messages` preserves the insertion order
returned by `render_var_images`; do not sort or reshape this order unless the training
pipeline is changed at the same time.

Before processor tokenization, images wider than 420 px are downscaled with LANCZOS.
This mirrors the training-side VLM data collator so that image-token counts remain close
to training.  Images are opened in parallel for serving speed, but their original
message order is preserved when reconstructing the VLM input.

## Model Outputs

The canonical model decision is a tool call containing:

```json
{
  "name": "finalize_ensemble",
  "arguments": {
    "per_var_weights": {
      "z500": {"pangu": 0.0, "...": 0.0},
      "...": {}
    }
  }
}
```

`parse_inferred_weights` is intentionally tolerant for evaluation and debugging.  It can
recover standard `<tool_call>...</tool_call>` JSON, lightly truncated tool calls, direct
`"per_var_weights"` blocks, and legacy global `weights`.  This tolerance is for serving
robustness only; new model or prompt changes should still target the canonical
`per_var_weights` schema.

Local generation stops at `</tool_call>` and clamps requested generation length to a
bounded maximum.  This avoids wasting time after the executable decision has already
been emitted.

## Evaluation

`tool_evaluate` computes WRMSE for:

- `equal_weight`
- each `single_{model}`
- `inferred` weights, when available
- `optimal` weights, when ERA5 is available

ERA5 is used only after inference for evaluation or offline oracle computation.  It
must not enter the model prompt or the visible inference input.

`tool_compute_optimal_weights` computes hindsight oracle weights through the same
training-side solver used to prepare SFT labels.  This is a diagnostic and comparison
tool, not inference-time information.

## External Models

External baselines are called through `scripts/llm_server.py`, exposed as an OpenAI-like
API under `LLM_SERVER_URL` from `configs/path_config.py` or `--llm-server-url`.

The service refreshes model metadata from `/v1/models`.  Vision models receive base64
image inputs; text-only models receive only the text diagnostic prompt.  External model
outputs are parsed by the same `parse_inferred_weights` logic used for the local model.

## Batch Evaluation

`/api/batch_eval/start` launches a background job over a date range, selected init
hours, lead times, model, temperature, and optional multiple inference runs.
For local stability, AgentCast-VL inference batches are bounded to at most 10
`(init_time, lead_h)` rows at a time; the UI exposes `max_tokens` but not an
init-time batch multiplier.

Each `(init_time, lead_h)` runs:

```text
infer -> parse weights -> evaluate WRMSE -> update aggregate results
```

For `n_runs > 1`, successful per-run weights are averaged per variable and renormalized
before evaluation.

For the local `agentcast-vl` model, batch evaluation uses the same throughput-oriented
idea as `scripts/infer_vlm_weights.py`: multiple initialization times and lead times are
prepared in a CPU prefetch thread, then sent through one batched `generate()` call per
sample.  External models still use the simpler per-case proxy path because the remote
`llm_server.py` API is request-oriented.

Progress is exposed through `/api/batch_eval/{job_id}/status` and
`/api/batch_eval/{job_id}/stream`.  Results can be exported through
`/api/batch_eval/{job_id}/export_excel`.

## Configuration

Deployment paths come from `configs/path_config.py`:

- `FORECAST_ROOT`: forecast archive root
- `IMG_CACHE_DIR`: rendered map cache, shared with SFT data preparation
- `BASE_MODEL_PATH`: default base model path
- `EVAL_APP_PORT`: default dashboard port
- `LLM_SERVER_URL`: external model proxy
- `FC_INDEX_CACHE`: forecast index cache

Prefer changing paths in `configs/path_config.py` or `start_eval.sh` rather than
scattering path literals through service code.

## Maintenance Checklist

Before changing serving logic, check:

1. Does the change preserve training/serving input alignment?
2. Does image order still match `render_var_images`?
3. Are only `KEY_VARS` passed into inference unless the training data changes too?
4. Does the canonical output remain `per_var_weights`?
5. Is ERA5 still excluded from inference prompts?
6. Are NFS/NPZ reads still cached through `ForecastCache` and local caches?
7. Do local and external model paths still share the same message schema?
8. Do SSE responses still match the frontend parser expectations?
9. Does batch evaluation still record parse success separately from meteorological skill?

Minimal smoke checks after edits:

```bash
python -m py_compile serve/eval_app.py serve/weather_tools.py
bash serve/start_eval.sh --port 9091 --no-model
```

Then open `/eval`, load a case, inspect observation text and map list, and run one
external or local inference if the relevant model service is available.
