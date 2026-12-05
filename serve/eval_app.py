"""
serve/eval_app.py — AgentCast VL evaluation dashboard service
================================================
Extends app.py with ensemble-forecast evaluation APIs for testing fine-tuned ensemble-weight inference in the web UI.

Usage::
    python serve/eval_app.py \\
        --base-model models/Qwen3.5-9B \\
        --lora      checkpoints/sft_warmup_vl/checkpoint-300 \\
        --port      8081

Additional endpoints::
    GET  /eval                              → evaluation dashboard UI
    GET  /api/cases                         → scan available cases
    GET  /api/cases/{it}/{lh}/maps          → render or fetch forecast maps
    GET  /api/cases/{it}/{lh}/maps/img/*    → return map PNG directly
    GET  /api/cases/{it}/{lh}/observation   → build observable text
    POST /api/cases/{it}/{lh}/infer         → VLM inference (SSE streaming)
    GET  /api/cases/{it}/{lh}/evaluate      → compute WRMSE metrics
    GET  /api/cases/{it}/{lh}/optimal_weights → compute ERA5 oracle weights
    POST /api/chat                          → AI weather assistant chat (SSE streaming)
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import queue
import sys
import time
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
import threading
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image as PILImage
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel

# ── Ensure serve/ and repository root are on sys.path ─────────────────────────────
_SERVE_DIR  = Path(__file__).parent
_REPO_ROOT  = _SERVE_DIR.parent
for _p in [str(_SERVE_DIR), str(_REPO_ROOT)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

logger = logging.getLogger("agentcast.eval_app")
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")

# ── Deployment configuration; paths and ports are read from configs/path_config───────────────────
from configs.path_config import (
    BASE_MODEL_PATH  as _CFG_BASE_MODEL,
    EVAL_APP_PORT    as _CFG_PORT,
    LLM_SERVER_URL   as _CFG_LLM_SERVER_URL,
)

# ── path ─────────────────────────────────────────────────────────────────────
_STATIC_DIR = _SERVE_DIR / "static"
_EVAL_HTML  = _STATIC_DIR / "eval.html"

# ── Global model state shared with app.py──────────────────────────────────────────
_model        = None
_processor    = None
_model_tag    = "agentcast-vl"
_model_device = None   # Cached device; unchanged after load_model

# External-model API proxied by llm_server.py; override with --llm-server-url
_llm_server_url: str = _CFG_LLM_SERVER_URL
_external_models: Dict[str, Dict] = {}   # model_id → {"vision": bool}

_DEFAULT_SSE_MAX_TOKENS = 8192
_DEFAULT_BLOCKING_MAX_TOKENS = 16_384
_MAX_GENERATION_TOKENS = 32_768
_LOCAL_BATCH_MAX_ROWS = 10


def _clamp_max_tokens(value: Optional[int], default: int) -> int:
    """Keep generation limits bounded for interactive serving."""
    try:
        n = int(value) if value is not None else int(default)
    except Exception:
        n = int(default)
    return max(1, min(n, _MAX_GENERATION_TOKENS))


def _resolve_attn_impl(attn_impl: str) -> str:
    """Resolve attention backend. auto prefers fast kernels and falls back safely."""
    attn_impl = (attn_impl or "auto").strip().lower()
    if attn_impl == "auto":
        try:
            import flash_attn  # noqa: F401
            return "flash_attention_2"
        except Exception:
            return "sdpa"
    if attn_impl in {"eager", "sdpa", "flash_attention_2"}:
        return attn_impl
    raise ValueError(f"Unsupported attention implementation: {attn_impl}")


def load_model(
    base_model_path: str,
    lora_path:       Optional[str] = None,
    merge_lora:      bool          = True,
    processor_path:  Optional[str] = None,
    attn_impl:       str           = "auto",
) -> None:
    global _model, _processor, _model_device

    # Full-finetune step checkpoints contain weights only; tokenizer files live in the base-model directory
    # Pass --processor to override it; otherwise use --base-model for LoRA or full checkpoints
    _proc_src = processor_path or base_model_path
    logger.info("Loading processor: %s", _proc_src)
    from transformers import AutoProcessor
    _processor = AutoProcessor.from_pretrained(
        _proc_src,
        min_pixels=128 * 256,
        max_pixels=256 * 512,
    )
    if _processor.tokenizer.pad_token is None:
        _processor.tokenizer.pad_token = _processor.tokenizer.eos_token
    _processor.tokenizer.padding_side = "left"

    logger.info("Loading base model: %s", base_model_path)
    from configs.model_loading import vision_model_auto_class
    _attn_impl = _resolve_attn_impl(attn_impl)
    logger.info("Attention implementation: %s", _attn_impl)
    _model = vision_model_auto_class(base_model_path).from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation=_attn_impl,
    )

    if lora_path and Path(lora_path).exists():
        logger.info("Loading LoRA adapter: %s", lora_path)
        from peft import PeftModel
        _model = PeftModel.from_pretrained(_model, lora_path)
        if merge_lora:
            logger.info("Merging LoRA weights (merge_and_unload)...")
            _model = _model.merge_and_unload()
            logger.info("LoRA merge complete")
    elif lora_path:
        logger.warning("LoRA path does not exist; skipping: %s", lora_path)

    _model.eval()

    # Patch _validate_model_kwargs (allow VL-specific extra fields such as mm_token_type_ids)
    _model_cls = type(_model)
    _orig_validate = _model_cls._validate_model_kwargs
    _VL_EXTRA = frozenset({"mm_token_type_ids", "pixel_values", "image_grid_thw"})

    def _vl_aware_validate(self, model_kwargs: dict) -> None:
        _orig_validate(self, {k: v for k, v in model_kwargs.items() if k not in _VL_EXTRA})

    _model_cls._validate_model_kwargs = _vl_aware_validate
    logger.info("Patched %s._validate_model_kwargs", _model_cls.__name__)

    _model_device = next(_model.parameters()).device
    logger.info("model ready; primary device: %s", _model_device)

    # Fail fast: If CUDA is available but the model is on CPU, GPU memory was silently offloaded.
    # Fail fast so users do not unknowingly run inference on CPU.
    if _model_device.type == "cpu" and torch.cuda.is_available():
        import os
        free_gb = torch.cuda.mem_get_info(0)[0] / 1024 ** 3
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "not set")
        raise RuntimeError(
            f"The model was loaded on CPU. GPU memory is insufficient (CUDA_VISIBLE_DEVICES={cvd}, "
            f"available {free_gb:.1f} GB).Please switch to an idle GPU, for example: GPU=7 bash serve/start_eval.sh"
        )


# ── Helper: datetime parsing ──────────────────────────────────────────────────────

def _parse_init_time(it: str) -> datetime:
    try:
        return datetime.strptime(it, "%Y%m%d%H")
    except ValueError:
        raise HTTPException(400, f"Invalid init_time format; expected YYYYMMDDHH: {it}")


# ── Shared image-loading logic aligned between training and inference────────────────────────────────────────────
# Keep this fully aligned with train_agent.py VLDataCollator._load_images:
#   1. First resize images wider than _IMAGE_MAX_WIDTH px to that width while preserving aspect ratio (LANCZOS)
#   2. Then let the processor apply dynamic-resolution alignment under min/max_pixels constraints
# This keeps per-image token counts aligned with training and avoids distribution shift.
_IMAGE_MAX_WIDTH = 420   # Change this value to affect all inference paths consistently


def _open_image_ref(img_ref: str):
    """Open one image reference and apply the training-aligned 420 px width cap."""
    try:
        if img_ref.startswith("file://"):
            img = PILImage.open(img_ref[7:]).convert("RGB")
        elif img_ref.startswith("data:image"):
            _, b64data = img_ref.split(",", 1)
            img = PILImage.open(io.BytesIO(base64.b64decode(b64data))).convert("RGB")
        else:
            img = PILImage.open(img_ref).convert("RGB")
        if img.width > _IMAGE_MAX_WIDTH:
            img = img.resize(
                (_IMAGE_MAX_WIDTH, int(img.height * _IMAGE_MAX_WIDTH / img.width)),
                PILImage.LANCZOS,
            )
        return img
    except Exception as exc:
        logger.warning("Image loading failed %s: %s → using a placeholder image", str(img_ref)[:60], exc)
        return PILImage.new("RGB", (224, 224), (128, 128, 128))


def _load_pil_images(messages: List[Dict]) -> tuple:
    """
    Extract PIL images from messages and return structured messages with image URLs removed.

    Parameters:
        messages: OpenAI-format message list, user content may contain {"type":"image","image":"file://..."} item.

    Returns:
        (proc_msgs, all_images)
        proc_msgs  : replace image items with {"type":"image"} (no URL), for apply_chat_template.
        all_images : PIL.Image list in the corresponding order (pre-resized, width ≤ _IMAGE_MAX_WIDTH).
    """
    proc_msgs:  List[Dict] = []
    all_images: List       = []
    image_refs: List[str]  = []
    _IMG_SENTINEL = object()
    structured: List[Optional[List[Any]]] = []

    for msg in messages:
        content = msg["content"]
        if not isinstance(content, list):
            proc_msgs.append({"role": msg["role"], "content": content})
            structured.append(None)
            continue

        parts_raw: List[Any] = []
        for item in content:
            if item.get("type") == "text":
                parts_raw.append({"type": "text", "text": item["text"]})
            elif item.get("type") == "image":
                img_ref = item.get("image", "")
                image_refs.append(img_ref)
                parts_raw.append(_IMG_SENTINEL)
        proc_msgs.append({"role": msg["role"], "content": None})
        structured.append(parts_raw)

    if image_refs:
        with ThreadPoolExecutor(max_workers=min(len(image_refs), 16)) as pool:
            loaded_images = list(pool.map(_open_image_ref, image_refs))
    else:
        loaded_images = []

    img_iter = iter(loaded_images)
    rebuilt: List[Dict] = []
    for msg, parts_raw in zip(proc_msgs, structured):
        if parts_raw is None:
            rebuilt.append(msg)
            continue
        parts = []
        for item in parts_raw:
            if item is _IMG_SENTINEL:
                all_images.append(next(img_iter))
                parts.append({"type": "image"})
            else:
                parts.append(item)
        rebuilt.append({"role": msg["role"], "content": parts if parts else ""})

    return rebuilt, all_images


# ── inference core for VL message format──────────────────────────────────────────────────────

def _stream_vl_sse(
    messages: List[Dict],
    max_tokens: int = _DEFAULT_SSE_MAX_TOKENS,
    temperature: float = 0.7,
    top_p: float = 0.9,
    seed: Optional[int] = None,
) -> Iterator[str]:
    """
    Accepts messages with system/user roles and image-plus-text user content.
    Generates SSE chunks in OpenAI chat.completion.chunk format.
    """
    from transformers import TextIteratorStreamer

    # ── Decode images with shared 420 px pre-resizing logic────────────────────────────
    proc_msgs, all_images = _load_pil_images(messages)

    # ── Build processor inputs ──────────────────────────────────────────────
    text_prompt = _processor.apply_chat_template(
        proc_msgs, tokenize=False, add_generation_prompt=True,
    )
    inputs = _processor(
        text=[text_prompt],
        images=all_images if all_images else None,
        return_tensors="pt",
    )
    inputs = {k: v.to(_model_device) for k, v in inputs.items()}

    streamer = TextIteratorStreamer(
        _processor.tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
    )

    gen_kwargs = {
        **inputs,
        "streamer":       streamer,
        "max_new_tokens": _clamp_max_tokens(max_tokens, _DEFAULT_SSE_MAX_TOKENS),
        "temperature":    temperature if temperature > 0 else 1.0,
        "top_p":          top_p,
        "do_sample":      temperature > 0,
        "stop_strings":   ["</tool_call>"],
        "tokenizer":      _processor.tokenizer,
    }

    # Seed must be set inside the thread — torch RNG state is global and a
    # race between concurrent requests would break determinism if set outside.
    def _generate_with_seed():
        if seed is not None:
            torch.manual_seed(seed)
        _model.generate(**gen_kwargs)

    thread = threading.Thread(target=_generate_with_seed, daemon=True)
    thread.start()

    gen_id  = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    for token in streamer:
        chunk = {
            "id":      gen_id,
            "object":  "chat.completion.chunk",
            "created": created,
            "model":   _model_tag,
            "choices": [{"index": 0, "delta": {"content": token}, "finish_reason": None}],
        }
        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

    stop_chunk = {
        "id":      gen_id,
        "object":  "chat.completion.chunk",
        "created": created,
        "model":   _model_tag,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    yield f"data: {json.dumps(stop_chunk)}\n\n"
    yield "data: [DONE]\n\n"


# ─────────────────────────────────────────────────────────────────────────────
# Batch evaluation — non-streaming inference plus background job management
# ─────────────────────────────────────────────────────────────────────────────

def _infer_weights_blocking(
    init_time:   datetime,
    lead_h:      int,
    temperature: float = 0.7,
    model:       str   = "agentcast-vl",
    seed:        Optional[int] = None,
    max_tokens:  int = _DEFAULT_BLOCKING_MAX_TOKENS,
) -> Optional[str]:
    """
    Blocking inference used by the batch-evaluation background thread.
    model="agentcast-vl" → local model; other values → external models through llm_server.py.
    Return the full response text, or no on failure.
    """
    from weather_tools import (
        tool_render_maps, tool_build_observation, tool_build_vl_messages,
        KEY_VARS,
    )

    image_paths = tool_render_maps(init_time, lead_h)
    obs_text, _ = tool_build_observation(init_time, lead_h)

    if not obs_text:
        raise RuntimeError(f"tool_build_observation returned empty text ({init_time} +{lead_h}h)")

    infer_vars = set(KEY_VARS)
    infer_image_paths = {k: v for k, v in image_paths.items()
                         if k.split("/")[0] in infer_vars}
    messages = tool_build_vl_messages(infer_image_paths, obs_text)

    # ── External-model path ──────────────────────────────────────────────────────────
    if model != "agentcast-vl":
        return _infer_external_blocking(messages, model, temperature, max_tokens=max_tokens)

    # ── Local-model path ──────────────────────────────────────────────────────────
    if _model is None:
        return None

    # ── Decode images with shared 420 px pre-resizing logic────────────────────────────
    proc_msgs, all_images = _load_pil_images(messages)

    text_prompt = _processor.apply_chat_template(
        proc_msgs, tokenize=False, add_generation_prompt=True,
    )
    inputs = _processor(
        text=[text_prompt],
        images=all_images if all_images else None,
        return_tensors="pt",
    )
    inputs = {k: v.to(_model_device) for k, v in inputs.items()}
    prompt_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        if seed is not None:
            torch.manual_seed(seed)
        output_ids = _model.generate(
            **inputs,
            max_new_tokens=_clamp_max_tokens(max_tokens, _DEFAULT_BLOCKING_MAX_TOKENS),
            temperature=temperature if temperature > 0 else 1.0,
            top_p=0.9,
            do_sample=temperature > 0,
            stop_strings=["</tool_call>"],
            tokenizer=_processor.tokenizer,
        )

    text = _processor.tokenizer.decode(
        output_ids[0][prompt_len:], skip_special_tokens=True,
    )
    # Diagnostic log for truncation or format issues when parsing fails
    if "<tool_call>" not in text:
        logger.warning(
            "[_infer_blocking] %s +%dh: No <tool_call> found in response; last 200 characters: %s",
            init_time.strftime("%Y%m%d%H"), lead_h, repr(text[-200:]),
        )
    return text


# {job_id → job_dict}
_batch_jobs: Dict[str, Dict] = {}

_MAX_INFER_RETRIES = 3
_RETRY_DELAY_SECS  = 5.0


def _aggregate_batch_results(raw_results: List[Dict], lead_times: List[int]) -> Dict:
    """
    Aggregate per-case evaluation results into {str(lead_h) → {method → {var → mean_wrmse}}}.
    Use string keys for JSON serialization.
    """
    by_lead: Any = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in raw_results:
        lh = r["lead_h"]
        for method, var_scores in r.get("methods", {}).items():
            for var, wrmse in var_scores.items():
                by_lead[lh][method][var].append(float(wrmse))

    aggregated: Dict = {}
    for lh in sorted(lead_times):
        aggregated[str(lh)] = {}
        for method, var_dict in by_lead.get(lh, {}).items():
            aggregated[str(lh)][method] = {
                var: float(np.mean(vals)) for var, vals in var_dict.items()
            }
    return aggregated


def _count_batch_results_by_lead(raw_results: List[Dict], lead_times: List[int]) -> Dict:
    """Count evaluated rows per lead time, plus rows with parsed VLM weights."""
    counts: Dict[str, Dict[str, int]] = {
        str(lh): {"total": 0, "inferred": 0} for lh in sorted(lead_times)
    }
    for r in raw_results:
        key = str(r.get("lead_h"))
        if key not in counts:
            counts[key] = {"total": 0, "inferred": 0}
        counts[key]["total"] += 1
        if r.get("infer_ok"):
            counts[key]["inferred"] += 1
    return counts


def _build_excel_workbook(raw_results: List[Dict], lead_times: List[int], model: str) -> bytes:
    """
    Build a two-sheet Excel workbook and return bytes.
    Sheet 1 "Per-case Detail": one row per (init_time, lead_h), including inference status and WRMSE for each method.
    Sheet 2 "Lead-Time Skill": lead-time mean WRMSE and inference success rate.
    """
    import pandas as _pd

    # ── Sheet 1 ──────────────────────────────────────────────────────────────
    rows1 = []
    for r in raw_results:
        row: Dict = {
            "init_time":  r["init_time"],
            "lead_h":     r["lead_h"],
            "infer_ok":   r.get("infer_ok", False),
            "n_attempts": r.get("n_attempts", 1),
        }
        for method, var_scores in r.get("methods", {}).items():
            for var, wrmse in var_scores.items():
                row[f"{method}_{var}"] = float(wrmse)
        rows1.append(row)

    df1 = _pd.DataFrame(rows1)
    if not df1.empty:
        df1 = df1.sort_values(["init_time", "lead_h"]).reset_index(drop=True)

    # ── Sheet 2 ──────────────────────────────────────────────────────────────
    by_lead: Any = defaultdict(lambda: {"n": 0, "n_ok": 0, "m": defaultdict(lambda: defaultdict(list))})
    for r in raw_results:
        lh = r["lead_h"]
        by_lead[lh]["n"] += 1
        if r.get("infer_ok"):
            by_lead[lh]["n_ok"] += 1
        for method, var_scores in r.get("methods", {}).items():
            for var, wrmse in var_scores.items():
                by_lead[lh]["m"][method][var].append(float(wrmse))

    rows2 = []
    for lh in sorted(lead_times):
        if lh not in by_lead:
            continue
        d = by_lead[lh]
        row2: Dict = {
            "lead_h":       lh,
            "n_cases":      d["n"],
            "success_rate": d["n_ok"] / d["n"] if d["n"] > 0 else 0.0,
        }
        for method, var_dict in d["m"].items():
            for var, vals in var_dict.items():
                row2[f"{method}_{var}_mean"] = float(np.mean(vals)) if vals else None
        rows2.append(row2)

    df2 = _pd.DataFrame(rows2)

    buf = io.BytesIO()
    with _pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df1.to_excel(writer, sheet_name="Per-case Detail", index=False)
        df2.to_excel(writer, sheet_name="Lead-Time Skill", index=False)
    return buf.getvalue()


def _infer_with_retry(
    init_time:   datetime,
    lead_h:      int,
    temperature: float        = 0.7,
    model:       str          = "agentcast-vl",
    seed:        Optional[int] = None,
    max_tokens:  int          = _DEFAULT_BLOCKING_MAX_TOKENS,
) -> tuple:
    """
    inference wrapper with retries, up to _MAX_INFER_RETRIES attempts.
    Returns (resp_text, weights, n_attempts, success).
    success=True only when resp_text is non-empty and weights are parsed successfully.
    """
    from weather_tools import parse_inferred_weights

    last_resp:    Optional[str]  = None
    last_weights: Optional[Dict] = None

    for attempt in range(1, _MAX_INFER_RETRIES + 1):
        try:
            resp_text = _infer_weights_blocking(
                init_time, lead_h, temperature=temperature, model=model, seed=seed,
                max_tokens=max_tokens,
            )
            if resp_text:
                weights = parse_inferred_weights(resp_text)
                if weights is not None:
                    return resp_text, weights, attempt, True
                last_resp    = resp_text
                last_weights = None
                logger.warning(
                    "[infer_with_retry] Weight parsing failed on attempt %d %s +%dh",
                    attempt, init_time.strftime("%Y%m%d%H"), lead_h,
                )
            else:
                logger.warning(
                    "[infer_with_retry] Empty response on attempt %d %s +%dh",
                    attempt, init_time.strftime("%Y%m%d%H"), lead_h,
                )
        except Exception as exc:
            logger.warning(
                "[infer_with_retry] inference exception on attempt %d %s +%dh: %s",
                attempt, init_time.strftime("%Y%m%d%H"), lead_h, exc,
            )

        if attempt < _MAX_INFER_RETRIES:
            time.sleep(_RETRY_DELAY_SECS)

    return last_resp, last_weights, _MAX_INFER_RETRIES, False


async def _multi_infer_sse(
    init_time:   datetime,
    lh:          int,
    n_runs:      int,
    temperature: float,
    model:       str,
    seed:        Optional[int] = None,
    max_tokens:  int = _DEFAULT_SSE_MAX_TOKENS,
):
    """
    Multi-run inference SSE stream. Emits a run_done event after each run, including inferred WRMSE.
    Emits a final event after all runs with averaged weights and full evaluation results.

    Event format:
      {"type":"run_start", "run":N, "total":T}
      {"type":"run_done",  "run":N, "total":T, "ok":bool, "weights":{...}|null,
                           "wrmse":{var:val}|null, "error":str|null}
      {"type":"final",     "avg_weights":{...}|null, "metrics":{...}|null,
                           "n_ok":K, "total":T}
    """
    from weather_tools import parse_inferred_weights, tool_evaluate
    import json as _json

    all_weights: List[Dict] = []

    for run_idx in range(1, n_runs + 1):
        yield f"data: {_json.dumps({'type': 'run_start', 'run': run_idx, 'total': n_runs})}\n\n"
        try:
            run_seed = (seed + run_idx - 1) if (seed is not None and temperature > 0) else seed
            resp_text = await asyncio.to_thread(
                _infer_weights_blocking, init_time, lh, temperature, model, run_seed,
                max_tokens,
            )
            weights = parse_inferred_weights(resp_text) if resp_text else None
            run_wrmse = None
            if weights:
                eval_result = await asyncio.to_thread(
                    tool_evaluate, init_time, lh, inferred_weights=weights,
                )
                run_wrmse = eval_result.get("inferred") if eval_result else None
                all_weights.append(weights)
            yield f"data: {_json.dumps({'type': 'run_done', 'run': run_idx, 'total': n_runs, 'ok': weights is not None, 'weights': weights, 'wrmse': run_wrmse, 'error': None, 'resp_text': resp_text or ''})}\n\n"
        except Exception as exc:
            logger.error("[multi_infer] run %d/%d error: %s", run_idx, n_runs, exc)
            yield f"data: {_json.dumps({'type': 'run_done', 'run': run_idx, 'total': n_runs, 'ok': False, 'weights': None, 'wrmse': None, 'error': str(exc), 'resp_text': ''})}\n\n"

    # Average weights over successful runs
    avg_weights: Optional[Dict] = None
    final_metrics: Optional[Dict] = None
    if all_weights:
        all_vars: set = set()
        for w in all_weights:
            all_vars.update(w.keys())
        avg_weights = {}
        for var in sorted(all_vars):
            all_models: set = set()
            for w in all_weights:
                if var in w:
                    all_models.update(w[var].keys())
            avg_weights[var] = {}
            for m in sorted(all_models):
                vals = [w[var].get(m, 0.0) for w in all_weights if var in w]
                avg_weights[var][m] = round(sum(vals) / len(vals), 4) if vals else 0.0
            # Renormalize to 1.0
            total = sum(avg_weights[var].values())
            if total > 1e-9:
                for m in avg_weights[var]:
                    avg_weights[var][m] = round(avg_weights[var][m] / total, 4)

        try:
            final_metrics = await asyncio.to_thread(
                tool_evaluate, init_time, lh, inferred_weights=avg_weights,
            )
        except Exception as exc:
            logger.error("[multi_infer] final eval error: %s", exc)

    yield f"data: {_json.dumps({'type': 'final', 'avg_weights': avg_weights, 'metrics': final_metrics, 'n_ok': len(all_weights), 'total': n_runs})}\n\n"
    yield "data: [DONE]\n\n"


def _average_weights_from_runs(all_weights: List[Dict]) -> Optional[Dict]:
    """Compute average weights across successful runs, normalized by variable and model."""
    if not all_weights:
        return None
    all_vars: set = set()
    for w in all_weights:
        all_vars.update(w.keys())
    avg: Dict = {}
    for var in sorted(all_vars):
        all_models: set = set()
        for w in all_weights:
            if var in w:
                all_models.update(w[var].keys())
        avg[var] = {}
        for m in sorted(all_models):
            vals = [w[var].get(m, 0.0) for w in all_weights if var in w]
            avg[var][m] = round(sum(vals) / len(vals), 4) if vals else 0.0
        total = sum(avg[var].values())
        if total > 1e-9:
            for m in avg[var]:
                avg[var][m] = round(avg[var][m] / total, 4)
    return avg


def _prepare_batch_inputs_cpu(messages_list: List[List[Dict]]) -> Tuple[Dict, int]:
    """
    Batch CPU preprocessing for local batch evaluation.
    Image references are loaded in the original message order using executor.map,
    so parallel loading does not change the VLM image order.
    """
    _IMG_SENTINEL = object()
    all_refs: List[str] = []
    case_ref_ranges: List[Tuple[int, int]] = []
    case_structures: List[Tuple[List[Dict], List[Tuple[str, Any]]]] = []

    for messages in messages_list:
        structured: List[Tuple[str, Any]] = []
        start = len(all_refs)

        for msg in messages:
            content = msg["content"]
            if not isinstance(content, list):
                structured.append((msg["role"], content))
                continue

            parts_raw: List[Any] = []
            for item in content:
                if item.get("type") == "text":
                    parts_raw.append({"type": "text", "text": item["text"]})
                elif item.get("type") == "image":
                    all_refs.append(item.get("image", ""))
                    parts_raw.append(_IMG_SENTINEL)
            structured.append((msg["role"], parts_raw))

        case_ref_ranges.append((start, len(all_refs)))
        case_structures.append((messages, structured))

    if all_refs:
        with ThreadPoolExecutor(max_workers=min(len(all_refs), 16)) as pool:
            all_images_loaded = list(pool.map(_open_image_ref, all_refs))
    else:
        all_images_loaded = []

    text_prompts: List[str] = []
    all_images_flat: List = []
    for (_messages, structured), (start, end) in zip(case_structures, case_ref_ranges):
        img_iter = iter(all_images_loaded[start:end])
        final_msgs: List[Dict] = []
        for role, content_or_parts in structured:
            if isinstance(content_or_parts, str):
                final_msgs.append({"role": role, "content": content_or_parts})
                continue
            parts = []
            for item in content_or_parts:
                if item is _IMG_SENTINEL:
                    all_images_flat.append(next(img_iter))
                    parts.append({"type": "image"})
                else:
                    parts.append(item)
            final_msgs.append({"role": role, "content": parts if parts else ""})
        text_prompts.append(
            _processor.apply_chat_template(final_msgs, tokenize=False, add_generation_prompt=True)
        )

    cpu_inputs = _processor(
        text=text_prompts,
        images=all_images_flat if all_images_flat else None,
        padding=True,
        return_tensors="pt",
    )
    return dict(cpu_inputs), int(cpu_inputs["input_ids"].shape[1])


def _generate_batch_from_inputs(
    inputs_gpu: Dict,
    padded_prompt_len: int,
    batch_size: int,
    temperature: float,
    max_tokens: int,
    seed: Optional[int] = None,
) -> List[str]:
    """run one local batched generate call and decode each row."""
    with torch.no_grad():
        if seed is not None:
            torch.manual_seed(seed)
        output_ids = _model.generate(
            **inputs_gpu,
            max_new_tokens=_clamp_max_tokens(max_tokens, _DEFAULT_BLOCKING_MAX_TOKENS),
            temperature=temperature if temperature > 0 else 1.0,
            top_p=0.9,
            do_sample=temperature > 0,
            stop_strings=["</tool_call>"],
            tokenizer=_processor.tokenizer,
        )
    return [
        _processor.tokenizer.decode(output_ids[i][padded_prompt_len:], skip_special_tokens=True)
        for i in range(batch_size)
    ]


def _update_batch_job_results(
    job: Dict,
    raw_results: List[Dict],
    lead_times: List[int],
    current: int,
) -> None:
    _n_ok = sum(1 for r in raw_results if r.get("infer_ok"))
    job["results"]["aggregated"]   = _aggregate_batch_results(raw_results, lead_times)
    job["results"]["lead_counts"]  = _count_batch_results_by_lead(raw_results, lead_times)
    job["results"]["n_cases_done"] = current
    job["results"]["n_cases_ok"]   = len(raw_results)
    job["results"]["success_rate"] = _n_ok / len(raw_results) if raw_results else 0.0
    job["raw_results"]             = raw_results


def _run_batch_eval_local_batched(
    job_id:      str,
    cases:       List[Dict],
    lead_times:  List[int],
    temperature: float        = 0.7,
    n_runs:      int          = 1,
    seed:        Optional[int] = None,
    max_tokens:  int          = _DEFAULT_BLOCKING_MAX_TOKENS,
) -> None:
    """
    Local AgentCast-VL batch evaluation path, aligned with scripts/infer_vlm_weights.py.
    CPU prefetch prepares maps/observations/processor tensors while the main thread runs
    GPU batch generate over bounded (init_time, lead_h) rows.
    """
    from weather_tools import (
        tool_evaluate, parse_inferred_weights,
        tool_render_maps, tool_build_observation, tool_build_vl_messages,
        KEY_VARS,
    )

    job = _batch_jobs[job_id]
    raw_results: List[Dict] = []
    total = len(cases) * len(lead_times)
    current = 0

    if _model is None:
        job["status"] = "error"
        job["error"] = "Local agentcast-vl model is not loaded"
        return

    infer_vars = set(KEY_VARS)
    batch_items: List[Tuple[str, datetime, int]] = []
    for case in cases:
        it_str = case["init_time"]
        it = datetime.strptime(it_str, "%Y%m%d%H")
        for lead_h in lead_times:
            batch_items.append((it_str, it, lead_h))
    chunks = [
        batch_items[i:i + _LOCAL_BATCH_MAX_ROWS]
        for i in range(0, len(batch_items), _LOCAL_BATCH_MAX_ROWS)
    ]
    _STOP = object()
    prefetch_q: queue.Queue = queue.Queue(maxsize=3)

    def _prefetch_worker() -> None:
        for chunk in chunks:
            if job["status"] == "cancelled":
                break

            good_cases: List[Tuple[str, datetime, int]] = []
            bad_cases: List[Tuple[str, int, str]] = []
            msgs_list: List[List[Dict]] = []
            n_images = 0
            t_weather0 = time.perf_counter()

            for it_str, it, lead_h in chunk:
                if job["status"] == "cancelled":
                    break
                try:
                    image_paths = tool_render_maps(it, lead_h)
                    obs_text, _ = tool_build_observation(it, lead_h)
                    if not obs_text:
                        bad_cases.append((it_str, lead_h, "empty_obs"))
                        continue
                    infer_image_paths = {
                        k: v for k, v in image_paths.items()
                        if k.split("/")[0] in infer_vars
                    }
                    n_images += len(infer_image_paths)
                    msgs_list.append(tool_build_vl_messages(infer_image_paths, obs_text))
                    good_cases.append((it_str, it, lead_h))
                except Exception as exc:
                    bad_cases.append((it_str, lead_h, str(exc)))

            weather_s = time.perf_counter() - t_weather0
            prep_stats = {
                "weather_s": weather_s,
                "processor_s": 0.0,
                "n_images": n_images,
                "n_rows": len(good_cases),
            }

            if not good_cases:
                prefetch_q.put(([], bad_cases, None, 0, prep_stats))
                continue

            try:
                t_proc0 = time.perf_counter()
                cpu_inputs, padded_len = _prepare_batch_inputs_cpu(msgs_list)
                prep_stats["processor_s"] = time.perf_counter() - t_proc0
                prefetch_q.put((good_cases, bad_cases, cpu_inputs, padded_len, prep_stats))
            except Exception as exc:
                bad_cases.extend((it_s, lh, f"processor: {exc}") for it_s, _it, lh in good_cases)
                prefetch_q.put(([], bad_cases, None, 0, prep_stats))

        prefetch_q.put(_STOP)

    prefetch_thread = threading.Thread(target=_prefetch_worker, daemon=True, name=f"batch-prefetch-{job_id}")
    prefetch_thread.start()
    job["log"].append(
        f"Local batched inference enabled: max_batch_rows={_LOCAL_BATCH_MAX_ROWS}, "
        f"batches={len(chunks)}, "
        f"max_tokens={_clamp_max_tokens(max_tokens, _DEFAULT_BLOCKING_MAX_TOKENS)}"
    )

    try:
        while True:
            item = prefetch_q.get()
            if item is _STOP:
                break
            if job["status"] == "cancelled":
                break

            if len(item) == 4:
                good_cases, bad_cases, cpu_inputs, padded_len = item
                prep_stats = {"weather_s": 0.0, "processor_s": 0.0, "n_images": 0, "n_rows": len(good_cases)}
            else:
                good_cases, bad_cases, cpu_inputs, padded_len, prep_stats = item

            for it_str, lead_h, err in bad_cases:
                current += 1
                job["progress"] = {"current": current, "total": total, "label": f"{it_str} +{lead_h}h"}
                job["log"].append(f"✗ {it_str} +{lead_h}h  preprocessing failed: {err}")
                _update_batch_job_results(job, raw_results, lead_times, current)

            if not good_cases or cpu_inputs is None:
                continue

            t_h2d0 = time.perf_counter()
            inputs_gpu = {k: v.to(_model_device, non_blocking=True) for k, v in cpu_inputs.items()}
            if torch.cuda.is_available() and getattr(_model_device, "type", None) == "cuda":
                torch.cuda.synchronize(_model_device)
            h2d_s = time.perf_counter() - t_h2d0
            batch_size = len(good_cases)
            job["log"].append(
                f"  batch rows={batch_size}, images={prep_stats.get('n_images', 0)}, "
                f"weather={prep_stats.get('weather_s', 0.0):.1f}s, "
                f"processor={prep_stats.get('processor_s', 0.0):.1f}s, h2d={h2d_s:.2f}s"
            )
            per_case_weights: List[List[Dict]] = [[] for _ in range(batch_size)]
            per_case_resp: List[str] = ["" for _ in range(batch_size)]

            gen_times: List[float] = []
            for run_idx in range(1, n_runs + 1):
                run_seed = None
                if temperature > 0:
                    run_seed = (seed + run_idx - 1) if seed is not None else None
                try:
                    if torch.cuda.is_available() and getattr(_model_device, "type", None) == "cuda":
                        torch.cuda.synchronize(_model_device)
                    t_gen0 = time.perf_counter()
                    raw_texts = _generate_batch_from_inputs(
                        inputs_gpu,
                        padded_len,
                        batch_size,
                        temperature,
                        max_tokens=max_tokens,
                        seed=run_seed,
                    )
                    if torch.cuda.is_available() and getattr(_model_device, "type", None) == "cuda":
                        torch.cuda.synchronize(_model_device)
                    gen_times.append(time.perf_counter() - t_gen0)
                except Exception as exc:
                    logger.warning("[batch_eval %s] batch generate run %d failed: %s",
                                   job_id, run_idx, exc, exc_info=True)
                    for it_str, _it, lead_h in good_cases:
                        job["log"].append(f"✗ {it_str} +{lead_h}h  batch generate failed: {exc}")
                    continue

                for idx, raw_text in enumerate(raw_texts):
                    per_case_resp[idx] = raw_text or per_case_resp[idx]
                    w = parse_inferred_weights(raw_text) if raw_text else None
                    if w:
                        per_case_weights[idx].append(w)

            if gen_times:
                job["log"].append(
                    f"  └ generate {len(gen_times)} run(s): "
                    f"mean={float(np.mean(gen_times)):.1f}s, "
                    f"total={float(np.sum(gen_times)):.1f}s"
                )

            t_eval0 = time.perf_counter()
            for idx, (it_str, it, lead_h) in enumerate(good_cases):
                if job["status"] == "cancelled":
                    break
                current += 1
                job["progress"] = {"current": current, "total": total, "label": f"{it_str} +{lead_h}h"}

                inferred_weights = _average_weights_from_runs(per_case_weights[idx])
                infer_ok = inferred_weights is not None
                if not infer_ok:
                    tail = repr(per_case_resp[idx][-80:]) if per_case_resp[idx] else "'empty response'"
                    job["log"].append(f"  └ {it_str} +{lead_h}h  {n_runs}inference runs all failed to parse; response tail: {tail}")

                try:
                    result = tool_evaluate(it, lead_h, inferred_weights=inferred_weights)
                except Exception as exc:
                    result = None
                    job["log"].append(f"✗ {it_str} +{lead_h}h  evaluate failed: {exc}")
                    logger.warning("[batch_eval %s] evaluate failed %s +%dh: %s",
                                   job_id, it_str, lead_h, exc, exc_info=True)

                if result:
                    raw_results.append({
                        "init_time":  it_str,
                        "lead_h":     lead_h,
                        "methods":    result,
                        "infer_ok":   infer_ok,
                        "n_attempts": n_runs,
                    })
                    flag = "✓" if infer_ok else "⚠"
                    run_label = f"({len(per_case_weights[idx])}/{n_runs}run average)"
                    job["log"].append(
                        f"{flag} {it_str} +{lead_h}h  "
                        f"{'weights parsed' if infer_ok else 'weight parsing failed'}  {run_label}"
                    )
                else:
                    from datetime import timedelta as _td
                    _vt = it + _td(hours=lead_h)
                    job["log"].append(
                        f"⊘ {it_str} +{lead_h}h"
                        f"  ERA5 missing(valid={_vt.strftime('%m-%d %HUTC')}), skipping"
                    )

                _update_batch_job_results(job, raw_results, lead_times, current)
            eval_s = time.perf_counter() - t_eval0
            job["log"].append(f"  └ evaluate/update {batch_size} rows: {eval_s:.1f}s")

        _update_batch_job_results(job, raw_results, lead_times, current)
        if job["status"] != "cancelled":
            job["status"] = "done"
        logger.info("[batch_eval/local-batched] %s %s: %d/%d cases OK",
                    job_id, job["status"], len(raw_results), total)
    except Exception as exc:
        job["status"] = "error"
        job["error"] = str(exc)
        logger.exception("[batch_eval/local-batched] job %s crashed", job_id)


def _run_batch_eval(
    job_id:      str,
    cases:       List[Dict],
    lead_times:  List[int],
    temperature: float        = 0.7,
    model:       str          = "agentcast-vl",
    n_runs:      int          = 1,
    seed:        Optional[int] = None,
    max_tokens:  int          = _DEFAULT_BLOCKING_MAX_TOKENS,
) -> None:
    """
    Background thread: render, infer, and evaluate each (init_time, lead_h), updating job status in real time.
    When n_runs > 1, infer each sample multiple times, average weights, then compute WRMSE.
    Incrementally write results to job["results"]["aggregated"]; the frontend receives live updates via SSE.
    """
    if model == "agentcast-vl":
        return _run_batch_eval_local_batched(
            job_id, cases, lead_times,
            temperature=temperature,
            n_runs=n_runs,
            seed=seed,
            max_tokens=max_tokens,
        )

    from weather_tools import tool_evaluate, parse_inferred_weights

    job = _batch_jobs[job_id]
    raw_results: List[Dict] = []
    total   = len(cases) * len(lead_times)
    current = 0

    try:
        for case in cases:
            if job["status"] == "cancelled":
                break
            it = datetime.strptime(case["init_time"], "%Y%m%d%H")

            for lead_h in lead_times:
                if job["status"] == "cancelled":
                    break
                current += 1
                job["progress"] = {
                    "current": current,
                    "total":   total,
                    "label":   f"{case['init_time']} +{lead_h}h",
                }

                try:
                    if n_runs <= 1:
                        # Single inference with existing retry logic
                        resp_text, inferred_weights, n_attempts, infer_ok = _infer_with_retry(
                            it, lead_h, temperature=temperature, model=model, seed=seed,
                            max_tokens=max_tokens,
                        )
                        if resp_text is None:
                            raise RuntimeError(
                                f"model inference returned no (model={model}, local model not loaded or external call failed)"
                            )
                        if not infer_ok:
                            _tail_repr = repr(resp_text[-80:]) if resp_text else "'empty response'"
                            job["log"].append(
                                f"  └ {n_attempts}attempts all failed to parse; response tail: {_tail_repr}"
                            )
                        run_label = f"({n_attempts}times)"
                    else:
                        # Multi-run inference plus averaged weights
                        run_weights: List[Dict] = []
                        n_ok_runs = 0
                        for run_idx in range(1, n_runs + 1):
                            try:
                                resp_text = _infer_weights_blocking(
                                    it, lead_h, temperature=temperature, model=model, seed=seed,
                                    max_tokens=max_tokens,
                                )
                                w = parse_inferred_weights(resp_text) if resp_text else None
                                if w:
                                    run_weights.append(w)
                                    n_ok_runs += 1
                            except Exception as run_exc:
                                logger.warning(
                                    "[batch_eval %s] Inference failed on run %d/%d %s +%dh: %s",
                                    job_id, run_idx, n_runs, case["init_time"], lead_h, run_exc,
                                )
                        inferred_weights = _average_weights_from_runs(run_weights)
                        infer_ok = n_ok_runs > 0
                        if not infer_ok:
                            job["log"].append(
                                f"  └ {n_runs}inference runs all failed {case['init_time']} +{lead_h}h"
                            )
                        run_label = f"({n_ok_runs}/{n_runs}run average)"

                    result = tool_evaluate(it, lead_h, inferred_weights=inferred_weights)

                    if result:
                        raw_results.append({
                            "init_time":  case["init_time"],
                            "lead_h":     lead_h,
                            "methods":    result,
                            "infer_ok":   infer_ok,
                            "n_attempts": n_runs if n_runs > 1 else n_attempts,
                        })
                        flag = "✓" if infer_ok else "⚠"
                        job["log"].append(
                            f"{flag} {case['init_time']} +{lead_h}h  "
                            f"{'weights parsed' if infer_ok else 'weight parsing failed'}"
                            f"  {run_label}"
                        )
                    else:
                        from datetime import timedelta as _td
                        _vt = it + _td(hours=lead_h)
                        job["log"].append(
                            f"⊘ {case['init_time']} +{lead_h}h"
                            f"  ERA5 missing(valid={_vt.strftime('%m-%d %HUTC')}), skipping"
                        )
                except Exception as exc:
                    job["log"].append(f"✗ {case['init_time']} +{lead_h}h  {exc}")
                    logger.warning("[batch_eval %s] %s +%dh failed: %s", job_id,
                                   case["init_time"], lead_h, exc, exc_info=True)

                # Update aggregated results after each step so the frontend can show live curve changes
                _n_ok = sum(1 for r in raw_results if r.get("infer_ok"))
                job["results"]["aggregated"]   = _aggregate_batch_results(raw_results, lead_times)
                job["results"]["n_cases_done"] = current
                job["results"]["n_cases_ok"]   = len(raw_results)
                job["results"]["success_rate"] = _n_ok / len(raw_results) if raw_results else 0.0
                job["raw_results"]             = raw_results

        # Final aggregation
        _n_ok = sum(1 for r in raw_results if r.get("infer_ok"))
        job["results"]["aggregated"]   = _aggregate_batch_results(raw_results, lead_times)
        job["results"]["n_cases_done"] = current
        job["results"]["n_cases_ok"]   = len(raw_results)
        job["results"]["success_rate"] = _n_ok / len(raw_results) if raw_results else 0.0
        job["raw_results"]             = raw_results

        if job["status"] != "cancelled":
            job["status"] = "done"
        logger.info("[batch_eval] %s %s: %d/%d cases OK",
                    job_id, job["status"], len(raw_results), total)
    except Exception as exc:
        job["status"] = "error"
        job["error"]  = str(exc)
        logger.exception("[batch_eval] job %s crashed", job_id)


# ─────────────────────────────────────────────────────────────────────────────
# External-model support — Call internal large models through llm_server.py as baselines
# ─────────────────────────────────────────────────────────────────────────────

def _refresh_external_models() -> None:
    """Refresh the external-model list from llm_server.py /v1/models, including vision flags."""
    global _external_models
    try:
        import httpx
        with httpx.Client(timeout=3.0) as _c:
            r = _c.get(f"{_llm_server_url}/models")
        r.raise_for_status()
        _external_models = {
            m["id"]: {"vision": bool(m.get("vision", True))}
            for m in r.json().get("data", [])
        }
        logger.info("[External models] refreshed: %s", list(_external_models.keys()))
    except Exception as exc:
        logger.warning("[External models] Unable to connect to llm_server (%s): %s", _llm_server_url, exc)


def _is_vision_model(model: str) -> bool:
    """Check whether the model supports visual inputs. Local and unknown models default to vision-capable."""
    if model == "agentcast-vl":
        return True
    return _external_models.get(model, {}).get("vision", True)


def _messages_to_openai(messages: List[Dict], include_images: bool = True) -> List[Dict]:
    """
    Convert file:// image items from tool_build_vl_messages into OpenAI-standard base64 format.
    Image order follows the canonical image_paths order and stays aligned with the SFT distribution.
    When include_images=False, skip all images for text-only models.
    """
    result = []
    for msg in messages:
        content = msg["content"]
        if isinstance(content, str):
            result.append({"role": msg["role"], "content": content})
            continue
        parts = []
        for item in content:
            if item.get("type") == "text":
                parts.append({"type": "text", "text": item["text"]})
            elif item.get("type") == "image" and include_images:
                img_ref = item.get("image", "")
                try:
                    img = PILImage.open(
                        img_ref[7:] if img_ref.startswith("file://") else img_ref
                    ).convert("RGB")
                    if img.width > _IMAGE_MAX_WIDTH:
                        img = img.resize(
                            (_IMAGE_MAX_WIDTH, int(img.height * _IMAGE_MAX_WIDTH / img.width)),
                            PILImage.LANCZOS,
                        )
                    buf = io.BytesIO()
                    img.save(buf, format="JPEG", quality=85)
                    b64str = base64.b64encode(buf.getvalue()).decode()
                    parts.append({
                        "type":      "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64str}"},
                    })
                except Exception as exc:
                    logger.warning("[messages_to_openai] Image encoding failed %s: %s", img_ref[:60], exc)
        result.append({"role": msg["role"], "content": parts if parts else ""})
    return result


def _stream_external_sse(
    messages:    List[Dict],
    model:       str,
    temperature: float = 0.7,
    max_tokens:  int   = 4096,
) -> Iterator[str]:
    """
    Call external models through llm_server.py with SSE streaming.
    Vision models receive base64 images; text models receive text only.
    """
    import httpx, json as _json

    openai_msgs = _messages_to_openai(messages, include_images=_is_vision_model(model))
    payload = {
        "model":       model,
        "messages":    openai_msgs,
        "stream":      True,
        "temperature": temperature,
        "max_tokens":  _clamp_max_tokens(max_tokens, 4096),
    }
    gen_id  = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    try:
        with httpx.Client(timeout=1200.0) as client:
            with client.stream("POST", f"{_llm_server_url}/chat/completions",
                               json=payload) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line.startswith("data: "):
                        continue
                    data = line[6:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        cdata = _json.loads(data)
                        delta_content = (
                            cdata.get("choices", [{}])[0]
                                 .get("delta", {})
                                 .get("content", "")
                        )
                        if delta_content:
                            chunk = {
                                "id": gen_id, "object": "chat.completion.chunk",
                                "created": created, "model": model,
                                "choices": [{"index": 0,
                                             "delta": {"content": delta_content},
                                             "finish_reason": None}],
                            }
                            yield f"data: {_json.dumps(chunk, ensure_ascii=False)}\n\n"
                    except Exception:
                        pass
    except Exception as exc:
        logger.error("[stream_external_sse] model=%s error: %s", model, exc)
        err_chunk = {
            "id": gen_id, "object": "chat.completion.chunk",
            "created": created, "model": model,
            "choices": [{"index": 0,
                         "delta": {"content": f"\n[ERROR: {exc}]"},
                         "finish_reason": None}],
        }
        yield f"data: {_json.dumps(err_chunk)}\n\n"

    yield f"data: {_json.dumps({'id': gen_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]})}\n\n"
    yield "data: [DONE]\n\n"


def _infer_external_blocking(
    messages:    List[Dict],
    model:       str,
    temperature: float = 0.7,
    max_tokens:  int   = _DEFAULT_BLOCKING_MAX_TOKENS,
) -> str:
    """
    Call external models through llm_server.py in blocking mode for batch-evaluation workers.
    Raise detailed exceptions on failure; _infer_with_retry catches them and records them in the batch log.
    """
    import httpx
    openai_msgs = _messages_to_openai(messages, include_images=_is_vision_model(model))
    payload = {
        "model":       model,
        "messages":    openai_msgs,
        "temperature": temperature,
        "max_tokens":  _clamp_max_tokens(max_tokens, _DEFAULT_BLOCKING_MAX_TOKENS),
    }
    try:
        with httpx.Client(timeout=1200.0) as _c:
            r = _c.post(f"{_llm_server_url}/chat/completions", json=payload)
    except httpx.TimeoutException:
        raise RuntimeError(f"[{model}] request timed out after 1200s; backend did not respond")
    except httpx.ConnectError as exc:
        raise RuntimeError(f"[{model}] Unable to connect to llm_server ({_llm_server_url}): {exc}")

    if not r.is_success:
        # Try to extract error details returned by the backend
        try:
            detail = r.json().get("detail") or r.text[:400]
        except Exception:
            detail = r.text[:400]
        raise RuntimeError(f"[{model}] llm_server returned HTTP {r.status_code}: {detail}")

    try:
        content = r.json()["choices"][0]["message"]["content"]
    except (KeyError, IndexError, ValueError) as exc:
        raise RuntimeError(f"[{model}] response parsing failed: {exc}  body={r.text[:200]}")

    return content


# ─────────────────────────────────────────────────────────────────────────────
# FastAPI application
# ─────────────────────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    app = FastAPI(title="AgentCast VL evaluationdashboard", version="1.0.0")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── health check ──────────────────────────────────────────────────────────
    @app.get("/health")
    def health():
        loaded = _model is not None
        return {
            "status": "ok" if loaded else "loading",
            "model":  _model_tag,
            "device": str(_model_device) if loaded else "N/A",
        }

    # ── Available model list ──────────────────────────────────────────────────────
    @app.get("/api/models")
    def api_list_models():
        """List the local model plus external models available through llm_server.py."""
        _refresh_external_models()
        models = [{
            "id":        "agentcast-vl",
            "type":      "local",
            "vision":    True,
            "available": _model is not None,
        }]
        for mid, info in _external_models.items():
            models.append({
                "id":        mid,
                "type":      "external",
                "vision":    info.get("vision", True),
                "available": True,
            })
        return JSONResponse({"models": models})

    # ── evaluation dashboard UI ─────────────────────────────────────────────────────
    @app.get("/", response_class=HTMLResponse)
    @app.get("/eval", response_class=HTMLResponse)
    def eval_ui():
        if not _EVAL_HTML.exists():
            raise HTTPException(404, "eval.html not found")
        from env.config import KEY_VARS as _kv, ALL_MODELS as _am
        html = _EVAL_HTML.read_text(encoding="utf-8")
        # Inject training-side KEY_VARS / ALL_MODELS into the frontend so training changes propagate automatically
        injection = (
            f'<script>'
            f'window.__SERVER_KEY_VARS = {json.dumps(_kv)};'
            f'window.__SERVER_ALL_MODELS = {json.dumps(list(_am))};'
            f'</script>\n'
        )
        html = html.replace('</head>', injection + '</head>', 1)
        return HTMLResponse(html, headers={"Cache-Control": "no-store"})

    # ────────────────────────────────────────────────────────────────────
    # Evaluation API
    # ────────────────────────────────────────────────────────────────────

    @app.get("/api/cases")
    def api_cases(refresh: bool = Query(False, description="force rebuilding the directory index")):
        """Scan NC files and return available cases. When refresh=true, ignore the cache and rebuild the index."""
        from weather_tools import tool_scan_cases
        try:
            cases = tool_scan_cases(force_refresh=refresh)
            return JSONResponse({"cases": cases})
        except Exception as exc:
            logger.exception("api_cases exception")
            raise HTTPException(500, str(exc))

    @app.get("/api/cases/{it}/leads")
    def api_leads(it: str):
        """Lazy-load available lead times for an init_time; the first call scans NC directories."""
        from weather_tools import get_forecast_cache
        init_time = _parse_init_time(it)
        fc = get_forecast_cache()
        avail_models = fc.get_available_models(init_time)
        if not avail_models:
            raise HTTPException(404, f"No model data: {it}")
        lead_times = fc.get_lead_times(avail_models[0], init_time)
        return JSONResponse({"init_time": it, "lead_times": lead_times, "models": avail_models})

    @app.get("/api/cases/{it}/{lh}/maps")
    def api_maps(
        it: str,
        lh: int,
        force: bool = Query(False, description="force rerendering"),
    ):
        """
        Render forecast maps or load them from cache.
        Return {image_keys: [...], base_url: "..."}.
        """
        from weather_tools import tool_render_maps
        init_time = _parse_init_time(it)
        try:
            image_paths = tool_render_maps(init_time, lh, force_rerender=force)
        except Exception as exc:
            logger.exception("api_maps exception")
            raise HTTPException(500, str(exc))
        if not image_paths:
            raise HTTPException(404, f"No available forecast: {it} +{lh}h")
        return JSONResponse({
            "image_keys": list(image_paths.keys()),   # canonical order from render_var_images
            "count":      len(image_paths),
        })

    @app.get("/api/cases/{it}/{lh}/maps/img/{var}/{filename}")
    def api_map_image(it: str, lh: int, var: str, filename: str):
        """Return a forecast-map PNG file directly."""
        from weather_tools import IMG_CACHE_DIR
        init_str = it  # already YYYYMMDDHH
        img_path = IMG_CACHE_DIR / f"{init_str}_{lh:03d}" / f"{var}_{filename}"
        if not img_path.exists():
            raise HTTPException(404, f"Image does not exist: {img_path}")
        return FileResponse(str(img_path), media_type="image/png")

    @app.get("/api/cases/{it}/{lh}/observation")
    def api_observation(it: str, lh: int):
        """Build observable text and return the image list used for VLM inference."""
        from weather_tools import tool_build_observation, tool_render_maps, KEY_VARS
        init_time = _parse_init_time(it)
        try:
            obs_text, models = tool_build_observation(init_time, lh)
        except Exception as exc:
            logger.exception("api_observation exception")
            raise HTTPException(500, str(exc))
        if not obs_text:
            raise HTTPException(404, f"No available forecast: {it} +{lh}h")

        # Fetch the exact image paths used by VLM inference without rendering; list only
        infer_vars = set(KEY_VARS)
        try:
            image_paths = tool_render_maps(init_time, lh)
            infer_images = [
                # Iterate in the canonical render_var_images order, exactly matching tool_build_vl_messages inference order
                {"key": k, "url": f"/api/cases/{it}/{lh}/maps/img/{k}.png"}
                for k, v in image_paths.items()
                if k.split("/")[0] in infer_vars and v
            ]
        except Exception:
            infer_images = []

        # System prompt (static and exactly aligned with training)
        system_prompt = ""
        try:
            from scripts.prepare_sft_from_real_forecasts import build_system_prompt
            system_prompt = build_system_prompt()
        except Exception:
            pass

        return JSONResponse({
            "observation": obs_text,
            "models": models,
            "infer_images": infer_images,
            "infer_vars": list(KEY_VARS),
            "system_prompt": system_prompt,
        })

    @app.post("/api/cases/{it}/{lh}/infer")
    def api_infer(
        it:          str,
        lh:          int,
        temperature: float        = Query(0.7),
        max_tokens:  int          = Query(_DEFAULT_SSE_MAX_TOKENS),
        model:       str          = Query("agentcast-vl"),
        seed:        Optional[int] = Query(None),
    ):
        """
        VLM/LLM inference: render maps, build observation text, then stream inference.
        model="agentcast-vl" → local model; other values → external models through llm_server.py.
        Return SSE stream (OpenAI chat.completion.chunk format).
        """
        from weather_tools import (
            tool_render_maps, tool_build_observation, tool_build_vl_messages,
            KEY_VARS,
        )
        init_time = _parse_init_time(it)

        try:
            image_paths = tool_render_maps(init_time, lh)
            obs_text, _models = tool_build_observation(init_time, lh)
        except Exception as exc:
            logger.exception("api_infer preparation exception")
            raise HTTPException(500, str(exc))

        if not obs_text:
            raise HTTPException(404, f"No available forecast: {it} +{lh}h")

        infer_vars = set(KEY_VARS)
        infer_image_paths = {k: v for k, v in image_paths.items()
                             if k.split("/")[0] in infer_vars}
        messages = tool_build_vl_messages(infer_image_paths, obs_text)

        sse_headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}

        if model == "agentcast-vl":
            if _model is None:
                raise HTTPException(503, "Local agentcast-vl model is not loaded")
            return StreamingResponse(
                _stream_vl_sse(messages, max_tokens=max_tokens, temperature=temperature, seed=seed),
                media_type="text/event-stream",
                headers=sse_headers,
            )
        else:
            return StreamingResponse(
                _stream_external_sse(
                    messages, model, temperature,
                    _clamp_max_tokens(max_tokens, _DEFAULT_SSE_MAX_TOKENS),
                ),
                media_type="text/event-stream",
                headers=sse_headers,
            )

    @app.post("/api/cases/{it}/{lh}/multi_infer")
    async def api_multi_infer(
        it:          str,
        lh:          int,
        n_runs:      int          = Query(3),
        temperature: float        = Query(0.7),
        model:       str          = Query("agentcast-vl"),
        seed:        Optional[int] = Query(None),
        max_tokens:  int          = Query(_DEFAULT_SSE_MAX_TOKENS),
    ):
        """
        Multi-run inference: run n_runs times, stream weights and WRMSE for each run, then emit averaged weights and the full evaluation.
        """
        init_time = _parse_init_time(it)
        if not (1 <= n_runs <= 10):
            raise HTTPException(400, "n_runs must be in [1, 10] range")
        sse_headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        return StreamingResponse(
            _multi_infer_sse(
                init_time, lh, n_runs, temperature, model,
                seed=seed,
                max_tokens=_clamp_max_tokens(max_tokens, _DEFAULT_SSE_MAX_TOKENS),
            ),
            media_type="text/event-stream",
            headers=sse_headers,
        )

    @app.get("/api/cases/{it}/{lh}/optimal_weights")
    def api_optimal_weights(it: str, lh: int):
        """compute ERA5 offline oracle weights (requires ERA5 truthavailable)."""
        from weather_tools import tool_compute_optimal_weights
        init_time = _parse_init_time(it)
        try:
            weights = tool_compute_optimal_weights(init_time, lh)
        except Exception as exc:
            logger.exception("api_optimal_weights exception")
            raise HTTPException(500, str(exc))
        if weights is None:
            raise HTTPException(404, "ERA5 truthnot available, cannotcomputeoracle weights")
        return JSONResponse({"optimal_weights": weights})

    @app.post("/api/cases/{it}/{lh}/render_blend")
    async def api_render_blend(it: str, lh: int, request: Request):
        """
        renderweighted blended forecast field PNG.
        Request body: {"weights_by_var": {var: {model: weight}}, "label": "inferred"|"optimal"}
        """
        from weather_tools import tool_render_blend_map
        init_time = _parse_init_time(it)
        try:
            body = await request.json()
            weights_by_var = body.get("weights_by_var", {})
            label = str(body.get("label", "blend"))
        except Exception:
            raise HTTPException(400, "Invalid request body")
        if not weights_by_var:
            raise HTTPException(400, "weights_by_var cannot be empty")
        try:
            image_paths = tool_render_blend_map(init_time, lh, weights_by_var, label)
        except Exception as exc:
            logger.exception("api_render_blend exception")
            raise HTTPException(500, str(exc))
        return JSONResponse({"image_keys": sorted(image_paths.keys()), "count": len(image_paths)})

    # ─── Batch-evaluation API ────────────────────────────────────────────────────────

    @app.post("/api/batch_eval/start")
    async def api_batch_start(request: Request):
        """
        start a batch-evaluation job.
        Request body: {start: "YYYYMMDDHH", end: "YYYYMMDDHH", lead_times: [24, 48, ...]}
        Return:   {job_id, n_cases, lead_times}
        """
        from weather_tools import tool_scan_cases
        try:
            body        = await request.json()
            start_str   = str(body.get("start", ""))
            end_str     = str(body.get("end",   ""))
            lead_times  = [int(x) for x in body.get("lead_times", [24, 48, 72, 120, 168, 240])]
            init_hours  = [int(x) for x in body.get("init_hours", [0, 12])]
            temperature = float(body.get("temperature", 0.7))
            model       = str(body.get("model", "agentcast-vl"))
            n_runs      = max(1, min(10, int(body.get("n_runs", 1))))
            max_tokens  = _clamp_max_tokens(body.get("max_tokens", _DEFAULT_BLOCKING_MAX_TOKENS),
                                             _DEFAULT_BLOCKING_MAX_TOKENS)
            seed_val    = body.get("seed", None)
            seed        = int(seed_val) if seed_val is not None else None
        except Exception:
            raise HTTPException(400, "Invalid request body")

        if not start_str or not end_str:
            raise HTTPException(400, "start and end are required in YYYYMMDDHH format")
        try:
            start_dt = datetime.strptime(start_str, "%Y%m%d%H")
            end_dt   = datetime.strptime(end_str,   "%Y%m%d%H")
        except ValueError:
            raise HTTPException(400, "Invalid date format; expected YYYYMMDDHH")
        if start_dt > end_dt:
            raise HTTPException(400, "start must be earlier than end")
        if not init_hours:
            raise HTTPException(400, "Select at least one initialization hour")

        init_hours_set = set(init_hours)
        all_cases = tool_scan_cases()
        cases = [c for c in all_cases
                 if start_dt <= datetime.strptime(c["init_time"], "%Y%m%d%H") <= end_dt
                 and datetime.strptime(c["init_time"], "%Y%m%d%H").hour in init_hours_set]
        if not cases:
            raise HTTPException(404, f"No available cases in the selected time range: {start_str}–{end_str}")

        job_id = uuid.uuid4().hex[:12]
        job: Dict = {
            "status":      "running",
            "progress":    {"current": 0, "total": len(cases) * len(lead_times), "label": ""},
            "results":     {"aggregated": {}, "lead_counts": {},
                            "n_cases_done": 0, "n_cases_ok": 0,
                            "success_rate": 0.0},
            "raw_results": [],
            "log":         [f"start: {len(cases)} initialization times"
                            f" (initialization hours: {', '.join(f'{h:02d}Z' for h in sorted(init_hours))})"
                            f" × {len(lead_times)} lead times"
                            f" = {len(cases) * len(lead_times)} times{'evaluations' if n_runs <= 1 else f'samples (per sample x {n_runs} inference-run average)'}"
                            f"  model={model}  temperature={temperature}"
                            f"  max_tokens={max_tokens}"
                            + (f"  max_batch_rows={_LOCAL_BATCH_MAX_ROWS}" if model == "agentcast-vl" else "")
                            + (f"  seed={seed}" if seed is not None else "")],
            "error":       None,
            "temperature": temperature,
            "model":       model,
            "start_str":   start_str,
            "end_str":     end_str,
        }
        _batch_jobs[job_id] = job

        t = threading.Thread(
            target=_run_batch_eval,
            args=(job_id, cases, sorted(lead_times)),
            kwargs={
                "temperature": temperature,
                "model": model,
                "n_runs": n_runs,
                "seed": seed,
                "max_tokens": max_tokens,
            },
            daemon=True,
        )
        t.start()
        logger.info("[batch_eval] started %s: %d cases × %d lead_times",
                    job_id, len(cases), len(lead_times))
        return JSONResponse({
            "job_id":     job_id,
            "n_cases":    len(cases),
            "lead_times": sorted(lead_times),
        })

    @app.get("/api/batch_eval/{job_id}/stream")
    def api_batch_stream(job_id: str):
        """SSE progressstream: push every 2 seconds {type, status, progress, new_logs, results}."""
        if job_id not in _batch_jobs:
            raise HTTPException(404, f"not foundjob: {job_id}")

        def _gen():
            last_log_idx = 0
            while True:
                job = _batch_jobs.get(job_id)
                if not job:
                    break
                new_logs = job["log"][last_log_idx:]
                last_log_idx = len(job["log"])
                payload = {
                    "type":     "progress",
                    "status":   job["status"],
                    "progress": job["progress"],
                    "new_logs": new_logs,
                    "results":  job["results"],
                }
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                if job["status"] in ("done", "cancelled", "error"):
                    break
                time.sleep(2.0)

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/batch_eval/{job_id}/status")
    def api_batch_status(job_id: str, since: int = Query(0)):
        """
        Polling endpoint: Return the currentjobstatussnapshot.
        When since=N, return only new logs after entry N for incremental frontend updates.
        """
        job = _batch_jobs.get(job_id)
        if not job:
            # Return terminal status instead of 404 so older frontends can stop polling on status=='error'
            return JSONResponse({
                "type":      "progress",
                "status":    "error",
                "model":     "unknown",
                "progress":  {"current": 0, "total": 1, "label": "job does not exist (server restarted)"},
                "new_logs":  ["[server restarted, job record lost, please start a new evaluation]"],
                "log_total": 1,
                "results":   {"aggregated": {}, "lead_counts": {},
                              "n_cases_done": 0, "n_cases_ok": 0, "success_rate": 0},
            })
        return JSONResponse({
            "type":      "progress",
            "status":    job["status"],
            "model":     job.get("model", "unknown"),
            "progress":  job["progress"],
            "new_logs":  job["log"][since:],
            "log_total": len(job["log"]),
            "results":   job["results"],
        })

    @app.post("/api/batch_eval/{job_id}/cancel")
    def api_batch_cancel(job_id: str):
        """cancel a running batch-evaluation job."""
        job = _batch_jobs.get(job_id)
        if not job:
            raise HTTPException(404, f"not foundjob: {job_id}")
        if job["status"] == "running":
            job["status"] = "cancelled"
        return JSONResponse({"status": job["status"]})

    @app.get("/api/batch_eval/{job_id}/export_excel")
    def api_batch_export_excel(job_id: str):
        """Export batch-evaluation results to Excel (Sheet1: per-case details; Sheet2: lead-time skill curve)."""
        job = _batch_jobs.get(job_id)
        if not job:
            raise HTTPException(404, f"not foundjob: {job_id}")
        raw_results = job.get("raw_results", [])
        if not raw_results:
            raise HTTPException(404, "No exportable data yet; evaluation has not produced valid results")
        model      = job.get("model", "unknown")
        start_str  = job.get("start_str", "")
        end_str    = job.get("end_str", "")
        lead_times = sorted({r["lead_h"] for r in raw_results})
        try:
            xlsx_bytes = _build_excel_workbook(raw_results, lead_times, model)
        except Exception as exc:
            logger.exception("export_excel exception")
            raise HTTPException(500, str(exc))
        filename = f"batch_eval_{model}_{start_str}_{end_str}.xlsx"
        return Response(
            content=xlsx_bytes,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.post("/api/cases/{it}/{lh}/evaluate")
    async def api_evaluate(it: str, lh: int, request: Request):
        """
        compute WRMSE metrics (equal-weight baseline, individual models, inferred weights, oracle weights).
        Request body (optional): {"inferred_weights": {var: {model: weight}}}
        """
        from weather_tools import tool_evaluate
        init_time = _parse_init_time(it)

        inferred_weights: Optional[Dict] = None
        try:
            body = await request.json()
            inferred_weights = body.get("inferred_weights") if isinstance(body, dict) else None
        except Exception:
            pass  # empty or invalid body — no inferred weights

        # Validate: per_var_weights values must be dicts {model: weight}.
        if isinstance(inferred_weights, dict):
            first_val = next(iter(inferred_weights.values()), None)
            if not isinstance(first_val, dict):
                raise HTTPException(
                    422,
                    f"weightsformatError: weights for each variableshould be {{model: weight}} dictionary, "
                    f"but received {type(first_val).__name__} (model output {len(first_val) if hasattr(first_val, '__len__') else '?'} values instead of namedweights, modelhas not converged)"
                )

        try:
            results = tool_evaluate(init_time, lh, inferred_weights=inferred_weights)
        except Exception as exc:
            logger.exception("api_evaluate exception")
            raise HTTPException(500, str(exc))
        if results is None:
            raise HTTPException(404, "ERA5 truthnot available, cannotCompute WRMSE")
        return JSONResponse({"metrics": results})

    # ── AI weather assistant chat API ────────────────────────────────────────────────────

    @app.post("/api/chat")
    async def api_chat(request: Request):
        """
        AI weather assistant chat (SSE streaming).
        Request body: {"messages": [...], "model": str, "temperature": float, "max_tokens": int}
        messages use the OpenAI standard format (plain text, role/content field).
        model="agentcast-vl" → local model; other values → external models through llm_server.py.
        """
        try:
            body        = await request.json()
            messages    = list(body.get("messages", []))
            model       = str(body.get("model", "agentcast-vl"))
            temperature = float(body.get("temperature", 0.7))
            max_tokens  = int(body.get("max_tokens", 4096))
        except Exception:
            raise HTTPException(400, "Invalid request body")

        if not messages:
            raise HTTPException(400, "messages cannot be empty")

        sse_headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}

        if model == "agentcast-vl":
            if _model is None:
                raise HTTPException(503, "Local agentcast-vl model is not loaded")
            return StreamingResponse(
                _stream_vl_sse(messages, max_tokens=max_tokens, temperature=temperature),
                media_type="text/event-stream",
                headers=sse_headers,
            )
        else:
            return StreamingResponse(
                _stream_external_sse(messages, model, temperature, max_tokens),
                media_type="text/event-stream",
                headers=sse_headers,
            )

    return app


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    import os
    import signal
    import uvicorn

    parser = argparse.ArgumentParser(description="AgentCast VL evaluation dashboard service")
    parser.add_argument("--base-model", default=_CFG_BASE_MODEL)
    parser.add_argument("--processor",  default=None,
                        help="Processor/tokenizer directory (defaults to the same path as --base-model same path)."
                             "when a full-finetune step checkpoint lacks tokenizer files, "
                             "pass the base model path, for example models/Qwen3.5-9B")
    parser.add_argument("--lora",       default=None)
    parser.add_argument("--no-merge-lora", action="store_true")
    parser.add_argument("--no-model",   action="store_true",
                        help="skip loading the local model (use only the external LLM service)")
    parser.add_argument("--port",           type=int, default=_CFG_PORT)
    parser.add_argument("--host",           default="0.0.0.0")
    parser.add_argument("--attn",           default="auto",
                        choices=["auto", "flash_attention_2", "sdpa", "eager"],
                        help="Attention backend for local model. auto prefers flash_attention_2 then sdpa.")
    parser.add_argument("--llm-server-url", default=_CFG_LLM_SERVER_URL,
                        help="llm_server.py proxy URL, used to call external baseline models")
    args = parser.parse_args()

    # Write  the external-model proxy URL into the global variable
    import eval_app as _self
    _self._llm_server_url = args.llm_server_url
    _refresh_external_models()

    import threading as _threading

    def _force_exit(sig, frame):
        logger.info("received signal %s, force exit", sig)
        os._exit(0)

    signal.signal(signal.SIGINT,  _force_exit)
    signal.signal(signal.SIGTERM, _force_exit)

    # ── start uvicorn first, UI is immediately available; then load the model in the background (so the browser can connect while the model is loading)
    app = create_app()
    _t = _threading.Thread(
        target=uvicorn.run,
        kwargs=dict(app=app, host=args.host, port=args.port, log_level="info"),
        daemon=True,
    )
    _t.start()
    logger.info("Service started: http://%s:%d/eval", args.host, args.port)

    if not args.no_model:
        load_model(
            base_model_path=args.base_model,
            lora_path=args.lora,
            merge_lora=not args.no_merge_lora,
            processor_path=args.processor,
            attn_impl=args.attn,
        )
    else:
        logger.info("--no-model: Skipping local model loading; using external LLM service only")

    _t.join()   # block the main thread; SIGINT triggers _force_exit → os._exit(0)
