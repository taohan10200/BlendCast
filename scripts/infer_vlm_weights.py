"""
scripts/infer_vlm_weights.py
============================
Run a trained AgentCast VLM in batch and write ensemble weights from each inference to JSONL.

Workflow
--------
1. load the VLM checkpoint (using the same loading path as serve/start_eval.sh)
2. for each (init_time, lead_h): 
   a. tool_render_maps        — render forecast maps (fully aligned with SFT training)
   b. tool_build_observation  — build text observation (ForecastCache → EnsembleDiagnostics)
   c. tool_build_vl_messages  — combine images and text into inference messages
   d. model.generate() × N   — Sampling N times (--n-samples)
   e. parse_inferred_weights  — parse <tool_call> and extract per_var_weights
3. write one JSONL record for each successful inference (including sample_id)
   → file supports resume append , completed records are skipped automatically

use with eval/eval_vlm.py for ablation experiments::

    # generate temperature=0.7 , 5 sample weight file
    python scripts/infer_vlm_weights.py \\
        --checkpoint checkpoints/sft_full_qwen3.5_9B_vl/checkpoint-2600 \\
        --processor  models/Qwen3.5-9B \\
        --temperature 0.7 \\
        --n-samples   5 \\
        --gpu         2 \\
        --init-start  20250101 --init-end 20251231 \\
        --output      data/agentcast_ckpt2600_t0.7_n5.jsonl

    # Ablation: compare inference counts (n=1 vs n=3 vs n=5)
    python eval/eval_vlm.py \\
        --configs \\
            n1:data/agentcast_ckpt2600_t0.7_n5.jsonl:1 \\
            n3:data/agentcast_ckpt2600_t0.7_n5.jsonl:3 \\
            n5:data/agentcast_ckpt2600_t0.7_n5.jsonl:5 \\
        --output results/nsample_ablation.csv

    # Ablation: compare temperature
    python eval/eval_vlm.py \\
        --configs \\
            t0.3:data/agentcast_ckpt2600_t0.3.jsonl \\
            t0.7:data/agentcast_ckpt2600_t0.7.jsonl \\
            t1.0:data/agentcast_ckpt2600_t1.0.jsonl \\
        --output results/temperature_ablation.csv

JSONL record format (compatible with eval_vlm.py)::

    {"meta": {"init_time": "2025060200", "lead_h": 24,
              "temperature": 0.7, "sample_id": 0,
              "checkpoint": "...", "per_var_weights": {...}}}
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import queue
import sys
import threading
import time
from collections import OrderedDict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from tqdm import tqdm

# ── sys.path: repo root + serve/ (weather_tools lives there) ─────────────────
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SERVE_DIR = _REPO_ROOT / "serve"
for _p in [str(_REPO_ROOT), str(_SERVE_DIR)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from configs.path_config import FORECAST_ROOT, TRAIN_OUTPUT_DIR, BASE_MODEL_PATH
from env.config import ALL_MODELS, KEY_VARS
from env.forecast_cache import ForecastCache

logger = logging.getLogger(__name__)

# ── Global model state (mirrors eval_app.py pattern) ─────────────────────────
_model        = None
_processor    = None
_model_device = None
_IMAGE_MAX_WIDTH = 420   # aligned with eval_app.py and SFT training


# ── model loading (same as eval_app.py load_model()) ───────────────────────────────

def load_model(
    base_model_path: str,
    lora_path:       Optional[str] = None,
    processor_path:  Optional[str] = None,
    merge_lora:      bool = True,
) -> None:
    global _model, _processor, _model_device
    import torch
    from transformers import AutoProcessor
    from configs.model_loading import vision_model_auto_class

    _proc_src = processor_path or base_model_path
    logger.info("Loading processor: %s", _proc_src)
    _processor = AutoProcessor.from_pretrained(
        _proc_src,
        min_pixels=128 * 256,
        max_pixels=256 * 512,
    )
    if _processor.tokenizer.pad_token is None:
        _processor.tokenizer.pad_token = _processor.tokenizer.eos_token
    _processor.tokenizer.padding_side = "left"   # batch generate requires left padding

    try:
        import flash_attn  # noqa: F401
        _attn_impl = "flash_attention_2"
    except ImportError:
        _attn_impl = "sdpa"
    logger.info("Loading model: %s  (attn=%s)", base_model_path, _attn_impl)
    _model = vision_model_auto_class(base_model_path).from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation=_attn_impl,
    )

    if lora_path and Path(lora_path).exists():
        logger.info("Loading LoRA: %s", lora_path)
        from peft import PeftModel
        _model = PeftModel.from_pretrained(_model, lora_path)
        if merge_lora:
            _model = _model.merge_and_unload()
            logger.info("LoRA merged")
    elif lora_path:
        logger.warning("LoRA path not found, skipping: %s", lora_path)

    _model.eval()

    # Patch _validate_model_kwargs (same as eval_app.py)
    _model_cls = type(_model)
    _orig_validate = _model_cls._validate_model_kwargs
    _VL_EXTRA = frozenset({"mm_token_type_ids", "pixel_values", "image_grid_thw"})

    def _vl_aware_validate(self, model_kwargs: dict) -> None:
        _orig_validate(self, {k: v for k, v in model_kwargs.items() if k not in _VL_EXTRA})

    _model_cls._validate_model_kwargs = _vl_aware_validate

    _model_device = next(_model.parameters()).device
    logger.info("model ready on device: %s", _model_device)

    if _model_device.type == "cpu" and torch.cuda.is_available():
        free_gb = torch.cuda.mem_get_info(0)[0] / 1024 ** 3
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "not set")
        raise RuntimeError(
            f"model loaded on CPU — GPU OOM? "
            f"(CUDA_VISIBLE_DEVICES={cvd}, free {free_gb:.1f} GB)"
        )


# ── Single-case VLM inference ─────────────────────────────────────────────────

def _load_pil_images(messages: List[Dict]):
    """
    Load PIL images from messages in parallel , aligned with train_agent.py VLDataCollator._load_images: 
    - ThreadPoolExecutor(max_workers=16) parallel reads , vepfs per image on network FS ~27ms , 
      32 images serial ~860ms → parallel ~110ms
    - resize proportionally to width ≤ 420px (LANCZOS) , aligned with training (~100 tokens/image)
    - on failure, return a 224x224 gray placeholder , keeps <image> token count aligned with placeholder count
    """
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image as PILImage

    # first pass: scan message structure , collect image paths and their positions in parts
    proc_msgs: List[Dict] = []
    img_paths: List[str] = []          # in occurrence order
    # use a sentinel to mark image parts
    _IMG_SENTINEL = object()
    structured: List[List] = []        # parts for each message, with sentinel at image positions

    for msg in messages:
        content = msg["content"]
        if not isinstance(content, list):
            proc_msgs.append({"role": msg["role"], "content": content})
            structured.append(None)
            continue
        parts_raw = []
        for item in content:
            if item.get("type") == "text":
                parts_raw.append({"type": "text", "text": item["text"]})
            elif item.get("type") == "image":
                ref = item.get("image", "")
                path = ref[7:] if ref.startswith("file://") else ref
                img_paths.append(path)
                parts_raw.append(_IMG_SENTINEL)
        structured.append(parts_raw)

    # second pass: load all images in parallel (order is guaranteed by map() , same as train_agent.py)
    def _open_one(path: str):
        from PIL import Image as _PIL
        try:
            img = _PIL.open(path).convert("RGB")
            if img.width > _IMAGE_MAX_WIDTH:
                img = img.resize(
                    (_IMAGE_MAX_WIDTH, int(img.height * _IMAGE_MAX_WIDTH / img.width)),
                    _PIL.LANCZOS,
                )
            return img
        except Exception as exc:
            logger.warning("Image load failed %s: %s → placeholder", str(path)[:60], exc)
            return _PIL.new("RGB", (224, 224), (128, 128, 128))

    if img_paths:
        n_workers = min(len(img_paths), 16)
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            loaded = list(pool.map(_open_one, img_paths))
    else:
        loaded = []

    # third pass: fill loaded images back into message structure
    all_images: List = []
    img_iter = iter(loaded)
    for msg, parts_raw in zip(messages, structured):
        if parts_raw is None:
            continue
        parts = []
        for item in parts_raw:
            if item is _IMG_SENTINEL:
                img = next(img_iter)
                all_images.append(img)
                parts.append({"type": "image"})
            else:
                parts.append(item)
        proc_msgs.append({"role": msg["role"], "content": parts if parts else ""})

    return proc_msgs, all_images


def _prepare_inputs_cpu(messages: List[Dict]) -> Tuple[Dict, int]:
    """
    CPU-only stage: image loading + processor encoding → CPU tensor dictionary.
    does not perform CUDA operations , safe to call from a background thread , in parallel with main-thread GPU generate.
    """
    proc_msgs, all_images = _load_pil_images(messages)
    text_prompt = _processor.apply_chat_template(
        proc_msgs, tokenize=False, add_generation_prompt=True,
    )
    cpu_inputs = _processor(
        text=[text_prompt],
        images=all_images if all_images else None,
        return_tensors="pt",
    )
    prompt_len = cpu_inputs["input_ids"].shape[1]
    return dict(cpu_inputs), prompt_len


def prepare_inputs(messages: List[Dict]) -> Tuple[Dict, int]:
    """convenience wrapper: CPU encoding + GPU transfer (used by single-run calls)."""
    cpu_inputs, prompt_len = _prepare_inputs_cpu(messages)
    inputs_gpu = {k: v.to(_model_device) for k, v in cpu_inputs.items()}
    return inputs_gpu, prompt_len


def _prepare_batch_inputs_cpu(messages_list: List[List[Dict]]) -> Tuple[Dict, int]:
    """
    Batch CPU preprocessing: pack multiple case messages into a left-padded batch.
    load images for all cases in one ThreadPoolExecutor.
    Return (cpu_inputs_dict, padded_prompt_len).
    padded_prompt_len is the uniform input length after padding , used to slice generated output during decoding.
    """
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image as PILImage

    _IMG_SENTINEL = object()
    all_paths: List[str] = []
    case_path_ranges: List[Tuple[int, int]] = []
    case_structures: List[Tuple] = []

    for messages in messages_list:
        proc_msgs_base: List[Dict] = []
        structured: List = []
        start = len(all_paths)
        for msg in messages:
            content = msg["content"]
            if not isinstance(content, list):
                proc_msgs_base.append({"role": msg["role"], "content": content})
                structured.append(None)
                continue
            parts_raw = []
            for item in content:
                if item.get("type") == "text":
                    parts_raw.append({"type": "text", "text": item["text"]})
                elif item.get("type") == "image":
                    ref = item.get("image", "")
                    path = ref[7:] if ref.startswith("file://") else ref
                    all_paths.append(path)
                    parts_raw.append(_IMG_SENTINEL)
            structured.append(parts_raw)
        case_path_ranges.append((start, len(all_paths)))
        case_structures.append((messages, proc_msgs_base, structured))

    def _open_one(path: str):
        from PIL import Image as _PIL
        try:
            img = _PIL.open(path).convert("RGB")
            if img.width > _IMAGE_MAX_WIDTH:
                img = img.resize(
                    (_IMAGE_MAX_WIDTH, int(img.height * _IMAGE_MAX_WIDTH / img.width)),
                    _PIL.LANCZOS,
                )
            return img
        except Exception as exc:
            logger.warning("Image load failed %s: %s → placeholder", str(path)[:60], exc)
            return PILImage.new("RGB", (224, 224), (128, 128, 128))

    if all_paths:
        with ThreadPoolExecutor(max_workers=min(len(all_paths), 16)) as pool:
            all_loaded = list(pool.map(_open_one, all_paths))
    else:
        all_loaded = []

    text_prompts: List[str] = []
    all_images_flat: List = []
    for (messages, proc_msgs_base, structured), (start, end) in zip(case_structures, case_path_ranges):
        case_images = all_loaded[start:end]
        img_iter = iter(case_images)
        final_msgs = list(proc_msgs_base)
        for msg, parts_raw in zip(messages, structured):
            if parts_raw is None:
                continue
            parts = []
            for item in parts_raw:
                if item is _IMG_SENTINEL:
                    all_images_flat.append(next(img_iter))
                    parts.append({"type": "image"})
                else:
                    parts.append(item)
            final_msgs.append({"role": msg["role"], "content": parts if parts else ""})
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


def generate_batch(
    inputs_gpu: Dict,
    padded_prompt_len: int,
    batch_size: int,
    temperature: float,
    max_tokens: int,
    seed: Optional[int] = None,
) -> List[Optional[str]]:
    """
    Batch generate() , one forward pass generates batch_size samples.
    inputs_gpu already on GPU (left-padded).
    Return batch_size decoded strings.
    """
    import torch
    with torch.no_grad():
        if seed is not None:
            torch.manual_seed(seed)
        output_ids = _model.generate(
            **inputs_gpu,
            max_new_tokens=max_tokens,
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


def generate_from_inputs(
    inputs_gpu: Dict,
    prompt_len: int,
    temperature: float,
    max_tokens: int,
    seed: Optional[int] = None,
) -> Optional[str]:
    """single-run generate() , inputs are already on GPU."""
    import torch
    with torch.no_grad():
        if seed is not None:
            torch.manual_seed(seed)
        output_ids = _model.generate(
            **inputs_gpu,
            max_new_tokens=max_tokens,
            temperature=temperature if temperature > 0 else 1.0,
            top_p=0.9,
            do_sample=temperature > 0,
            stop_strings=["</tool_call>"],
            tokenizer=_processor.tokenizer,
        )
    return _processor.tokenizer.decode(
        output_ids[0][prompt_len:], skip_special_tokens=True,
    )


def infer_one(
    messages: List[Dict],
    temperature: float,
    max_tokens: int = 16_384,
    seed: Optional[int] = None,
) -> Optional[str]:
    """convenience wrapper: single run prepare + generate (used by external calls)."""
    inputs_gpu, prompt_len = prepare_inputs(messages)
    return generate_from_inputs(inputs_gpu, prompt_len, temperature, max_tokens, seed)


# ── Resume bookkeeping ────────────────────────────────────────────────────────

def _load_done_keys(jsonl_path: Path) -> Set[Tuple[str, int, int]]:
    """Return set of (init_time_str, lead_h, sample_id) already written."""
    done: Set[Tuple[str, int, int]] = set()
    if not jsonl_path.exists():
        return done
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                meta = json.loads(line).get("meta", {})
                done.add((meta["init_time"], int(meta["lead_h"]), int(meta.get("sample_id", 0))))
            except Exception:
                pass
    return done


# ── Main inference loop ───────────────────────────────────────────────────────

def run_inference(
    checkpoint:       str,
    processor_path:   Optional[str],
    lora_path:        Optional[str],
    temperature:      float,
    n_samples:        int,
    init_start:       datetime,
    init_end:         datetime,
    lead_times:       List[int],
    eval_hours:       List[int],
    output_jsonl:     Path,
    forecast_root:    Path,
    max_tokens:       int = 16_384,
    dry_run:          bool = False,
    batch_init_times: int = 2,
    raw_output_dir:   Optional[Path] = None,
) -> None:
    """
    VLM batch inference: for each init_time pack all lead_h values for each init_time into one batch for one-shot inference.
    Existing (init_time, lead_h, sample_id) entries are skipped (safe to resume).
    """
    logger.info("Checkpoint   : %s", checkpoint)
    logger.info("Processor    : %s", processor_path or checkpoint)
    logger.info("Temperature  : %.2f", temperature)
    logger.info("n_samples    : %d", n_samples)
    logger.info("Init range   : %s – %s",
                init_start.strftime("%Y%m%d"), init_end.strftime("%Y%m%d"))
    logger.info("Eval hours   : %s", eval_hours)
    logger.info("Lead times   : %s", lead_times)
    logger.info("Output       : %s", output_jsonl)

    # ── Forecast cache for init_time discovery ────────────────────────────────
    cache = ForecastCache(outputs_root=forecast_root, index_cache_path=os.environ.get("AGENTCAST_FC_INDEX_CACHE"))
    active_models = [m for m in ALL_MODELS if m in cache.models]
    logger.info("Active models (%d): %s", len(active_models), active_models)

    all_its: set = set()
    for m in active_models:
        for it in cache.get_available_init_times(m):
            if init_start <= it <= init_end:
                all_its.add(it)
    eval_its = sorted(it for it in all_its if it.hour in eval_hours)
    total_cases = len(eval_its) * len(lead_times)
    logger.info("Eval init_times: %d  (total cases: %d × %d samples = %d LLM calls)",
                len(eval_its), total_cases, n_samples, total_cases * n_samples)

    if dry_run:
        logger.info("[dry-run] Exiting without loading model or running inference.")
        return

    # ── Load model ────────────────────────────────────────────────────────────
    load_model(
        base_model_path=checkpoint,
        lora_path=lora_path,
        processor_path=processor_path,
        merge_lora=True,
    )

    # ── Import weather_tools (lives in serve/) ────────────────────────────────
    from weather_tools import (
        tool_render_maps,
        tool_build_observation,
        tool_build_vl_messages,
        parse_inferred_weights,
        KEY_VARS as _WT_KEY_VARS,
    )
    infer_vars = set(_WT_KEY_VARS)

    # ── Resume ────────────────────────────────────────────────────────────────
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if raw_output_dir is not None:
        raw_output_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Raw output dir: %s", raw_output_dir)
    done_keys = _load_done_keys(output_jsonl)
    if done_keys:
        logger.info("Resuming: %d records already written, skipping those cases.",
                    len(done_keys))

    ckpt_label = Path(checkpoint).name
    written = failed = skipped = 0

    # ── group by init_time , each group contains unfinished lead_h values for that init_time ─────────────
    # batch_list: [(it_str, [(it, lead_h, needed_sids), ...])]
    from collections import OrderedDict
    batches: "OrderedDict[str, List[Tuple]]" = OrderedDict()
    for it in eval_its:
        it_str = it.strftime("%Y%m%d%H")
        for lead_h in lead_times:
            needed = [s for s in range(n_samples) if (it_str, lead_h, s) not in done_keys]
            if needed:
                batches.setdefault(it_str, []).append((it, lead_h, needed))
            else:
                skipped += n_samples

    batch_list = list(batches.items())   # [(it_str, cases), ...]
    total_work_items = sum(len(v) for v in batches.values())
    n_super_batches = (len(batch_list) + batch_init_times - 1) // batch_init_times
    logger.info("Batches: %d init_times → %d super-batches (batch_init_times=%d), "
                "%d lead×sample items, skipped %d",
                len(batch_list), n_super_batches, batch_init_times,
                total_work_items, skipped)

    # ── timing (shared across threads , writes protected by a lock)──────────────────────────────────────
    _timing: Dict[str, float] = {"render": 0.0, "obs": 0.0, "proc": 0.0, "gen": 0.0, "n": 0.0}
    _timing_lock = threading.Lock()

    # ── prefetch queue: background thread merges batch_init_times init_times into one super-batch ──
    # queue item: (good_cases, bad_cases, cpu_inputs, padded_len, t_render, t_obs, t_proc)
    # good_cases: [(it_str, lead_h, needed_sids), ...]  — matches batch rows one to one
    # bad_cases:  [(it_str, lead_h, needed_sids, err), ...]
    _STOP = object()
    prefetch_q: queue.Queue = queue.Queue(maxsize=3)

    def _prefetch_worker() -> None:
        for chunk_start in range(0, len(batch_list), batch_init_times):
            chunk = batch_list[chunk_start: chunk_start + batch_init_times]

            good_cases: List[Tuple] = []
            bad_cases:  List[Tuple] = []
            msgs_list:  List[List[Dict]] = []
            t_render_total = t_obs_total = 0.0

            for it_str, cases in chunk:
                for it, lead_h, needed_sids in cases:
                    try:
                        ts = time.perf_counter()
                        image_paths = tool_render_maps(it, lead_h)
                        t_render_total += time.perf_counter() - ts

                        ts = time.perf_counter()
                        obs_text, _ = tool_build_observation(it, lead_h)
                        t_obs_total += time.perf_counter() - ts
                    except Exception as e:
                        bad_cases.append((it_str, lead_h, needed_sids, f"obs: {e}"))
                        continue

                    if not obs_text:
                        bad_cases.append((it_str, lead_h, needed_sids, "empty_obs"))
                        continue

                    infer_imgs = {k: v for k, v in image_paths.items()
                                  if k.split("/")[0] in infer_vars}
                    msgs_list.append(tool_build_vl_messages(infer_imgs, obs_text))
                    good_cases.append((it_str, lead_h, needed_sids))

            if not good_cases:
                prefetch_q.put(([], bad_cases, None, 0,
                                t_render_total, t_obs_total, 0.0))
                continue

            try:
                ts = time.perf_counter()
                cpu_inputs, padded_len = _prepare_batch_inputs_cpu(msgs_list)
                t_proc = time.perf_counter() - ts
            except Exception as e:
                bad_cases.extend(
                    (it_s, lh, ns, f"proc: {e}") for it_s, lh, ns in good_cases
                )
                prefetch_q.put(([], bad_cases, None, 0,
                                t_render_total, t_obs_total, 0.0))
                continue

            prefetch_q.put((good_cases, bad_cases, cpu_inputs, padded_len,
                            t_render_total, t_obs_total, t_proc))

        prefetch_q.put(_STOP)

    prefetch_thread = threading.Thread(target=_prefetch_worker, daemon=True, name="prefetch")
    prefetch_thread.start()
    logger.info("Prefetch thread started: batch_init_times=%d → batch_size up to %d",
                batch_init_times, batch_init_times * len(lead_times))

    t0 = time.time()

    with open(output_jsonl, "a", encoding="utf-8") as fout:
        with tqdm(total=total_work_items, desc="INFER", unit="case", dynamic_ncols=True) as pbar:
            while True:
                item = prefetch_q.get()
                if item is _STOP:
                    break

                good_cases, bad_cases, cpu_inputs, padded_len, t_r, t_o, t_p = item

                # handle failed cases
                for it_str, lead_h, needed_sids, err in bad_cases:
                    if err != "empty_obs":
                        logger.warning("Prefetch failed %s +%dh: %s", it_str, lead_h, err)
                    failed += len(needed_sids)
                pbar.update(len(bad_cases))
                pbar.set_postfix(written=written, failed=failed, q=prefetch_q.qsize())

                if not good_cases or cpu_inputs is None:
                    continue

                # ── GPU transfer ──────────────────────────────────────────────
                inputs_gpu = {k: v.to(_model_device) for k, v in cpu_inputs.items()}
                batch_size = len(good_cases)

                # ── run batch generate once for each sample_id ────────────────────
                all_needed_sids = sorted({sid for _, _, ns in good_cases for sid in ns})
                t_gen_batch = 0.0
                # collect all raw outputs for this super-batch: {it_str: [{"lead_h":, "sample_id":, "raw_text":}]}
                raw_by_it: Dict[str, List[Dict]] = {}

                for sid in all_needed_sids:
                    try:
                        seed = (hash(str(sid)) ^ sid) & 0x7FFFFFFF
                        ts = time.perf_counter()
                        raw_texts = generate_batch(
                            inputs_gpu, padded_len, batch_size, temperature,
                            max_tokens=max_tokens,
                            seed=seed if temperature > 0 else None,
                        )
                        t_gen_batch += time.perf_counter() - ts
                    except Exception as e:
                        logger.warning("Batch generate failed sid=%d: %s", sid, e)
                        gc.collect()
                        import torch; torch.cuda.empty_cache()
                        for it_str, lead_h, needed_sids in good_cases:
                            if sid in needed_sids:
                                failed += 1
                        continue

                    for i, (it_str, lead_h, needed_sids) in enumerate(good_cases):
                        if sid not in needed_sids:
                            continue
                        raw_text = raw_texts[i]

                        # collect raw outputs and save them whether parsing succeeds or not
                        if raw_output_dir is not None:
                            raw_by_it.setdefault(it_str, []).append({
                                "lead_h":    lead_h,
                                "sample_id": sid,
                                "raw_text":  raw_text or "",
                            })

                        weights = parse_inferred_weights(raw_text) if raw_text else None
                        if weights is None:
                            logger.debug("Parse failed %s +%dh sid=%d tail: %.80s",
                                         it_str, lead_h, sid,
                                         repr(raw_text[-80:]) if raw_text else "''")
                            failed += 1
                            continue
                        fout.write(json.dumps({
                            "meta": {
                                "init_time":       it_str,
                                "lead_h":          lead_h,
                                "temperature":     temperature,
                                "sample_id":       sid,
                                "checkpoint":      ckpt_label,
                                "per_var_weights": weights,
                            }
                        }, ensure_ascii=False) + "\n")
                        fout.flush()
                        written += 1

                # ── write raw outputs {raw_output_dir}/{it_str}.json ─────────────
                if raw_output_dir is not None:
                    for it_str, new_entries in raw_by_it.items():
                        fp = raw_output_dir / f"{it_str}.json"
                        existing: List[Dict] = []
                        if fp.exists():
                            try:
                                existing = json.loads(fp.read_text(encoding="utf-8"))
                            except Exception:
                                pass
                        fp.write_text(
                            json.dumps(existing + new_entries,
                                       ensure_ascii=False, indent=2),
                            encoding="utf-8",
                        )

                pbar.update(batch_size)
                pbar.set_postfix(written=written, failed=failed, q=prefetch_q.qsize())

                # ── accumulate timing , print once every 10 batches ────────────────────────
                with _timing_lock:
                    _timing["render"] += t_r
                    _timing["obs"]    += t_o
                    _timing["proc"]   += t_p
                    _timing["gen"]    += t_gen_batch
                    _timing["n"]      += 1
                    n = int(_timing["n"])

                if n > 0 and n % 10 == 0:
                    with _timing_lock:
                        logger.info(
                            "[timing/%d batches] render=%.2fs  obs=%.2fs  proc=%.2fs"
                            "  gen=%.2fs/batch  wall=%.1fs/batch  queue=%d",
                            n,
                            _timing["render"] / n, _timing["obs"] / n,
                            _timing["proc"]   / n, _timing["gen"] / n,
                            (time.time() - t0) / n,
                            prefetch_q.qsize(),
                        )

    prefetch_thread.join(timeout=10)

    elapsed = time.time() - t0
    logger.info(
        "done. written=%d  failed/skipped_parse=%d  already_done=%d  (%.0fs)",
        written, failed, skipped, elapsed,
    )
    logger.info("Output: %s", output_jsonl)
    if failed and not written:
        raise RuntimeError(
            "Inference produced no valid new predictions; inspect the raw outputs and logs."
        )


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    # Default checkpoint mirrors serve/start_eval.sh
    _DEFAULT_CKPT = str(TRAIN_OUTPUT_DIR / "sft_full_qwen3.5_9B_vl" / "checkpoint-2600")

    parser = argparse.ArgumentParser(
        description="AgentCast VLM batch inference → ensemble weights JSONL",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  # full-finetune checkpoint (aligned with start_eval.sh configuration)
  CUDA_VISIBLE_DEVICES=2 python scripts/infer_vlm_weights.py \\
      --checkpoint checkpoints/sft_full_qwen3.5_9B_vl/checkpoint-2600 \\
      --processor  models/Qwen3.5-9B \\
      --temperature 0.7 --n-samples 5 \\
      --init-start 20250101 --init-end 20251231 \\
      --output data/agentcast_ckpt2600_t0.7_n5.jsonl

  # LoRA mode
  CUDA_VISIBLE_DEVICES=2 python scripts/infer_vlm_weights.py \\
      --checkpoint models/Qwen3.5-9B \\
      --lora       checkpoints/sft_lora_qwen3.5_9B_vl/checkpoint-2900 \\
      --temperature 0.7 --n-samples 1 \\
      --output data/agentcast_lora2900_t0.7.jsonl

  # dry-run to confirm task count before the real run
  python scripts/infer_vlm_weights.py --dry-run \\
      --init-start 20250601 --init-end 20250603 --n-samples 3""",
    )

    parser.add_argument(
        "--checkpoint", default=_DEFAULT_CKPT,
        help=f"model checkpoint path (default: {_DEFAULT_CKPT})",
    )
    parser.add_argument(
        "--processor", default=BASE_MODEL_PATH,
        help=f"Processor/tokenizer directory (required for full checkpoints; default: {BASE_MODEL_PATH})",
    )
    parser.add_argument("--lora",         default=None,
                        help="LoRA adapter directory (leave empty for full-parameter mode)")
    parser.add_argument("--temperature",  type=float, default=0.7,
                        help="sampling temperature (0.0=greedy , default 0.7)")
    parser.add_argument("--n-samples",    type=int, default=1,
                        help="number of samples per (init_time, lead_h) (default 1)")
    parser.add_argument("--max-tokens",   type=int, default=16_384,
                        help="maximum tokens for one inference , including the <think> block (default 16384; increase to this value for longer reasoning chains 32768)")

    parser.add_argument("--init-start",   default="20250101",
                        help="start init_time YYYYMMDD[HH] (default 00Z)")
    parser.add_argument("--init-end",     default="20251231",
                        help="end init_time YYYYMMDD[HH] (default 00Z)")
    parser.add_argument("--eval-hours",   nargs="+", type=int, default=[0, 12],
                        help="initialization hours for inference (default: 0 12)")
    parser.add_argument("--lead-times",   nargs="+", type=int,
                        default=[24, 48, 72, 96, 120, 144, 168, 192, 216, 240])
    parser.add_argument("--forecast-root", default=str(FORECAST_ROOT))
    parser.add_argument("--output",       default="data/agentcast_infer.jsonl",
                        help="output JSONL path (supportresume append)")
    parser.add_argument("--batch-init-times", type=int, default=2,
                        help="number of init_times merged in each generate() (default 2 , i.e. batch_size=20)")
    parser.add_argument("--raw-output-dir",  default=None,
                        help="directory for saving raw output tokens for each init_time , "
                             "files are named {init_time}.json (not saved if omitted)")
    parser.add_argument("--gpu",          default=None,
                        help="override CUDA_VISIBLE_DEVICES (equivalent to CUDA_VISIBLE_DEVICES=N)")
    parser.add_argument("--dry-run",      action="store_true",
                        help="count tasks only , do not load model , do not infer")

    args = parser.parse_args()

    # Allow --gpu as a convenience alias for CUDA_VISIBLE_DEVICES
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    def _parse_dt(s: str) -> datetime:
        return datetime.strptime(s.ljust(10, "0"), "%Y%m%d%H")

    run_inference(
        checkpoint    = args.checkpoint,
        processor_path= args.processor or None,
        lora_path     = args.lora,
        temperature   = args.temperature,
        n_samples     = args.n_samples,
        init_start    = _parse_dt(args.init_start),
        init_end      = _parse_dt(args.init_end),
        lead_times    = args.lead_times,
        eval_hours    = args.eval_hours,
        output_jsonl  = Path(args.output),
        forecast_root = Path(args.forecast_root),
        max_tokens        = args.max_tokens,
        dry_run           = args.dry_run,
        batch_init_times  = args.batch_init_times,
        raw_output_dir    = Path(args.raw_output_dir) if args.raw_output_dir else None,
    )


if __name__ == "__main__":
    main()
