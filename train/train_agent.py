"""
train/train_agent.py
====================
AgentCast GRPO training entry point.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Training target: Qwen-2.5-7B model weights (full fine-tune or LoRA)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

What training does (full pipeline):

  1. For each training sample (init_time, lead_h), generate observation text
     ↓
  2. Format observation text as a Qwen ChatML prompt
     ↓
  3. Sample G=8 different responses from the current Qwen model.
     Each response has the format:
       <think>meteorological analysis reasoning...</think>
       <tool_call>{"name":"set_ensemble_weights","arguments":{"weights":{...}}}</tool_call>
     ↓
  4. Parse each response to extract ensemble weights {pangu:0.25, fengwu:0.35, ...}
     ↓
  5. Blend pre-computed forecasts from 7 models using those weights
     ↓
  6. Compute WRMSE against ERA5 ground truth → reward = (WRMSE_baseline - WRMSE_blended) / WRMSE_baseline
     ↓
  7. Normalize G=8 rewards within the group → GRPO advantage A_i = (R_i - mean) / std
     ↓
  8. Policy gradient update of Qwen weights

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Training phases:
  Phase 0 (SFT warmup): Supervised fine-tuning on demonstration data of analyzed weights
                         to give the model a sensible initialization.
  Phase 1 (GRPO RL):    Short-to-medium range (≤72h); strong reward signal; teaches basic weight assignment.
  Phase 2 (GRPO RL):    Full lead times (≤240h); teaches uncertainty handling for long-range forecasts.

Usage::

    python train/train_agent.py --config train/config.yaml --phase all
    python train/train_agent.py --config train/config.yaml --phase sft
    python train/train_agent.py --config train/config.yaml --phase sft_vl
    python train/train_agent.py --config train/config.yaml --phase vl_grpo --resume checkpoints/sft_lora_qwen3.5_9B_vl
    python train/train_agent.py --config train/config.yaml --phase grpo1
    python train/train_agent.py --config train/config.yaml --phase grpo2 --resume checkpoints/phase1_final
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import random
import re
import shutil
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from env.config import ALL_MODELS  # noqa: E402
from configs.model_loading import vision_model_auto_class  # noqa: E402
from train.sft_loss import split_sft_loss  # noqa: E402
from train.data_split import split_by_init_hour  # noqa: E402
from train.grpo_loss import clipped_grpo_loss  # noqa: E402

logger = logging.getLogger("agentcast.train")


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ══════════════════════════════════════════════════════════════════
# Core: reward function
# Qwen-generated weights → blended forecast → WRMSE improvement → reward scalar
# ══════════════════════════════════════════════════════════════════

def _resize_arr(arr: np.ndarray, H: int, W: int) -> np.ndarray:
    """Bilinearly interpolate a 2-D float32 array to (H, W). Used for cross-model grid alignment."""
    if arr.shape == (H, W):
        return arr
    from PIL import Image as _PILImage
    img = _PILImage.fromarray(arr.astype(np.float32))
    img = img.resize((W, H), _PILImage.BILINEAR)
    return np.array(img, dtype=np.float32)


def _detect_available_models(cache_root: Path) -> List[str]:
    """
    Scan cache_root to detect which models have pre-computed NPZ caches.
    Avoids attempting inference for models not installed (fengwu/fuxi/graphcast/aurora/neuralgcm).
    """
    found: set = set()
    cache_root = Path(cache_root)
    if not cache_root.exists():
        return []
    for it_dir in cache_root.iterdir():
        if not it_dir.is_dir():
            continue
        for f in it_dir.iterdir():
            model = f.name.split("_lead")[0]
            if model in ALL_MODELS:
                found.add(model)
    return [m for m in ALL_MODELS if m in found]


def _parse_weights_from_completion(completion: str) -> Optional[Dict[str, float]]:
    """
    Parse an ensemble weight dictionary from Qwen-generated text.

    Supported formats:
      <tool_call>{"name":"set_ensemble_weights","arguments":{"weights":{...}}}</tool_call>
      <tool_call>{"name":"set_ensemble_weights","arguments":{"pangu":0.2,...}}</tool_call>
      {"name":"set_ensemble_weights","arguments":{"weights":{...}}}  (no tags)
    """
    # Extract JSON from inside <tool_call>...</tool_call>
    match = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", completion, re.DOTALL)
    if not match:
        # Fallback: try the entire string
        stripped = completion.strip()
        if stripped.startswith("{"):
            match_str = stripped
        else:
            return None
    else:
        match_str = match.group(1)

    try:
        obj = json.loads(match_str)
    except json.JSONDecodeError:
        return None

    # Extract the weights dict from arguments
    args = obj.get("arguments", obj)  # support {arguments:{weights:{...}}} and {weights:{...}}
    weights = args.get("weights", args)

    if not isinstance(weights, dict):
        return None

    # Keep only valid model names
    VALID_MODELS = {"pangu", "stormer", "fengwu", "fuxi", "graphcast", "aurora", "neuralgcm"}
    filtered = {k: float(v) for k, v in weights.items() if k in VALID_MODELS}

    if not filtered:
        return None

    # Normalize
    total = sum(filtered.values())
    if total < 1e-9:
        return None
    return {k: v / total for k, v in filtered.items()}


def _blend_and_score(
    weights: Dict[str, float],
    model_forecasts: Dict[str, Dict[str, np.ndarray]],  # {model → {var → (H,W)}}
    emean_forecasts: Dict[str, np.ndarray],              # {var → (H,W)} equal-weight mean baseline
    era5_gt: Dict[str, np.ndarray],                       # {var → (H,W)} ERA5 ground truth
    lat: np.ndarray,                                       # (H,) latitude
    key_vars: List[str],                                   # scoring variables (from reward.var_weights)
    var_weights: Dict[str, float],                         # per-variable WRMSE weights (from reward.var_weights)
) -> float:
    """
    Blend forecasts according to weights and compute the WRMSE improvement rate
    relative to the equal-weight baseline.

    Returns: positive = better than baseline, negative = worse than baseline.
    """
    # Latitude weighting matrix
    w1d = np.cos(np.deg2rad(lat))
    w1d = np.clip(w1d, 0.0, None) / (w1d.mean() + 1e-12)

    r1_vals = []
    for var in key_vars:
        gt = era5_gt.get(var)
        emean = emean_forecasts.get(var)
        if gt is None or emean is None:
            continue

        H, W = gt.shape
        w2d = w1d[:H, None] * np.ones((1, W))

        # Blended forecast (regridded to ERA5 GT grid)
        blended = np.zeros((H, W), dtype=np.float64)
        total_w = 0.0
        for m, mw in weights.items():
            if mw <= 1e-9:
                continue
            arr = model_forecasts.get(m, {}).get(var)
            if arr is None:
                continue
            blended += mw * _resize_arr(arr, H, W).astype(np.float64)
            total_w += mw
        if total_w < 1e-9:
            continue
        blended /= total_w

        # WRMSE
        def wrmse(p):
            return float(np.sqrt(np.sum(w2d * (p - gt.astype(np.float64)) ** 2) / np.sum(w2d)))

        wrmse_agent = wrmse(blended)
        wrmse_base = wrmse(emean.astype(np.float64))

        if wrmse_base > 1e-9:
            r1_vals.append(var_weights.get(var, 0.25) * (wrmse_base - wrmse_agent) / wrmse_base)

    if not r1_vals:
        return -1.0  # Cannot compute → penalize

    return float(np.sum(r1_vals))  # Weighted-average WRMSE improvement rate


class WeatherRewardFunction:
    """
    Reward function object for trl GRPOTrainer.

    Initialized once at the start of training; maintains an in-memory cache
    of pre-computed forecasts.
    On each call:
      1. Reads init_time_str and lead_h from kwargs (dataset columns).
      2. Loads or retrieves pre-computed forecasts from disk / memory.
      3. Parses model-generated weights.
      4. Calls _blend_and_score to compute the reward.
    """

    # trl GRPOTrainer reads reward_funcs[i].__name__ as a logging label
    __name__ = "weather_reward"

    def __init__(
        self,
        cache_root: Path,
        era5_root: Path,
        bench_root: Optional[Path] = None,
        key_variables: Optional[List[str]] = None,
        var_weights: Optional[Dict[str, float]] = None,
        parse_failure_penalty: float = -0.5,
        max_memory_cache: int = 200,   # maximum number of (init, lead) forecasts to cache
        models: Optional[List[str]] = None,  # None = auto-detect by scanning
    ):
        self.cache_root = Path(cache_root)
        self.era5_root = Path(era5_root)
        self.bench_root = Path(bench_root) if bench_root else Path("external/NWP-Benchmark")
        self.key_variables = key_variables or ["z_500", "t_850", "t2m", "msl", "z_250", "u_500", "v_500", "t_500"]
        self.var_weights = var_weights or {"z_500": 0.40, "t_850": 0.30, "t2m": 0.20, "msl": 0.10}
        self.parse_failure_penalty = parse_failure_penalty
        self.max_memory_cache = max_memory_cache
        self._models = models or _detect_available_models(self.cache_root)
        self._cache: dict = {}  # {(init_time_str, lead_h) → {model → {var → arr}}}
        self._era5_cache: dict = {}  # {(init_time_str, lead_h) → {var → arr}}
        self._lat = np.linspace(90.0, -90.0, 721)

    def __call__(
        self,
        completions: List[str],
        prompts: List[str],
        init_time_str: List[str],
        lead_h: List[int],
        **kwargs,
    ) -> List[float]:
        """
        Reward function interface called by trl GRPOTrainer.

        Parameters (each call corresponds to one batch of length = batch_size × G)
        ----------
        completions   : List of model-generated texts.
        prompts       : Corresponding input prompt list.
        init_time_str : init_time column from the dataset (e.g. "2021010100").
        lead_h        : lead_h column from the dataset (e.g. 120).

        Returns
        -------
        List of rewards, same length as completions.
        """
        rewards = []
        for completion, it_str, lh in zip(completions, init_time_str, lead_h):
            reward = self._score_one(completion, it_str, int(lh))
            rewards.append(reward)
        return rewards

    def _score_one(self, completion: str, init_time_str: str, lead_h: int) -> float:
        """Compute the reward for a single completion."""
        # 1. Parse Qwen-generated weights
        weights = _parse_weights_from_completion(completion)
        if weights is None:
            # Cannot parse → small penalty, but not the worst value (avoids gradient vanishing)
            return self.parse_failure_penalty

        # 2. Load pre-computed forecasts
        key = (init_time_str, lead_h)
        model_forecasts = self._load_forecasts(init_time_str, lead_h)
        era5_gt = self._load_era5_gt(init_time_str, lead_h)

        if not model_forecasts or not era5_gt:
            return 0.0  # Missing data → neutral score (neither penalize nor reward)

        # 3. Compute equal-weight mean baseline (regridded to ERA5 GT grid)
        score_vars = list(self.var_weights.keys())
        emean: Dict[str, np.ndarray] = {}
        for var in score_vars:
            gt_arr = era5_gt.get(var)
            if gt_arr is None:
                continue
            H, W = gt_arr.shape
            arrs = []
            for v in model_forecasts.values():
                a = v.get(var)
                if a is not None:
                    arrs.append(_resize_arr(a, H, W).astype(np.float64))
            if arrs:
                emean[var] = np.mean(arrs, axis=0).astype(np.float32)

        # 4. Compute reward
        return _blend_and_score(
            weights=weights,
            model_forecasts=model_forecasts,
            emean_forecasts=emean,
            era5_gt=era5_gt,
            lat=self._lat,
            key_vars=score_vars,
            var_weights=self.var_weights,
        )

    def _load_forecasts(
        self, init_time_str: str, lead_h: int
    ) -> Dict[str, Dict[str, np.ndarray]]:
        """Load per-model forecasts from NPZ cache."""
        key = (init_time_str, lead_h)
        if key in self._cache:
            return self._cache[key]

        KEY_VARS = self.key_variables
        result: Dict[str, Dict[str, np.ndarray]] = {}

        for model in self._models:
            npz_path = self.cache_root / init_time_str / f"{model}_lead{lead_h:03d}.npz"
            if not npz_path.exists():
                continue
            try:
                data = np.load(npz_path, allow_pickle=False)
                arrs: Dict[str, np.ndarray] = {}
                for var in KEY_VARS:
                    # Try canonical key (var_z_500) then compact key (var_z500)
                    key_name = f"var_{var}"
                    key_alt  = f"var_{var.replace('_', '')}"
                    if key_name in data:
                        arr = data[key_name].astype(np.float32)
                    elif key_alt in data:
                        arr = data[key_alt].astype(np.float32)
                    else:
                        continue
                    # Apply quantization offset if present
                    offset_key = f"offset_{var.replace('_', '')}"
                    if offset_key in data:
                        arr = arr + float(np.asarray(data[offset_key]).item())
                    arrs[var] = arr
                result[model] = arrs
            except Exception as e:
                logger.debug(f"[Reward] Failed to load {npz_path}: {e}")

        # In-memory cache (simplified LRU: clear when limit is reached)
        if len(self._cache) >= self.max_memory_cache:
            self._cache.clear()
        self._cache[key] = result
        return result

    def _load_era5_gt(
        self, init_time_str: str, lead_h: int
    ) -> Dict[str, np.ndarray]:
        """Load ERA5 ground truth: check NPZ cache first, then fall back to online read."""
        key = (init_time_str, lead_h)
        if key in self._era5_cache:
            return self._era5_cache[key]

        KEY_VARS = self.key_variables

        # 1. Try loading from NPZ cache
        npz_path = self.cache_root / init_time_str / f"era5_gt_lead{lead_h:03d}.npz"
        if npz_path.exists():
            try:
                data = np.load(npz_path, allow_pickle=False)
                result = {}
                for var in KEY_VARS:
                    key_name = f"var_{var}"
                    key_alt  = f"var_{var.replace('_', '')}"
                    if key_name in data:
                        result[var] = data[key_name].astype(np.float32)
                    elif key_alt in data:
                        arr = data[key_alt].astype(np.float32)
                        offset_key = f"offset_{var.replace('_', '')}"
                        if offset_key in data:
                            arr = arr + float(np.asarray(data[offset_key]).item())
                        result[var] = arr
                if result:
                    if len(self._era5_cache) >= self.max_memory_cache:
                        self._era5_cache.clear()
                    self._era5_cache[key] = result
                    return result
            except Exception as e:
                logger.debug(f"[Reward] Failed to load ERA5 NPZ: {e}")

        # 2. Online read (via NWP-Benchmark data_reader)
        result = self._load_era5_online(init_time_str, lead_h)

        if len(self._era5_cache) >= self.max_memory_cache:
            self._era5_cache.clear()
        self._era5_cache[key] = result
        return result

    def _load_era5_online(
        self, init_time_str: str, lead_h: int
    ) -> Dict[str, np.ndarray]:
        """Read ERA5 ground truth online via the NWP-Benchmark data_reader."""
        if str(self.bench_root) not in sys.path:
            sys.path.insert(0, str(self.bench_root))
        try:
            from src.common.data_reader import load_snapshot_by_channel_names
        except ImportError:
            logger.warning("[Reward] Cannot import NWP-Benchmark data_reader; ERA5 ground truth unavailable")
            return {}

        init_time = datetime.strptime(init_time_str, "%Y%m%d%H")
        valid_time = init_time + timedelta(hours=lead_h)
        KEY_VARS = self.key_variables
        try:
            arr = load_snapshot_by_channel_names(
                valid_time, KEY_VARS,
                root=self.era5_root,
                flip_north_south=True,
            )
            return {var: arr[i].astype(np.float32) for i, var in enumerate(KEY_VARS)}
        except Exception as e:
            logger.warning(f"[Reward] ERA5 online read failed for {valid_time}: {e}")
            return {}


# ══════════════════════════════════════════════════════════════════
# Training dataset construction
# Each sample = (prompt, init_time_str, lead_h)
# prompt is meteorological observation text in Qwen ChatML format
# ══════════════════════════════════════════════════════════════════

def build_grpo_dataset(
    catalog,              # CaseCatalog
    cache_root: Path,
    era5_root: Path,
    bench_root: Path,
    max_samples: Optional[int] = None,
    obs_cache_path: Optional[Path] = None,
) -> "datasets.Dataset":
    """
    Build the training dataset required by trl GRPOTrainer.

    Each row in the dataset contains:
      - prompt        : Meteorological observation in Qwen ChatML format (Planner input).
      - init_time_str : Initialization time string (passed to the reward function).
      - lead_h        : Forecast lead time (passed to the reward function).

    obs_cache_path: if specified, pre-generated prompts are cached to this path
                    to avoid repeated encoding.
    """
    import datasets as hf_datasets

    # Try loading from cache
    if obs_cache_path and Path(obs_cache_path).exists():
        logger.info(f"[Dataset] Loading training dataset from cache: {obs_cache_path}")
        return hf_datasets.load_from_disk(str(obs_cache_path))

    from env.ensemble_env import EnsembleEnv
    from agents.planner import Planner

    # Only load models that actually have cached data (avoids inference attempts on missing models)
    _avail = _detect_available_models(cache_root)
    logger.info(f"[Dataset] Detected available models: {_avail}")

    env = EnsembleEnv(
        cfg_root=_REPO_ROOT,
        cache_root=cache_root,
        era5_root=era5_root,
        bench_root=bench_root,
        models=_avail if _avail else None,
    )

    rows = []
    records = list(catalog)
    if max_samples:
        import random
        random.shuffle(records)
        records = records[:max_samples]

    logger.info(f"[Dataset] Generating prompts for {len(records)} training samples...")

    for i, record in enumerate(records):
        try:
            # Try loading forecasts to generate observation text
            state = env.reset(record.init_time, record.lead_h)
            obs_text = env.get_observation(state)
            prompt = Planner().format_prompt_for_training(obs_text)
        except Exception as e:
            # Skip if cache does not exist (run again after pre-computation is complete)
            logger.debug(f"[Dataset] Skipping {record.init_time} +{record.lead_h}h: {e}")
            continue

        rows.append({
            "prompt": prompt,
            "init_time_str": record.init_time.strftime("%Y%m%d%H"),
            "lead_h": record.lead_h,
        })

        if (i + 1) % 500 == 0:
            logger.info(f"[Dataset] {i+1}/{len(records)} samples processed, valid so far: {len(rows)}")

    logger.info(f"[Dataset] Final valid sample count: {len(rows)}")

    if not rows:
        raise RuntimeError(
            "Training dataset is empty! Please verify that forecast NC files are in place:\n"
            "  ls data/era5/nwp_outputs/era5_monthly_202506_auto/forecasts/\n"
            "  Then optionally build the NPZ cache: python scripts/build_feature_cache.py"
        )

    dataset = hf_datasets.Dataset.from_list(rows)

    if obs_cache_path:
        Path(obs_cache_path).parent.mkdir(parents=True, exist_ok=True)
        dataset.save_to_disk(str(obs_cache_path))
        logger.info(f"[Dataset] Dataset cached to: {obs_cache_path}")

    return dataset



class VLDataCollator:
    """
    Collator for Qwen3.5-VL multimodal SFT.

    Defined at module level (not inside run_sft_warmup_vl) so that it is
    picklable and can be used with dataloader_num_workers > 0.  Moving image
    I/O into worker processes lets GPU computation and PNG loading overlap,
    eliminating the CPU-GPU serialisation stall that kept GPU utilisation at ~60%.
    """

    def __init__(self, proc, max_len: int):
        self.proc    = proc
        self.max_len = max_len

    def _load_images(self, messages: list) -> list:
        """Extract and load all PIL images from the user content of messages.

        Uses ThreadPoolExecutor.map() for parallel reading (order-preserving):
        PIL.Image.open + convert releases the GIL, so threads can truly run
        concurrently, amortizing the sequential read latency of the vepfs
        network filesystem (~27ms/image).
        """
        from concurrent.futures import ThreadPoolExecutor
        from PIL import Image as _PIL_Image  # lazy: not needed at module import time

        paths = []
        for msg in messages:
            for item in (msg.get("content") if isinstance(msg.get("content"), list) else []):
                if item.get("type") == "image":
                    path = item["image"]
                    if path.startswith("file://"):
                        path = path[7:]
                    paths.append(path)

        if not paths:
            return []

        def _open_one(path: str):
            from PIL import Image as _PIL  # each worker needs its own import
            try:
                img = _PIL.open(path).convert("RGB")
                # Resize to 420 px wide (LANCZOS) — consistent with narrative generation
                # in prepare_sft_from_real_forecasts.py.  Also reduces token count:
                # original 1400×600 PNG would produce ~1050 patches; 420px gives ~100.
                if img.width > 420:
                    img = img.resize(
                        (420, int(img.height * 420 / img.width)),
                        _PIL.LANCZOS,
                    )
                return img
            except Exception as exc:
                # Must not return None and filter: the number of <image> placeholders
                # in the text is fixed; if image count < placeholder count, processor
                # will raise IndexError (image_grid_thw out of bounds).
                logger.warning("Failed to load image %s: %s → using 224×224 gray placeholder", path, exc)
                return _PIL.new("RGB", (224, 224), color=(128, 128, 128))

        # map() guarantees result order matches paths / <image> placeholder order
        n_workers = min(len(paths), 16)
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            results = list(pool.map(_open_one, paths))

        return results  # do not filter: must align exactly with <image> token count in text

    def __call__(self, features: list) -> dict:
        from PIL import Image as _PIL_Image  # lazy import

        texts_full   = []   # full conversation text (including assistant)
        texts_prompt = []   # prompt-only text (used to determine label mask boundary)
        per_sample_images = []  # [[PIL...], [PIL...], ...]

        for feat in features:
            messages = json.loads(feat["messages_json"])
            images   = self._load_images(messages)

            texts_full.append(self.proc.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False,
            ))
            texts_prompt.append(self.proc.apply_chat_template(
                messages[:-1], tokenize=False, add_generation_prompt=True,
            ))
            per_sample_images.append(images if images else None)

        # processor expects images as a nested list, one list per sample
        images_arg = [imgs for imgs in per_sample_images if imgs] or None

        proc_out = self.proc(
            text=texts_full,
            images=images_arg,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_len,
        )

        input_ids      = proc_out["input_ids"]
        attention_mask = proc_out["attention_mask"]

        # labels: set prompt + image tokens to -100; compute loss only on assistant response.
        # Re-encode prompt-only text to get the exact token boundary (character offsets are
        # unreliable after image tokens are expanded).
        labels = input_ids.clone()
        for i, (prompt_text, imgs) in enumerate(zip(texts_prompt, per_sample_images)):
            prompt_enc = self.proc(
                text=prompt_text,
                images=imgs,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_len,
            )
            prompt_len = prompt_enc["input_ids"].shape[1]
            total_len  = input_ids.shape[1]
            if prompt_len >= total_len:
                logger.warning(
                    "Sample %d: prompt fills entire sequence after truncation "
                    "(prompt_len=%d >= total_len=%d), all labels masked → loss=0. "
                    "Consider increasing vl_model.max_seq_length (currently %d).",
                    i, prompt_len, total_len, self.max_len,
                )
            labels[i, :prompt_len] = -100
        labels[attention_mask == 0] = -100  # also mask padding

        result = {
            "input_ids":      input_ids,
            "attention_mask": attention_mask,
            "labels":         labels,
        }
        # Required fields for Qwen3.5-VL: mm_token_type_ids distinguishes text/image tokens;
        # image_grid_thw provides the spatial layout (T×H×W) of each image.
        for key in ("pixel_values", "mm_token_type_ids", "image_grid_thw"):
            if key in proc_out:
                result[key] = proc_out[key]
        return result


# ──────────────────────────────────────────────────────────────────────────
# MV-GRPO helpers
# ──────────────────────────────────────────────────────────────────────────

def _parse_per_var_weights(completion: str) -> Optional[Dict[str, Dict[str, float]]]:
    """
    Parse per-variable ensemble weights from Qwen3.5-VL completion.

    Expected tool_call format (finalize_ensemble):
      <tool_call>{"name":"finalize_ensemble","arguments":{"per_var_weights":{
        "z500":{"pangu":0.35,"graphcast":0.40,...},
        "t850":{...}, ...
      }}}</tool_call>

    Returns {var: {model: weight}} normalized per variable, or None on parse failure.
    """
    match = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", completion, re.DOTALL)
    if not match:
        return None
    try:
        obj = json.loads(match.group(1))
    except json.JSONDecodeError:
        return None

    args = obj.get("arguments", obj)
    pvw  = args.get("per_var_weights")
    if not isinstance(pvw, dict):
        return None

    valid_models = set(ALL_MODELS)
    result: Dict[str, Dict[str, float]] = {}
    for var, mw in pvw.items():
        if not isinstance(mw, dict):
            continue
        filtered = {k: max(0.0, float(v)) for k, v in mw.items() if k in valid_models}
        total    = sum(filtered.values())
        if total < 1e-9:
            continue
        result[var] = {k: v / total for k, v in filtered.items()}
    return result if result else None


def _optimal_wrmse(
    m_arrs: List[tuple],          # [(model_name, (H,W) float64 array), ...]
    e5_f:   np.ndarray,           # (H,W) float64 ERA5 field
    w2d:    np.ndarray,           # (H,W) 2-D latitude weights (already broadcast)
) -> float:
    """
    Solve the lat-weighted QP to find optimal ensemble weights, then return WRMSE.

    min_{w≥0, Σw=1}  Σ lat_w × (Σ_m w_m F_m - ERA5)²
    ↔  min_w  w^T Q w - 2 q^T w        (constant dropped)
    Q_{ij} = Σ w2d × F_i × F_j
    q_i    = Σ w2d × F_i × ERA5
    """
    from scipy.optimize import minimize

    n = len(m_arrs)
    if n == 1:
        arr = m_arrs[0][1]
        return float(np.sqrt(np.sum(w2d * (arr - e5_f) ** 2) / np.sum(w2d)))

    arrs = np.stack([a for _, a in m_arrs], axis=0)  # (n, H, W)
    flat_w = w2d.ravel()
    F = arrs.reshape(n, -1)   # (n, grid)
    y = e5_f.ravel()

    Q = (F * flat_w) @ F.T        # (n, n)
    q = (F * flat_w) @ y          # (n,)

    def obj(w):
        return float(w @ Q @ w - 2 * q @ w)

    def grad(w):
        return 2 * Q @ w - 2 * q

    w0 = np.ones(n) / n
    res = minimize(obj, w0, jac=grad,
                   method="SLSQP",
                   bounds=[(0.0, 1.0)] * n,
                   constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0},
                   options={"ftol": 1e-9, "maxiter": 200})
    w_opt = np.clip(res.x, 0, None)
    w_opt /= w_opt.sum()

    blended_opt = (w_opt[:, None, None] * arrs).sum(axis=0)
    return float(np.sqrt(np.sum(w2d * (blended_opt - e5_f) ** 2) / np.sum(w2d)))


def _blend_per_var_and_score(
    per_var_weights: Dict[str, Dict[str, float]],
    fc_stat:   Dict[str, Dict[str, np.ndarray]],  # {model: {var: (361,720)}}
    era5_stat: Dict[str, np.ndarray],              # {var: (361,720)}
    lat_w:     np.ndarray,                         # (361,1) area weights, normalised
) -> Dict[str, float]:
    """
    Compute per-variable reward normalised by the oracle (optimal-weight) WRMSE:

        R_v = (WRMSE_equal - WRMSE_agent) / max(WRMSE_equal - WRMSE_optimal, δ)

    R_v = 1.0  → agent matched oracle weights (perfect)
    R_v = 0.0  → equal-weight ensemble (no improvement)
    R_v < 0    → worse than equal-weight baseline
    """
    from env.config import KEY_VARS

    models = sorted(fc_stat.keys())
    result: Dict[str, float] = {}
    w2d_ones = np.ones((1, 720))   # broadcast over longitude

    for var in KEY_VARS:
        e5 = era5_stat.get(var)
        if e5 is None:
            continue
        e5_f = e5.astype(np.float64)

        m_arrs = [(m, fc_stat[m][var].astype(np.float64))
                  for m in models if var in fc_stat.get(m, {})]
        if not m_arrs:
            continue

        w2d      = lat_w * w2d_ones
        emean    = np.mean([a for _, a in m_arrs], axis=0)
        wrmse_eq = float(np.sqrt(np.sum(w2d * (emean - e5_f) ** 2) / np.sum(w2d)))
        if wrmse_eq < 1e-9:
            continue

        # Agent blend
        vw      = per_var_weights.get(var, {})
        blended = np.zeros_like(e5_f)
        w_sum   = 0.0
        for m, arr in m_arrs:
            w       = vw.get(m, 1.0 / len(m_arrs))
            blended += w * arr
            w_sum   += w
        if w_sum > 1e-9:
            blended /= w_sum
        wrmse_agent = float(np.sqrt(np.sum(w2d * (blended - e5_f) ** 2) / np.sum(w2d)))

        # Oracle (optimal) blend via QP
        wrmse_opt = _optimal_wrmse(m_arrs, e5_f, w2d)

        # Normalise: how much of the achievable gap did the agent close?
        # Floor denominator at 0.1% of WRMSE_equal to avoid div-by-zero on
        # degenerate cases where all models are nearly identical.
        denom = max(wrmse_eq - wrmse_opt, 1e-3 * wrmse_eq)
        result[var] = (wrmse_eq - wrmse_agent) / denom

    return result


def _format_reward(
    pvw:     Optional[Dict[str, Dict[str, float]]],
    raw_txt: str,
) -> float:
    """
    Format compliance reward for the per-variable weight tool call.

    Partial credit is awarded even on parse failure so that the group
    advantage is non-zero when some rollouts produce a better-formed
    (but still invalid) output than others.

    +0.05  output contains <tool_call> / </tool_call> tags
    +0.05  parse succeeded (pvw not None)
    +0.10  all 8 KEY_VARS covered in pvw  (pro-rated: 0.10 * covered/8)
    Max = 0.20
    """
    from env.config import KEY_VARS

    r = 0.0
    if "<tool_call>" in raw_txt or "</tool_call>" in raw_txt:
        r += 0.05
    if pvw is None:
        return r
    r += 0.05
    covered = sum(1 for v in KEY_VARS if v in pvw and pvw[v])
    r += 0.10 * covered / max(len(KEY_VARS), 1)
    return r


def _geostrophic_reward(
    per_var_weights: Dict[str, Dict[str, float]],
    fc_stat:   Dict[str, Dict[str, np.ndarray]],  # {model: {var: (361,720)}}
    lat_w:     np.ndarray,                         # (361,1) area weights
    lats:      np.ndarray,                         # (361,)  degrees 90°N→-90°S
) -> float:
    """
    Physically-Grounded reward: surface geostrophic wind balance.

    KEY_VARS contains msl, u10, v10 but not u500/v500. We therefore check
    geostrophic consistency between MSL pressure gradient and 10-m winds:

        u_g = -(1 / ρ f) ∂p/∂y,   v_g = (1 / ρ f) ∂p/∂x

    Inconsistent cross-variable weights (e.g. cyclone from msl Model A, but
    anti-cyclonic u10 from Model B) inflate the ageostrophic error.

    R_geo = (AGE_equal - AGE_agent) / (AGE_equal + ε)  ∈ (−∞, 1]
        > 0  → agent blend is MORE geostrophically consistent than equal-weight
        < 0  → cross-variable weight mismatch broke near-surface physics
    """
    required = {"msl", "u10", "v10"}
    models = sorted(fc_stat.keys())
    avail = {v for m in models for v in fc_stat.get(m, {})}
    if not required.issubset(avail):
        return 0.0

    H, W = lats.shape[0], next(iter(fc_stat[models[0]].values())).shape[1]

    def _blend(var, wdict):
        arrs = [(m, fc_stat[m][var].astype(np.float64))
                for m in models if var in fc_stat.get(m, {})]
        if not arrs:
            return None
        out, ws = np.zeros((H, W), np.float64), 0.0
        for m, a in arrs:
            w = wdict.get(m, 1.0 / len(arrs))
            out += w * a; ws += w
        return out / ws if ws > 1e-9 else out

    def _ageostrophic_sfc(msl, u10, v10):
        rho = 1.225; Omega = 7.2921e-5; Re = 6.371e6
        dlat = np.radians(np.abs(float(lats[0]) - float(lats[1])))
        dlon = np.radians(360.0 / W)

        f = 2 * Omega * np.sin(np.radians(lats))[:, None]      # (H,1)
        cos_l = np.cos(np.radians(lats))[:, None].clip(1e-3)   # (H,1)

        # ∂p/∂y: lat index increases southward → negate for northward +
        dp_dy = -np.gradient(msl, axis=0) / (Re * dlat)
        dp_dx =  np.gradient(msl, axis=1) / (Re * dlon * cos_l)

        f_s = np.where(np.abs(f) > 1e-5, f, np.sign(f + 1e-15) * 1e-5)
        u_g = -(1.0 / (rho * f_s)) * dp_dy
        v_g =  (1.0 / (rho * f_s)) * dp_dx

        ag_sq  = (u10 - u_g) ** 2 + (v10 - v_g) ** 2
        spd_sq = u10 ** 2 + v10 ** 2 + 1.0   # floor ~1 m/s denominator

        mask = (np.abs(lats) > 15.0)[:, None] * (lat_w > 0)
        w = lat_w * mask
        wsum = float(w.sum())
        return float((w * ag_sq / spd_sq).sum() / wsum) if wsum > 1e-9 else 0.0

    eq_w   = {m: 1.0 / len(models) for m in models}
    age_eq = _ageostrophic_sfc(_blend("msl", eq_w),
                               _blend("u10", eq_w),
                               _blend("v10", eq_w))
    if age_eq < 1e-9:
        return 0.0

    vw_p = per_var_weights.get("msl", eq_w)
    vw_u = per_var_weights.get("u10", eq_w)
    vw_v = per_var_weights.get("v10", per_var_weights.get("u10", eq_w))
    age_ag = _ageostrophic_sfc(_blend("msl", vw_p),
                               _blend("u10", vw_u),
                               _blend("v10", vw_v))
    return float((age_eq - age_ag) / age_eq)


def _mv_grpo_advantages(
    rewards_per_var: List[Dict[str, float]],  # G dicts {var: reward}
    var_weights:     Dict[str, float],         # variable importance weights
    lead_weight:     float = 1.0,              # physical lead-time scaling
    eps:             float = 1e-8,
) -> List[float]:
    """
    Multi-Variable GRPO advantage computation.

    Standard GRPO:  A_i  = (R_i - μ_G) / σ_G
    MV-GRPO:        A_i  = Σ_v  var_weight_v × (R_v_i - μ_G^v) / (σ_G^v + ε)
                         × lead_weight(lead_h)

    This provides per-variable gradient signals proportional to the physical
    importance of each meteorological field, and calibrates the learning pressure
    to the predictability regime of the given forecast lead time.
    """
    G = len(rewards_per_var)
    all_vars: set = set()
    for r in rewards_per_var:
        all_vars.update(r.keys())

    adv = [0.0] * G
    for var in all_vars:
        w_v = var_weights.get(var, 1.0 / max(len(all_vars), 1))
        r_v = [rewards_per_var[i].get(var, 0.0) for i in range(G)]
        mu  = float(np.mean(r_v))
        sig = float(np.std(r_v)) + eps
        for i in range(G):
            adv[i] += w_v * (r_v[i] - mu) / sig

    return [a * lead_weight for a in adv]


# ══════════════════════════════════════════════════════════════════
# Phase 0 (multimodal): Qwen3.5-9B multimodal SFT warmup
# ══════════════════════════════════════════════════════════════════

def VLSFTTrainer(cfg: dict, resume_from: Optional[str] = None) -> None:
    """
    Multimodal SFT warmup using Qwen3.5-9B (Qwen3VLProcessor) vision-language model.

    Input data: data/sft_real_forecasts_vl.jsonl
      Generated by: scripts/prepare_sft_from_real_forecasts.py --multimodal
      Each record is a 3-turn conversation: system / user (images + text) / assistant.

    Image composition (6 variables × (2 + n_models×2) images each, ~36–84 total):
      Variables: z500 / t850 / t500 / u500 / v500 / msl  (matches observable prompt statistics)
      Per variable:
        {var}_emean.png        — ensemble mean field (viridis / seismic colormap)
        {var}_spread.png       — ensemble spread (hot colormap, normalized ens_std)
        {var}_{model}.png      — raw forecast field per model
        {var}_{model}_anom.png — per-model anomaly map (RdBu_r, units: σ, clipped to ±3σ)
      n_models depends on the number of models actually available for each init_time (2–7).

    Image resolution:
      Original: 1029×606 px
      After Processor resize (min_pixels=128×256, max_pixels=256×512): ~150 tokens/image
      → 30 images ≈ 4500 image tokens; with text ~6850 tokens/sample (< 9216 limit)

    LoRA config (9B full params → 14.5M trainable params, 0.16%):
      target_modules: q/k/v/o_proj, gate/up/down_proj (all attention + FFN projections)
      r=8, alpha=16, dropout=0.05

    Logging:
      metrics_{timestamp}.log  — clean per-step metrics (loss / mean_token_accuracy / num_tokens / step_time_s)
      WandB project: agentcast-grpo

    Usage::
        # Single GPU (recommended, H20 97GB is sufficient)
        CUDA_VISIBLE_DEVICES=4 python train/train_agent.py \\
            --config train/config.yaml --phase sft_vl

        # Multi-GPU (optional, via accelerate)
        CUDA_VISIBLE_DEVICES=4,5 accelerate launch --num_processes=2 \\
            train/train_agent.py --config train/config.yaml --phase sft_vl
    """
    # ══════════════════════════════════════════════════════════════════
    # 0. Pre-flight checks: config / data file / dependencies
    # ══════════════════════════════════════════════════════════════════
    import os
    import logging as _logging
    import time as _time

    sft_cfg    = cfg.get("sft_warmup", {})
    train_cfg  = cfg["training"]
    log_cfg    = cfg["logging"]
    vl_cfg     = cfg.get("vl_model", {})

    if not sft_cfg.get("enabled", True):
        logger.info("[SFT-VL] Disabled, skipping")
        return

    data_path  = Path(sft_cfg.get("vl_data_path",
                                   str(_REPO_ROOT / "data/sft_real_forecasts_vl.jsonl")))
    model_path  = Path(vl_cfg.get("local_path", vl_cfg.get("backbone", "Qwen/Qwen3.5-9B")))
    lora_cfg    = cfg.get("sft_warmup", {}).get("lora", {})
    _use_lora   = bool(lora_cfg.get("enabled", True))
    _out_suffix = "sft_lora_qwen3.5_9B_vl" if _use_lora else "sft_full_qwen3.5_9B_vl"
    output_dir  = Path(train_cfg["output_dir"]) / _out_suffix
    # max_length for VL models: image tokens dominate.
    # Worst case (7 models, 4 vars): 4 × 16 images × 150 tok/img + text ~800 + response ~1024 ≈ 11424
    # vl_model.max_seq_length should be 16384; 32000 wastes ~4× attention memory → OOM on 4-GPU DDP.
    max_length = vl_cfg.get("max_seq_length", 16384)

    if not data_path.exists():
        logger.warning("[SFT-VL] Demonstration data not found: %s", data_path)
        logger.warning("  Generate it first: python scripts/prepare_sft_from_real_forecasts.py "
                       "--multimodal --output data/sft_real_forecasts_vl.jsonl")
        raise FileNotFoundError(f"SFT demonstration data not found: {data_path}")

    try:
        import torch
        import torch.nn.functional as F
        from transformers import AutoModelForCausalLM, AutoProcessor, Trainer, TrainingArguments
        from peft import get_peft_model, LoraConfig, TaskType
        import datasets as hf_datasets
        from PIL import Image as _PIL_Image
    except ImportError as e:
        logger.error("[SFT-VL] Missing dependency: %s", e)
        raise

    logger.info("[SFT-VL] Model path  : %s", model_path)
    logger.info("[SFT-VL] Demo data   : %s", data_path)
    logger.info("[SFT-VL] Output path : %s", output_dir)

    # ══════════════════════════════════════════════════════════════════
    # 1. Dedicated metrics log file
    #    Trainer.log() calls print() to stdout, which gets overwritten by tqdm \r
    #    and becomes unreadable in log files. Use a FileHandler to write directly
    #    to a file, bypassing stdout/tqdm entirely.
    # ══════════════════════════════════════════════════════════════════
    _log_dir = Path(train_cfg["output_dir"]).parent / "logs"
    _log_dir.mkdir(parents=True, exist_ok=True)
    _metrics_path = _log_dir / f"metrics_{_time.strftime('%Y%m%d_%H%M%S')}.log"
    _fh = _logging.FileHandler(str(_metrics_path), mode="w", encoding="utf-8")
    _fh.setLevel(_logging.INFO)
    _fh.setFormatter(_logging.Formatter("%(asctime)s  %(message)s"))
    logger.addHandler(_fh)
    logger.info("[SFT-VL] Metrics log: %s", _metrics_path)

    if log_cfg.get("wandb_project"):
        os.environ["WANDB_PROJECT"] = log_cfg["wandb_project"]

    # ══════════════════════════════════════════════════════════════════
    # 2. Processor + model + LoRA
    # ══════════════════════════════════════════════════════════════════
    # min/max_pixels limits dynamic resolution, compressing per-sample tokens from ~21k to ~6850
    processor = AutoProcessor.from_pretrained(
        str(model_path),
        min_pixels=128 * 256,   # 32768 px/image (preserves spatial structure)
        max_pixels=256 * 512,   # 131072 px/image (~150 tokens/image)
    )
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    model = vision_model_auto_class(model_path).from_pretrained(
        str(model_path),
        torch_dtype=torch.bfloat16,
    )
    model.config.use_cache = False  # KV cache must be disabled when using gradient_checkpointing

    if _use_lora:
        # LoRA: ~58M trainable params (r=16), ~95% memory saving vs full fine-tune
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_cfg.get("r", 16),
            lora_alpha=lora_cfg.get("alpha", 32),
            lora_dropout=lora_cfg.get("dropout", 0.05),
            target_modules=lora_cfg.get(
                "target_modules",
                ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            ),
            bias="none",
        )
        model = get_peft_model(model, peft_config)
        logger.info("[SFT-VL] LoRA mode: r=%d alpha=%d", peft_config.r, peft_config.lora_alpha)
    else:
        # Full fine-tune: all params trainable.
        # Memory estimate per GPU (bf16, gradient_checkpointing, ZeRO-2):
        #   weights ~18 GB  +  gradients ~18 GB  +  Adam states ~36 GB = ~72 GB
        #   + activations ~5 GB (gradient_checkpointing) → ~77 GB / 97 GB H20 ✓
        # Requires at least 1×H20 with ZeRO-3, or 2–4×H20 with ZeRO-2.
        logger.info(
            "[SFT-VL] Full fine-tune mode: %d total params (%.1fB)",
            sum(p.numel() for p in model.parameters()),
            sum(p.numel() for p in model.parameters()) / 1e9,
        )
    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()   # PEFT model
    else:
        total = sum(p.numel() for p in model.parameters())
        logger.info("[SFT-VL] trainable params: %d (%.2fB) || all params: %d (%.2fB) || trainable%%: 100.00",
                    total, total / 1e9, total, total / 1e9)

    # ══════════════════════════════════════════════════════════════════
    # 3. Dataset
    #    PyArrow cannot serialize content fields that mix str and list,
    #    so the entire messages sequence is serialized to a JSON string
    #    stored in the dataset; the collator deserializes it at runtime.
    # ══════════════════════════════════════════════════════════════════
    with open(data_path) as f:
        demos = [json.loads(l) for l in f if l.strip()]
    logger.info("[SFT-VL] Demonstration data: %d records", len(demos))

    # ── Train / val split by init_time hour ──────────────────────────
    # meta.init_time format: "YYYYMMDDHH" — last two chars are the UTC hour.
    # train_hours (e.g. [6, 18]) → training set
    # val_hours   (e.g. [0, 12]) → validation set
    # Records outside both configured sets are excluded.
    train_hours: set = set(sft_cfg.get("train_hours", [6, 18]))
    val_hours:   set = set(sft_cfg.get("val_hours",   [0, 12]))

    train_demos, val_demos, excluded_demos = split_by_init_hour(demos, train_hours, val_hours)
    logger.info("[SFT-VL] Split by hour — train: %d records (hours %s)  val: %d records (hours %s); excluded: %d",
                len(train_demos), sorted(train_hours), len(val_demos), sorted(val_hours), len(excluded_demos))

    def _to_dataset(recs: list) -> hf_datasets.Dataset:
        return hf_datasets.Dataset.from_list([
            {"messages_json": json.dumps(d["messages"], ensure_ascii=False)} for d in recs
        ])

    dataset     = _to_dataset(train_demos)
    val_dataset = _to_dataset(val_demos) if val_demos else None

    # ══════════════════════════════════════════════════════════════════
    # 4. VLDataCollator
    #    On each Trainer call:
    #      a) Load PIL images from file:// paths
    #      b) apply_chat_template → full text with vision tokens
    #      c) processor() → input_ids / pixel_values / mm_token_type_ids / image_grid_thw
    #      d) Re-encode prompt-only text to determine label masking boundary
    # ══════════════════════════════════════════════════════════════════
    collator = VLDataCollator(proc=processor, max_len=max_length)

    # ══════════════════════════════════════════════════════════════════
    # 5. VLSFTTrainer
    #    Extends Trainer with three additional metrics (written to both WandB
    #    and metrics_*.log):
    #      mean_token_accuracy : prediction accuracy on non-masked tokens (averaged over gradient_accumulation)
    #      num_tokens          : cumulative number of training tokens seen
    #      step_time_s         : wall-clock time per optimizer step
    # ══════════════════════════════════════════════════════════════════
    # Resolve </think> token id once, before the Trainer class is defined,
    # so it is captured in the closure of compute_loss without repeated encoding.
    _think_end_ids = processor.tokenizer.encode("</think>", add_special_tokens=False)
    _think_end_id  = _think_end_ids[-1] if _think_end_ids else None
    _loss_mode = sft_cfg.get("loss_mode", "paper")
    _rationale_smoothing = float(sft_cfg.get("rationale_label_smoothing", 0.5))
    _weight_smoothing = float(sft_cfg.get("weight_label_smoothing", 0.0))
    _think_loss_weight = float(sft_cfg.get("think_loss_weight", 0.3))
    logger.info("[SFT-VL] split-loss: mode=%s rationale_smoothing=%.2f weight_smoothing=%.2f",
                _loss_mode, _rationale_smoothing, _weight_smoothing)

    class VLSFTTrainer(Trainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._acc_buf:        list       = []
            self._tok_buf:        int        = 0   # label tokens — accumulates across grad-accum steps
            self._total_tok:      int        = 0   # cumulative label tokens (never resets)
            self._input_tok_step: int        = 0   # total input tokens this optimizer step
            self._label_tok_step: int        = 0   # total label tokens this optimizer step
            self._think_tok_step: int        = 0   # rationale label tokens this optimizer step
            self._json_tok_step:  int        = 0   # tool_call/JSON label tokens this optimizer step
            self._t0:             float|None = None

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            if self._t0 is None:
                self._t0 = _time.time()

            labels  = inputs.get("labels")
            outputs = model(**inputs)

            if labels is None or getattr(outputs, "logits", None) is None:
                raise ValueError("SFT model must return logits and supervised labels")
            loss, n_think_total, n_json_total = split_sft_loss(
                outputs.logits[..., :-1, :], labels[..., 1:], _think_end_id,
                mode=_loss_mode, rationale_smoothing=_rationale_smoothing,
                weight_smoothing=_weight_smoothing, legacy_think_weight=_think_loss_weight,
            )
            self._think_tok_step += n_think_total
            self._json_tok_step += n_json_total

            with torch.no_grad():
                # ── input token count: all non-padding positions ─────────────
                attn = inputs.get("attention_mask")
                if attn is not None:
                    self._input_tok_step += int(attn.sum().item())

                # ── label token count + accuracy ─────────────────────────────
                if labels is not None and getattr(outputs, "logits", None) is not None:
                    shift_logits = outputs.logits[..., :-1, :].contiguous()
                    shift_labels = labels[..., 1:].contiguous()
                    mask = shift_labels != -100
                    if mask.any():
                        n_correct = (shift_logits.argmax(-1)[mask] == shift_labels[mask]).sum().item()
                        n_tok     = mask.sum().item()
                        self._acc_buf.append(n_correct / n_tok)
                        self._tok_buf        += n_tok
                        self._label_tok_step += n_tok

            return (loss, outputs) if return_outputs else loss

        def log(self, logs: dict, start_time=None) -> None:
            if self._acc_buf:
                logs["mean_token_accuracy"] = sum(self._acc_buf) / len(self._acc_buf)
                self._acc_buf.clear()
            if self._tok_buf:
                self._total_tok += self._tok_buf
                logs["num_tokens"] = self._total_tok
                self._tok_buf = 0
            if self._input_tok_step:
                logs["input_tokens"] = self._input_tok_step
                self._input_tok_step = 0
            if self._label_tok_step:
                logs["label_tokens"] = self._label_tok_step
                self._label_tok_step = 0
            if self._think_tok_step:
                logs["think_tokens"] = self._think_tok_step
                self._think_tok_step = 0
            if self._json_tok_step:
                logs["json_tokens"] = self._json_tok_step
                self._json_tok_step = 0
            if self._t0 is not None:
                logs["step_time_s"] = _time.time() - self._t0
                self._t0 = None

            step = self.state.global_step if self.state else "?"
            logger.info("[step %s] %s", step,
                        " | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                   for k, v in sorted(logs.items())))

            super().log(logs, start_time) if start_time is not None else super().log(logs)

    # ══════════════════════════════════════════════════════════════════
    # 6. Training
    # ══════════════════════════════════════════════════════════════════
    warmup_steps = max(0, round(float(sft_cfg.get("warmup_ratio", 0.05)) * sft_cfg["steps"]))

    _eval_steps = int(sft_cfg.get("eval_steps", 200))
    trainer = VLSFTTrainer(
        model=model,
        train_dataset=dataset,
        eval_dataset=val_dataset,
        data_collator=collator,
        args=TrainingArguments(
            output_dir=str(output_dir),
            # ── steps & batch ────────────────────────────────────────
            max_steps=sft_cfg["steps"],
            per_device_train_batch_size=int(sft_cfg.get("batch_size", 1)),
            gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
            # ── optimizer ───────────────────────────────────────────
            learning_rate=float(sft_cfg.get("learning_rate", 1e-5)),
            weight_decay=float(train_cfg.get("weight_decay", 0.01)),
            lr_scheduler_type=train_cfg.get("lr_scheduler", "cosine"),
            warmup_steps=warmup_steps,
            # ── custom split loss handles rationale down-weighting ──────────
            label_smoothing_factor=0.0,
            # ── precision & memory ──────────────────────────────────
            bf16=train_cfg["bf16"],
            gradient_checkpointing=True,         # trade recomputation for memory (~95GB → ~55GB)
            gradient_checkpointing_kwargs={"use_reentrant": False},  # LoRA with frozen inputs still needs gradients
            # ── saving & logging ────────────────────────────────────
            save_steps=sft_cfg.get("save_steps", 100),
            save_total_limit=3,
            logging_steps=log_cfg.get("log_every_n_steps", 10),
            # ── evaluation ──────────────────────────────────────────
            eval_strategy="steps" if val_dataset is not None else "no",
            eval_steps=_eval_steps if val_dataset is not None else None,
            per_device_eval_batch_size=1,
            # ── DataLoader ──────────────────────────────────────────
            dataloader_num_workers=int(sft_cfg.get("dataloader_num_workers", 2)),
            remove_unused_columns=False,         # collator needs the messages_json field
            # ── monitoring ──────────────────────────────────────────
            report_to=["wandb"] if log_cfg.get("wandb_project") else ["none"],
            run_name="agentcast-sft-vl",
        ),
    )

    if resume_from:
        logger.info("[SFT-VL] Resuming from checkpoint: %s", resume_from)

    try:
        trainer.train(resume_from_checkpoint=resume_from or None)
    finally:
        # Always clean up the FileHandler to prevent duplicate handlers on repeated calls
        logger.removeHandler(_fh)
        _fh.close()

    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(output_dir))
    processor.save_pretrained(str(output_dir))
    _save_desc = "LoRA adapter" if _use_lora else "full model"
    logger.info("[SFT-VL] Complete. %s + processor saved to: %s", _save_desc, output_dir)


# ══════════════════════════════════════════════════════════════════
# Phase 1 VL: MV-GRPO RL training for Qwen3.5-9B VL
# ══════════════════════════════════════════════════════════════════

def run_vl_grpo_training(cfg: dict, resume_from: Optional[str] = None) -> None:
    """
    MV-GRPO (Multi-Variable Group Relative Policy Optimization) RL training
    for the Qwen3.5-9B vision-language model.

    Algorithm — contrasted with standard GRPO:

      Standard GRPO:  R_i  (scalar)     →  A_i  = (R_i − μ_G) / σ_G
      MV-GRPO:        {R_i^v} (vector)  →  A_i^v = (R_i^v − μ_G^v) / σ_G^v
                                            A_i   = Σ_v  w_v · A_i^v · φ(lead_h)

    Innovations:
      1. Per-variable reward decomposition — each meteorological variable v
         contributes a separate reward signal R_i^v = ΔWRMSE_v, so the policy
         gradient is shaped independently per variable rather than collapsed
         into a single scalar that may mask variable-specific errors.
      2. Physically-calibrated lead-time decay φ(lead_h) — medium-range
         forecasts (48–120 h) where ensemble spread is largest and most
         informative receive the strongest learning signal; short/long range
         are down-weighted to match their physical predictability characteristics.
      3. Asymmetric clip (eps_low / eps_high) — same as AgentFlow; prevents
         entropy collapse on negative-advantage rollouts while allowing
         larger positive steps when the model discovers better weighting strategies.
    """
    import time as _time

    try:
        import torch
        import torch.nn.functional as F
        from transformers import AutoProcessor
        from peft import LoraConfig, TaskType, get_peft_model, PeftModel
        from torch.optim import AdamW
        from torch.optim.lr_scheduler import CosineAnnealingLR
        try:
            from transformers.optimization import Adafactor
            _has_adafactor = True
        except ImportError:
            _has_adafactor = False
    except ImportError as e:
        logger.error("[VL-GRPO] Missing dependency: %s", e)
        raise

    import os
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    # ── DDP init ─────────────────────────────────────────────────────────
    _local_rank  = int(os.environ.get("LOCAL_RANK",  0))
    _world_size  = int(os.environ.get("WORLD_SIZE",  1))
    _is_main     = (_local_rank == 0)
    _ddp_enabled = (_world_size > 1)
    if _ddp_enabled:
        dist.init_process_group(backend="nccl", timeout=timedelta(hours=2))
        torch.cuda.set_device(_local_rank)

    # ── Config ────────────────────────────────────────────────────────────
    vl_cfg     = cfg["vl_model"]
    grpo_cfg   = cfg.get("vl_grpo", {})
    sft_cfg    = cfg["sft_warmup"]
    train_cfg  = cfg["training"]
    log_cfg    = cfg["logging"]
    reward_cfg = cfg.get("reward", {})

    G           = int(grpo_cfg.get("group_size", 4))
    temperature = float(grpo_cfg.get("temperature", 0.8))
    max_new_tok = int(grpo_cfg.get("max_new_tokens", 1024))
    beta        = float(grpo_cfg.get("kl_coeff", 0.001))
    eps_low     = float(grpo_cfg.get("eps_clip_low",  0.2))
    eps_high    = float(grpo_cfg.get("eps_clip_high", 0.28))
    total_steps = int(grpo_cfg.get("steps", 3000))
    save_steps  = int(grpo_cfg.get("save_steps", 200))
    lr          = float(grpo_cfg.get("learning_rate", 3e-6))
    parse_pen        = float(reward_cfg.get("parse_failure_penalty", -0.5))
    var_weights      = reward_cfg.get("var_weights",  {"z500": 0.4, "t850": 0.3, "t2m": 0.2, "msl": 0.1})
    _aux_var_weights = reward_cfg.get("aux_weights",  {"_fmt": 0.20, "_geo": 0.30})
    _full_var_weights = {**var_weights, **_aux_var_weights}
    _lw_cfg     = {int(k): float(v) for k, v in grpo_cfg.get("lead_weights", {}).items()}
    def _lead_w(lh: int) -> float:
        return _lw_cfg.get(lh, 0.7)

    data_path = Path(sft_cfg["vl_data_path"])
    if not data_path.exists():
        logger.error("[VL-GRPO] VL data file not found: %s", data_path)
        raise FileNotFoundError(f"VL-GRPO data not found: {data_path}")

    # ── Start checkpoint ────────────────────────────────────────────────
    _grpo_use_lora   = bool(grpo_cfg.get("use_lora", True))
    _grpo_sft_ckpt   = grpo_cfg.get("sft_checkpoint")          # explicit override in config

    def _latest_subckpt(parent: Path) -> Path:
        subs = sorted(parent.glob("checkpoint-*"),
                      key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else 0)
        return subs[-1] if subs else parent

    if resume_from:
        start_ckpt = Path(resume_from)
        logger.info("[VL-GRPO] Resuming from: %s", start_ckpt)
    elif _grpo_sft_ckpt:
        _explicit_ckpt = Path(_grpo_sft_ckpt)
        if _explicit_ckpt.exists():
            start_ckpt = _explicit_ckpt
            logger.info("[VL-GRPO] Using explicit sft_checkpoint: %s", start_ckpt)
        else:
            raise FileNotFoundError(f"Requested SFT checkpoint does not exist: {_explicit_ckpt}")
    elif not _grpo_use_lora:
        # Full-param RL: look for sft_full checkpoint dir
        sft_full = Path(train_cfg["output_dir"]) / "sft_full_qwen3.5_9B_vl"
        if sft_full.exists():
            start_ckpt = _latest_subckpt(sft_full)
            logger.info("[VL-GRPO] Full-param SFT checkpoint: %s", start_ckpt)
        else:
            raise FileNotFoundError(f"No full-parameter SFT checkpoint found in {sft_full}")
    else:
        sft_ckpt = Path(train_cfg["output_dir"]) / "sft_lora_qwen3.5_9B_vl"
        if sft_ckpt.exists():
            start_ckpt = _latest_subckpt(sft_ckpt)
            logger.info("[VL-GRPO] Using SFT checkpoint: %s", start_ckpt)
        else:
            raise FileNotFoundError(f"No SFT checkpoint found in {sft_ckpt}")

    output_dir = Path(train_cfg["output_dir"]) / "vl_grpo"
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── File log (rank 0 only) ────────────────────────────────────────────
    _log_dir = _REPO_ROOT / "logs"
    _log_dir.mkdir(exist_ok=True)
    _fh = None
    if _is_main:
        _fh = logging.FileHandler(str(_log_dir / f"vl_grpo_{_time.strftime('%Y%m%d_%H%M%S')}.log"))
        _fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        logger.addHandler(_fh)

    # ── Load training records ────────────────────────────────────────────
    all_records = []
    _n_bad = 0
    with open(data_path, encoding="utf-8") as _df:
        for _ln, _line in enumerate(_df, 1):
            if not _line.strip():
                continue
            try:
                all_records.append(json.loads(_line))
            except json.JSONDecodeError:
                _n_bad += 1
                logger.debug("[VL-GRPO] Skipping corrupt JSON at line %d", _ln)
    if _n_bad:
        logger.warning("[VL-GRPO] Skipped %d corrupt records in %s", _n_bad, data_path.name)
    val_hours = set(sft_cfg.get("val_hours", [0, 12]))
    train_hours = set(sft_cfg.get("train_hours", [6, 18]))
    train_records, _, excluded_records = split_by_init_hour(all_records, train_hours, val_hours)
    if _is_main:
        logger.info("[VL-GRPO] Training records: %d; excluded outside configured hours: %d",
                    len(train_records), len(excluded_records))

    # ── Lazy forecast + ERA5 stat cache ─────────────────────────────────
    # Grids are loaded on demand and kept for up to _MAX_CACHE entries.
    from env.forecast_cache import ForecastCache
    from env.config import KEY_VARS as _KEY_VARS
    from configs.path_config import (
        FORECAST_ROOT, NPZ_CACHE_DIR as _NPZ_CACHE_DIR, FC_INDEX_CACHE as _FC_INDEX_CACHE,
    )
    # ERA5: 2-tier cache (local precomputed/era5/{YYYYMMDDHH}.npz → NAS fallback)
    import sys as _sys
    _sft_scripts = str(Path(__file__).parent.parent / "scripts")
    if _sft_scripts not in _sys.path:
        _sys.path.insert(0, _sft_scripts)
    from prepare_sft_from_real_forecasts import load_era5_stat_grids_cached as _load_era5_cached
    from scipy.interpolate import RegularGridInterpolator as _RGI

    # npz_cache_root: 1.2 TB local cache (precomputed/npz_fc/)，fully skips NAS reads on cache hit
    # index_cache_path: persist the directory index to JSON，avoid scanning NAS on every restart (307s → <1s)
    _fc_cache  = ForecastCache(
        outputs_root=FORECAST_ROOT,
        npz_cache_root=_NPZ_CACHE_DIR,
        index_cache_path=_FC_INDEX_CACHE,
    )
    _s_lat     = np.linspace(90.0, -90.0, 361, dtype=np.float32)
    _s_lon     = np.linspace(0.0, 359.5,  720, dtype=np.float32)
    _lat_w     = np.cos(np.deg2rad(_s_lat)).clip(0.0)[:, np.newaxis]
    _lat_w    /= (_lat_w.mean() + 1e-12)
    _stat_cache: Dict[tuple, tuple] = {}
    _MAX_CACHE  = 300

    def _regrid_fc(arr: np.ndarray, src_lat: np.ndarray, src_lon: np.ndarray) -> Optional[np.ndarray]:
        try:
            lat = src_lat.astype(np.float64); lon = src_lon.astype(np.float64)
            d   = arr.astype(np.float64)
            if lat[0] > lat[-1]: lat, d = lat[::-1], d[::-1, :]
            if lon[-1] < float(_s_lon[-1]):
                lon = np.append(lon, 360.0); d = np.concatenate([d, d[:, :1]], axis=1)
            tgt_lat = np.clip(_s_lat[::-1].astype(np.float64), lat[0], lat[-1])
            lo, la  = np.meshgrid(_s_lon.astype(np.float64), tgt_lat)
            out = _RGI((lat, lon), d, method="linear", bounds_error=True)(
                np.stack([la.ravel(), lo.ravel()], 1)
            ).reshape(361, 720).astype(np.float32)
            return out[::-1].copy()
        except Exception:
            return None

    def _load_stat_grids(it_str: str, lead_h: int) -> Optional[tuple]:
        key = (it_str, lead_h)
        if key in _stat_cache:
            return _stat_cache[key]
        try:
            init_dt  = datetime.strptime(it_str, "%Y%m%d%H")
            valid_dt = init_dt + timedelta(hours=lead_h)
            # ERA5: local disk cache (precomputed/era5/{YYYYMMDDHH}.npz) → NAS fallback
            era5: Dict[str, np.ndarray] = _load_era5_cached(valid_dt)
            if not era5: return None

            fc_stat: Dict[str, Dict[str, np.ndarray]] = {}
            for m in _fc_cache.get_available_models(init_dt):
                fc = _fc_cache.load_forecast(m, init_dt, lead_h)
                if fc is None: continue
                mg = {v: g for v in _KEY_VARS if fc.has(v)
                      for g in [_regrid_fc(fc.get(v), fc.lat, fc.lon)] if g is not None}
                if mg: fc_stat[m] = mg
            if not fc_stat: return None

            if len(_stat_cache) >= _MAX_CACHE:
                _stat_cache.pop(next(iter(_stat_cache)))
            _stat_cache[key] = (fc_stat, era5)
            return _stat_cache[key]
        except Exception as exc:
            logger.debug("[VL-GRPO] stat load %s+%sh: %s", it_str, lead_h, exc)
            return None

    # ── Load processor + model ────────────────────────────────────────────
    max_len   = int(vl_cfg.get("max_seq_length", 16384))

    # Detect whether start_ckpt is a LoRA adapter-only dir or a full model dir.
    # Trainer saves only adapter weights (adapter_model.safetensors + adapter_config.json),
    # so we must load the base model separately and then apply the adapter.
    _adapter_cfg_path = start_ckpt / "adapter_config.json"
    _is_lora_ckpt = _adapter_cfg_path.exists()
    if _is_lora_ckpt:
        _ac = json.loads(_adapter_cfg_path.read_text())
        _base_path = Path(_ac.get("base_model_name_or_path", vl_cfg.get("local_path", vl_cfg["backbone"])))
        logger.info("[VL-GRPO] LoRA adapter checkpoint detected; base model: %s", _base_path)
    else:
        _base_path = start_ckpt

    # Processor: try checkpoint dir first; fall back to base model path if no tokenizer files present.
    # LoRA adapter dirs and full-param FSDP checkpoints often lack processor files.
    _vl_base_path = Path(vl_cfg.get("local_path", vl_cfg["backbone"]))
    for _proc_candidate in [start_ckpt, _base_path, _vl_base_path]:
        try:
            processor = AutoProcessor.from_pretrained(
                str(_proc_candidate),
                min_pixels=128 * 256,
                max_pixels=256 * 512,
            )
            logger.info("[VL-GRPO] Processor loaded from %s", _proc_candidate)
            break
        except (ValueError, OSError):
            continue
    else:
        raise RuntimeError(
            f"[VL-GRPO] Could not load processor from any of: "
            f"{start_ckpt}, {_base_path}, {_vl_base_path}"
        )
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    _AutoVL = vision_model_auto_class(_vl_base_path)

    # Load the actual SFT checkpoint (or the adapter's base) directly.  The
    # Transformers loader handles sharded weights and fails on incompatible files;
    # never silently substitute base weights for a requested full checkpoint.
    model, _loading_info = _AutoVL.from_pretrained(
        str(_base_path), dtype=torch.bfloat16,
        device_map={"": _local_rank}, local_files_only=True,
        output_loading_info=True,
    )
    if not _is_lora_ckpt:
        _issues = {key: _loading_info.get(key) for key in
                   ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
                   if _loading_info.get(key)}
        if _issues:
            raise RuntimeError(f"Full SFT checkpoint did not load exactly: {_issues}")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg = sft_cfg.get("lora", {})
    _ref_model: Optional["torch.nn.Module"] = None  # set for full-param RL only
    _use_full_param_rl = False

    if _is_lora_ckpt:
        # Case A: LoRA adapter checkpoint → resume LoRA training
        model = PeftModel.from_pretrained(model, str(start_ckpt), is_trainable=True)
        logger.info("[VL-GRPO] Loaded LoRA adapter from %s", start_ckpt)
        # The KL reference is the SFT policy, including its adapter, not the bare base model.
        _ref_model = _AutoVL.from_pretrained(str(_base_path), dtype=torch.bfloat16,
                                              device_map={"": _local_rank}, local_files_only=True)
        _ref_model = PeftModel.from_pretrained(_ref_model, str(start_ckpt), is_trainable=False)
    elif _grpo_use_lora:
        # Case B: full model checkpoint, but user wants LoRA RL → attach fresh LoRA
        import copy
        _ref_model = copy.deepcopy(model)
        peft_conf = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_cfg.get("r", 16), lora_alpha=lora_cfg.get("alpha", 32),
            lora_dropout=lora_cfg.get("dropout", 0.05),
            target_modules=lora_cfg.get("target_modules",
                ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]),
            bias="none",
        )
        model = get_peft_model(model, peft_conf)
        logger.info("[VL-GRPO] Fresh LoRA added: r=%d alpha=%d", peft_conf.r, peft_conf.lora_alpha)
    else:
        # Case C: full-param RL — all weights trainable; load separate frozen reference model
        for p in model.parameters():
            p.requires_grad_(True)
        _use_full_param_rl = True

        if _is_main:
            logger.info("[VL-GRPO] Full-param RL: loading frozen reference model from %s", _base_path)
        _ref_model = _AutoVL.from_pretrained(
            str(_base_path), dtype=torch.bfloat16,
            device_map={"": _local_rank}, local_files_only=True,
        )
        _ref_model.config.use_cache = False
        _ref_model.eval()
        for p in _ref_model.parameters():
            p.requires_grad_(False)

        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_total     = sum(p.numel() for p in model.parameters())
        if _is_main:
            logger.info("[VL-GRPO] Full-param RL: %d / %d trainable params (%.1f%%)",
                        n_trainable, n_total, 100.0 * n_trainable / n_total)

    if _ref_model is not None:
        _ref_model.eval()
        for p in _ref_model.parameters():
            p.requires_grad_(False)

    if not _use_full_param_rl:
        if _is_main:
            model.print_trainable_parameters()

    # ── DDP wrap policy model ─────────────────────────────────────────────
    # _raw_model: the underlying HF model (bypasses DDP) — used for generate(),
    # save_pretrained(), and _validate_model_kwargs patching.
    if _ddp_enabled:
        model = DDP(model, device_ids=[_local_rank], find_unused_parameters=False)
    _raw_model = model.module if _ddp_enabled else model

    # Qwen3.5 forward() accepts pixel_values/image_grid_thw/mm_token_type_ids via **kwargs,
    # so inspect.signature() doesn't list them and generate()'s _validate_model_kwargs raises.
    # Patch the instance to skip validation for VL-specific keys (forward handles them fine).
    _VL_PASSTHROUGH = frozenset({'pixel_values', 'image_grid_thw', 'mm_token_type_ids', 'image_sizes'})
    # Patch _raw_model (the underlying HF model, not the DDP wrapper).
    if hasattr(_raw_model, 'base_model') and hasattr(_raw_model.base_model, 'model'):
        _base_for_patch = _raw_model.base_model.model   # PeftModel path
    else:
        _base_for_patch = _raw_model                    # plain full-param model
    _orig_validate  = _base_for_patch.__class__._validate_model_kwargs

    def _vl_validate(self, model_kwargs):
        return _orig_validate(self, {k: v for k, v in model_kwargs.items()
                                     if k not in _VL_PASSTHROUGH})

    import types as _types
    _base_for_patch._validate_model_kwargs = _types.MethodType(_vl_validate, _base_for_patch)
    if _is_main:
        logger.info("[VL-GRPO] Patched _validate_model_kwargs to allow VL kwargs in generate()")

    # The reference is used only for forward passes, so it needs no generate() patch.

    device = torch.device(f"cuda:{_local_rank}")
    _trainable_params = [p for p in model.parameters() if p.requires_grad]
    if _use_full_param_rl and _has_adafactor:
        optimizer = Adafactor(
            _trainable_params,
            lr=lr,
            weight_decay=float(train_cfg.get("weight_decay", 0.01)),
            scale_parameter=False,
            relative_step=False,
            warmup_init=False,
        )
        if _is_main:
            logger.info("[VL-GRPO] Using Adafactor optimizer (full-param RL, reduces optimizer states 36GB→~3GB)")
    else:
        optimizer = AdamW(_trainable_params,
                          lr=lr, weight_decay=float(train_cfg.get("weight_decay", 0.01)))
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr * 0.1)

    # ── WandB (rank 0 only) ───────────────────────────────────────────────
    _use_wandb = _is_main and bool(log_cfg.get("wandb_project")) and os.environ.get("WANDB_DISABLED") != "true"
    if _use_wandb:
        try:
            import wandb
            wandb.init(project=log_cfg["wandb_project"], name="agentcast-vl-grpo",
                       config={"algorithm": "MV-GRPO", "G": G, "lr": lr, "beta": beta,
                               "world_size": _world_size})
        except Exception:
            _use_wandb = False

    # ── Inner: forward → per-token log-probs ─────────────────────────────
    def _token_log_probs(
        inp_ids, attention_mask, pv, igt, mmt, comp_ids, *, lora_on: bool,
    ) -> "torch.Tensor":
        full_ids = torch.cat([inp_ids, comp_ids], dim=1)
        kw: dict = {"input_ids": full_ids}
        if attention_mask is not None:
            kw["attention_mask"] = torch.cat([attention_mask, attention_mask.new_ones(comp_ids.shape)], dim=1)
        if pv  is not None: kw["pixel_values"]   = pv
        if igt is not None: kw["image_grid_thw"] = igt
        if mmt is not None:
            pad = mmt.new_zeros(1, full_ids.shape[1] - mmt.shape[1])
            kw["mm_token_type_ids"] = torch.cat([mmt, pad], dim=1)

        if not lora_on:
            if _ref_model is None:
                raise RuntimeError("SFT reference model is not available")
            with torch.no_grad():
                logits = _ref_model(**kw).logits
        else:
            logits = model(**kw).logits

        pl  = inp_ids.shape[1]
        cl  = comp_ids.shape[1]
        # Slice first to free the full (1, T_full, V) tensor before log_softmax.
        # Then compute log_softmax in chunks to avoid materializing (cl, V) ~900MB at once.
        comp_logits = logits[0, pl - 1: pl - 1 + cl, :].contiguous()  # (cl, V)
        del logits
        _CHUNK = 128
        lp_pieces = []
        for _ci in range(0, cl, _CHUNK):
            _chunk = comp_logits[_ci: _ci + _CHUNK, :]          # (chunk, V)
            _lp_c  = F.log_softmax(_chunk, dim=-1)               # (chunk, V)
            _ids_c = comp_ids[0, _ci: _ci + _CHUNK]              # (chunk,)
            lp_pieces.append(_lp_c.gather(1, _ids_c.unsqueeze(1)).squeeze(1))
            del _lp_c
        del comp_logits
        return torch.cat(lp_pieces)  # (cl,)

    # ── Build prompt inputs for RL rollout ───────────────────────────────
    # VLDataCollator is SFT-oriented (3-turn: system/user/assistant) and calls
    # messages[:-1] which strips the user turn when passed only prompt messages.
    # For RL we just need prompt tokens + pixel_values — call processor directly.
    _img_loader = VLDataCollator(proc=processor, max_len=max_len)  # reuse _load_images only

    def _prompt_inputs(record: dict) -> dict:
        msgs = (record.get("messages")
                or json.loads(record.get("messages_json", "[]")))
        prompt_msgs = [m for m in msgs if m["role"] != "assistant"]

        # Load PIL images (parallel, NFS-safe)
        images = _img_loader._load_images(prompt_msgs) or None

        # Build prompt text with generation prompt appended
        prompt_text = processor.apply_chat_template(
            prompt_msgs, tokenize=False, add_generation_prompt=True,
        )

        out = processor(
            text=[prompt_text],
            images=[images] if images else None,
            return_tensors="pt",
            truncation=True,
            max_length=max_len,
        )
        return out

    # ── Training loop ─────────────────────────────────────────────────────
    # Each rank uses a different RNG seed so workers draw different prompts.
    rng  = random.Random(42 + _local_rank)
    step = 0
    _t_prompt = _t_rollout = _t_reward = _t_backward = 0.0  # cumulative timers
    if _is_main:
        logger.info("[VL-GRPO] Starting MV-GRPO: %d steps  G=%d  β=%.4f  world_size=%d",
                    total_steps, G, beta, _world_size)
        logger.info("[VL-GRPO] Novel contributions: per-variable reward × lead-time decay")

    while step < total_steps:
        rec    = rng.choice(train_records)
        meta   = rec.get("meta", {})
        it_str = meta.get("init_time", "")
        lead_h = int(meta.get("lead_h", 72))
        _t0_step = _time.time()

        # 1. Build prompt inputs ──────────────────────────────────────────
        _t0 = _time.time()
        try:
            batch = _prompt_inputs(rec)
        except Exception as exc:
            import traceback as _tb
            logger.error("[VL-GRPO] prompt build failed (it=%s lead=%sh): %s\n%s",
                         it_str, lead_h, exc, _tb.format_exc())
            raise
        _t_prompt += _time.time() - _t0

        def _dev(t): return t.to(device) if t is not None else None
        inp_ids = _dev(batch["input_ids"])
        attention_mask = _dev(batch.get("attention_mask"))
        pv      = _dev(batch.get("pixel_values"))
        igt     = _dev(batch.get("image_grid_thw"))
        mmt     = _dev(batch.get("mm_token_type_ids"))

        # 2. Generate G rollouts ──────────────────────────────────────────
        _t0 = _time.time()
        _raw_model.eval()
        comp_ids_list: List["torch.Tensor"] = []
        comp_txt_list: List[str]            = []
        gen_kw = dict(input_ids=inp_ids, max_new_tokens=max_new_tok,
                      do_sample=True, temperature=temperature,
                      use_cache=True,  # generation is eval/no_grad; training still disables cache
                      pad_token_id=processor.tokenizer.eos_token_id,
                      stop_strings=["</tool_call>"],
                      tokenizer=processor.tokenizer)
        if attention_mask is not None: gen_kw["attention_mask"] = attention_mask
        if pv  is not None: gen_kw["pixel_values"]      = pv
        if igt is not None: gen_kw["image_grid_thw"]    = igt
        if mmt is not None: gen_kw["mm_token_type_ids"] = mmt

        with torch.no_grad():
            for _ in range(G):
                out   = _raw_model.generate(**gen_kw)
                c_ids = out[:, inp_ids.shape[1]:]
                c_txt = processor.tokenizer.decode(c_ids[0].tolist(), skip_special_tokens=True)
                comp_ids_list.append(c_ids)
                comp_txt_list.append(c_txt)
        _t_rollout += _time.time() - _t0

        # 3. Per-variable rewards ─────────────────────────────────────────
        # Three components:
        #   - WRMSE oracle reward  per key variable  (meteorological accuracy)
        #   - Format reward        (_fmt pseudo-var)  (tool call compliance)
        #   - Geostrophic reward   (_geo pseudo-var)  (physical consistency)
        _t0 = _time.time()
        stat_grids       = _load_stat_grids(it_str, lead_h)
        if stat_grids is None:
            raise RuntimeError(f"No forecast/ERA5 grids for {it_str} +{lead_h}h; cannot compute weather rewards")
        rewards_per_var: List[Dict[str, float]] = []
        _parsed_rollouts = 0
        for txt in comp_txt_list:
            pvw   = _parse_per_var_weights(txt)
            _parsed_rollouts += int(pvw is not None)
            r_fmt = _format_reward(pvw, txt)
            if pvw is None or stat_grids is None:
                rewards_per_var.append({"_fmt": r_fmt})
            else:
                fc_s, e5_s = stat_grids
                rd = _blend_per_var_and_score(pvw, fc_s, e5_s, _lat_w)
                rd["_fmt"] = r_fmt
                rd["_geo"] = _geostrophic_reward(pvw, fc_s, _lat_w, _s_lat)
                rewards_per_var.append(rd)

        if _is_main:
            logger.info("[VL-GRPO] Parsed rollouts: %d/%d; forecast members: %d; ERA5 variables: %d",
                        _parsed_rollouts, len(comp_txt_list), len(stat_grids[0]), len(stat_grids[1]))
        if not _parsed_rollouts:
            logger.warning("[VL-GRPO] No rollout contained parseable weights; weather reward was not exercised")

        # Scalar summary for logging: met variables + aux rewards
        # Parse failures keep parse_pen on the met component; aux still counted.
        r_scalars = []
        for rd in rewards_per_var:
            met = {v: r for v, r in rd.items() if not v.startswith("_")}
            aux = {v: r for v, r in rd.items() if v.startswith("_")}
            met_score = (sum(var_weights.get(v, 0.25) * rv for v, rv in met.items())
                         if met else parse_pen)
            aux_score = sum(_aux_var_weights.get(v, 0.1) * rv for v, rv in aux.items())
            r_scalars.append(met_score + aux_score)
        _t_reward += _time.time() - _t0

        # 4. MV-GRPO advantages (novel) ───────────────────────────────────
        # _full_var_weights includes meteorological + format + physics weights
        advantages = _mv_grpo_advantages(rewards_per_var, _full_var_weights, _lead_w(lead_h))

        # 5. Freeze the behavior-policy and SFT-reference log probabilities
        # before updating the policy. Compute each rollout separately to bound memory.
        _t0 = _time.time()
        with torch.no_grad():
            old_log_probs = [_token_log_probs(inp_ids, attention_mask, pv, igt, mmt, c, lora_on=True).detach()
                             for c in comp_ids_list]
            ref_log_probs = [_token_log_probs(inp_ids, attention_mask, pv, igt, mmt, c, lora_on=False).detach()
                             for c in comp_ids_list]
        _raw_model.train()
        optimizer.zero_grad()
        agg_loss_val = 0.0

        for c_ids, adv, old_lp, ref_lp in zip(comp_ids_list, advantages, old_log_probs, ref_log_probs):
            if c_ids.shape[1] == 0:
                continue
            lp = _token_log_probs(inp_ids, attention_mask, pv, igt, mmt, c_ids, lora_on=True)
            mask = (c_ids[0] != processor.tokenizer.eos_token_id).float()
            loss_i, _, _ = clipped_grpo_loss(lp, old_lp, ref_lp, adv, mask,
                                              eps_low, eps_high, beta)
            loss_i = loss_i / G
            loss_i.backward()
            agg_loss_val += loss_i.item()
            del lp, loss_i

        torch.cuda.empty_cache()  # once after all rollouts, before Adafactor temporaries
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        _t_backward += _time.time() - _t0
        step += 1

        # 6. Logging ──────────────────────────────────────────────────────
        # ── Per-term reward breakdown ────────────────────────────────────
        _fmt_vals  = [rd.get("_fmt", 0.0) for rd in rewards_per_var]
        _geo_vals  = [rd.get("_geo", 0.0) for rd in rewards_per_var]
        # WRMSE component only (met vars, no aux); parse-fail rollouts → parse_pen
        _wrmse_vals = []
        for rd in rewards_per_var:
            met = {v: r for v, r in rd.items() if not v.startswith("_")}
            _wrmse_vals.append(
                sum(var_weights.get(v, 0.25) * rv for v, rv in met.items())
                if met else parse_pen
            )
        # Per-key-variable mean rewards for fine-grained logging (all 8 KEY_VARS + aux)
        from env.config import KEY_VARS as _KEY_VARS
        _kv_means: Dict[str, float] = {}
        for kv in _KEY_VARS + ["_fmt", "_geo"]:
            vals = [rd.get(kv, float("nan")) for rd in rewards_per_var]
            finite = [x for x in vals if not (x != x)]  # filter nan
            _kv_means[kv] = float(np.mean(finite)) if finite else float("nan")

        mean_r   = float(np.mean(r_scalars))
        std_r    = float(np.std(r_scalars))
        loss_v   = float(agg_loss_val)
        t_total  = _time.time() - _t0_step
        gen_toks = int(np.mean([c.shape[1] for c in comp_ids_list])) if comp_ids_list else 0
        log_every = int(log_cfg.get("log_every_n_steps", 10))
        if _is_main and step % log_every == 0:
            kv_str = "  ".join(
                f"{k}={v:.3f}" for k, v in _kv_means.items() if v == v  # skip nan
            )
            logger.info(
                "[VL-GRPO] step=%4d/%d  loss=%.4f  "
                "R_total=%.3f±%.3f  R_wrmse=%.3f  R_fmt=%.3f  R_geo=%.3f  "
                "lead=%dh(w=%.1f)  gen_tok=%d  "
                "t/step=%.1fs [prompt=%.1f  rollout=%.1f  reward=%.1f  bwd=%.1f]  lr=%.2e  "
                "per-var: %s",
                step, total_steps, loss_v,
                mean_r, std_r,
                float(np.mean(_wrmse_vals)),
                float(np.mean(_fmt_vals)),
                float(np.mean(_geo_vals)),
                lead_h, _lead_w(lead_h), gen_toks,
                t_total,
                _t_prompt / step, _t_rollout / step,
                _t_reward / step, _t_backward / step,
                scheduler.get_last_lr()[0],
                kv_str,
            )
        if _use_wandb:
            import wandb
            wlog = {
                "vl_grpo/loss":          loss_v,
                "vl_grpo/R_total_mean":  mean_r,
                "vl_grpo/R_total_std":   std_r,
                "vl_grpo/R_wrmse":       float(np.mean(_wrmse_vals)),
                "vl_grpo/R_fmt":         float(np.mean(_fmt_vals)),
                "vl_grpo/R_geo":         float(np.mean(_geo_vals)),
                "vl_grpo/lead_h":        lead_h,
                "vl_grpo/t_prompt_s":    _t_prompt / step,
                "vl_grpo/t_rollout_s":   _t_rollout / step,
                "vl_grpo/t_reward_s":    _t_reward / step,
                "vl_grpo/t_backward_s":  _t_backward / step,
                "vl_grpo/gen_tokens":    gen_toks,
            }
            # Per-variable rewards to wandb
            for kv, val in _kv_means.items():
                if val == val:  # not nan
                    wlog[f"vl_grpo/R_{kv.lstrip('_')}"] = val
            wandb.log(wlog, step=step)
        if _is_main and step % save_steps == 0:
            ckpt = output_dir / f"checkpoint-{step}"
            _raw_model.save_pretrained(str(ckpt)); processor.save_pretrained(str(ckpt))
            logger.info("[VL-GRPO] Saved checkpoint: %s", ckpt)
            # Keep only the last 4 checkpoints
            _all_ckpts = sorted(output_dir.glob("checkpoint-*"),
                                key=lambda p: int(p.name.split("-")[1]))
            for _old in _all_ckpts[:-4]:
                shutil.rmtree(str(_old))
                logger.info("[VL-GRPO] Removed old checkpoint: %s", _old)

    # ── Final save (rank 0) ──────────────────────────────────────────────
    if _ddp_enabled:
        dist.barrier()
    if _is_main:
        final = output_dir / "final"
        _raw_model.save_pretrained(str(final)); processor.save_pretrained(str(final))
        logger.info("[VL-GRPO] Complete. Model saved to: %s", final)
    if _use_wandb:
        import wandb; wandb.finish()
    if _fh is not None:
        logger.removeHandler(_fh); _fh.close()
    if _ddp_enabled:
        dist.destroy_process_group()


# ══════════════════════════════════════════════════════════════════
# Main entry point
# ══════════════════════════════════════════════════════════════════

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="AgentCast training — Qwen3.5-9B VL ensemble weather forecasting",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Training phases:
  sft_vl  : VL SFT — fine-tune Qwen3.5-9B VL on multimodal SFT data
  vl_grpo : MV-GRPO RL — per-variable reward RL for Qwen3.5-9B VL
        """,
    )
    parser.add_argument("--config", default="train/config.yaml")
    parser.add_argument(
        "--phase", choices=["sft_vl", "vl_grpo"], default="sft_vl",
    )
    parser.add_argument("--resume", default=None, help="Resume training from a checkpoint path")
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.phase == "sft_vl":
        VLSFTTrainer(cfg, resume_from=args.resume)

    if args.phase == "vl_grpo":
        run_vl_grpo_training(cfg, resume_from=args.resume)

    logger.info("[AgentCast] Training complete")


if __name__ == "__main__":
    main()
