#!/usr/bin/env python3
"""Build a diagnostic Qwen3.5-VL checkpoint from text SFT and base vision weights.

This reconstruction does not establish how the historical checkpoint was trained.
"""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-model', required=True, help='Local official Qwen3.5-9B multimodal model')
    parser.add_argument('--text-weights', required=True, help='Text-only SFT model.safetensors')
    parser.add_argument('--output', required=True, help='New output directory; must not already exist')
    args = parser.parse_args()

    import torch
    from safetensors import safe_open
    from transformers import AutoModelForImageTextToText, AutoProcessor

    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    model, info = AutoModelForImageTextToText.from_pretrained(
        args.base_model, dtype=torch.bfloat16, device_map='cpu',
        local_files_only=True, output_loading_info=True,
    )
    issues = {key: info[key] for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs') if info.get(key)}
    if issues:
        raise RuntimeError(f'Base checkpoint failed strict loading: {issues}')
    state = model.state_dict()
    with safe_open(args.text_weights, framework='pt', device='cpu') as weights:
        keys = list(weights.keys())
        missing = [key for key in keys if key not in state]
        mismatch = [key for key in keys if key in state and weights.get_slice(key).get_shape() != list(state[key].shape)]
        remaining = set(state) - set(keys)
        if not keys or missing or mismatch or not remaining or any('visual' not in key for key in remaining):
            raise ValueError(f'Unexpected checkpoint layout: missing={missing[:5]}, shape={mismatch[:5]}, remaining={sorted(remaining)[:5]}')
        with torch.no_grad():
            for key in keys:
                state[key].copy_(weights.get_tensor(key))
    output.mkdir(parents=True)
    model.save_pretrained(str(output), safe_serialization=True, max_shard_size='5GB')
    AutoProcessor.from_pretrained(args.base_model, local_files_only=True).save_pretrained(str(output))
    print(f'Saved diagnostic BF16 reconstruction: {len(keys)} text tensors, {len(remaining)} base visual tensors')
    print('The visual tensors come from the base model; this is not proof of historical visual training.')


if __name__ == '__main__':
    main()
