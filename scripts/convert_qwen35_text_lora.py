#!/usr/bin/env python3
"""Map a text-only Qwen3.5 LoRA adapter onto its multimodal language model."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-model', required=True, help='Local official Qwen3.5 multimodal model')
    parser.add_argument('--adapter', required=True, help='Text-only LoRA adapter directory')
    parser.add_argument('--output', required=True, help='New output directory; must not already exist')
    args = parser.parse_args()

    from accelerate import init_empty_weights
    from peft import PeftConfig, get_peft_model
    from safetensors.torch import load_file, save_file
    from transformers import AutoConfig, AutoModelForImageTextToText

    source, output = Path(args.adapter), Path(args.output)
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    weights = load_file(str(source / 'adapter_model.safetensors'))
    old = 'base_model.model.model.layers.'
    new = 'base_model.model.model.language_model.layers.'
    if not weights or not all(key.startswith(old) for key in weights):
        raise ValueError('Adapter keys do not have the expected text-only Qwen3.5 prefix')
    converted = {key.replace(old, new, 1): value for key, value in weights.items()}
    with init_empty_weights():
        model = AutoModelForImageTextToText.from_config(AutoConfig.from_pretrained(args.base_model, local_files_only=True))
        model = get_peft_model(model, PeftConfig.from_pretrained(str(source)))
    targets = {key.replace('.default.weight', '.weight'): value for key, value in model.state_dict().items() if '.lora_' in key}
    mismatch = [key for key in converted if key in targets and converted[key].shape != targets[key].shape]
    if set(converted) != set(targets) or mismatch:
        raise ValueError(f'Adapter does not exactly match target: missing={len(set(targets)-set(converted))}, unexpected={len(set(converted)-set(targets))}, shape={mismatch[:5]}')
    config = json.loads((source / 'adapter_config.json').read_text())
    config['base_model_name_or_path'] = args.base_model
    output.mkdir(parents=True)
    save_file(converted, str(output / 'adapter_model.safetensors'), metadata={'format': 'pt'})
    (output / 'adapter_config.json').write_text(json.dumps(config, indent=2) + '\n')
    print(f'Saved {len(converted)} adapter tensors with mapped keys and unchanged values')
    print('The vision encoder remains the base model; this is not proof of historical visual training.')


if __name__ == '__main__':
    main()
