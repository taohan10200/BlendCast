# Training Guide

This guide describes the training implementation. The default loss implements the final paper’s stated split smoothing; the 5,000-step full-parameter configuration was not rerun for the reported results. Reproduction of the reported results remains unverified.

## Configuration

Training is controlled by `train/config.yaml`. The most important sections are:

- `vl_model`: base VLM path and sequence length.
- `sft_warmup`: SFT data, learning rate, evaluation split, LoRA settings, and loss weights.
- `vl_grpo`: rollout count, sampling temperature, KL coefficient, reward weights, and checkpoint cadence.

## SFT

Run:

```bash
python train/train_agent.py --config train/config.yaml --phase sft_vl
```

The SFT stage teaches the model to produce the required response format:

```xml
<think>...</think>
<tool_call>{"name":"finalize_ensemble","arguments":{"per_var_weights":...}}</tool_call>
```

The default `loss_mode: paper` sums mean cross-entropy for the rationale region (label smoothing 0.5) and the decision region (label smoothing 0). The previous token-weighted hard-CE loss is available as `loss_mode: legacy` with `think_loss_weight`. This update follows the paper’s stated objective but has not been shown to reproduce the original training run.

## LoRA

Enable LoRA in `train/config.yaml`:

```yaml
sft_warmup:
  lora:
    enabled: true
    r: 16
    alpha: 32
```

Then run the same SFT command. Do not change LoRA rank or target modules when resuming an existing adapter checkpoint.

## MV-GRPO

Run:

```bash
python train/train_agent.py --config train/config.yaml --phase vl_grpo
```

MV-GRPO samples multiple rollouts per prompt, computes per-variable rewards from ERA5-verified forecast errors, normalizes advantages within the group, and updates the policy with a KL penalty against the reference model.

## Practical Notes

- Keep SFT data and serving prompts aligned.
- Validate JSON parsing before long RL runs.
- Monitor `json_tokens`, `think_tokens`, `label_tokens`, `mean_token_accuracy`, and `loss` together.
- A high total loss can be normal when many labels are active over a large vocabulary; inspect token accuracy and region-specific losses before drawing conclusions.
- Use small date ranges for dry runs before full-year training or inference.
