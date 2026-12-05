"""Clipped GRPO loss for one generated completion."""


def clipped_grpo_loss(log_probs, old_log_probs, ref_log_probs, advantage, mask,
                      eps_low, eps_high, kl_coeff):
    import torch

    if not (log_probs.shape == old_log_probs.shape == ref_log_probs.shape == mask.shape):
        raise ValueError("GRPO token log probabilities and mask must have the same shape")
    if eps_low < 0 or eps_high < 0:
        raise ValueError("Clipping bounds must be nonnegative")
    denominator = mask.sum().clamp(min=1.0)
    ratio = torch.exp(log_probs - old_log_probs.detach())
    clipped_ratio = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
    advantage = torch.as_tensor(advantage, dtype=ratio.dtype, device=ratio.device)
    policy_loss = -(torch.minimum(ratio * advantage, clipped_ratio * advantage) * mask).sum() / denominator
    delta = ref_log_probs.detach() - log_probs
    kl = ((torch.exp(delta) - delta - 1.0) * mask).sum() / denominator
    return policy_loss + kl_coeff * kl, policy_loss, kl
