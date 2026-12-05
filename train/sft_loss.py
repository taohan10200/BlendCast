"""Token-region SFT losses for the rationale and structured decision."""


def split_sft_loss(logits, labels, think_end_id, *, mode="paper", rationale_smoothing=0.5,
                   weight_smoothing=0.0, legacy_think_weight=0.3):
    """Return (loss, rationale token count, decision token count).

    `logits` and `labels` are already shifted for next-token prediction.
    In paper mode each nonempty region contributes its mean cross entropy.
    Legacy mode preserves the previous token-weighted hard-CE calculation.
    """
    import torch
    import torch.nn.functional as F

    if mode not in {"paper", "legacy"}:
        raise ValueError(f"Unknown SFT loss mode: {mode}")
    if think_end_id is None:
        raise ValueError("Cannot determine the </think> token id for split loss")
    if not 0.0 <= rationale_smoothing <= 1.0 or not 0.0 <= weight_smoothing <= 1.0:
        raise ValueError("Label smoothing must be between 0 and 1")
    rationale_sum = logits.new_zeros((), dtype=torch.float32)
    decision_sum = logits.new_zeros((), dtype=torch.float32)
    n_rationale = n_decision = 0
    for row_logits, row_labels in zip(logits, labels):
        valid = row_labels != -100
        if not valid.any():
            continue
        ends = ((row_labels == think_end_id) & valid).nonzero(as_tuple=True)[0]
        if not ends.numel():
            raise ValueError("SFT example has no </think> delimiter in its supervised labels")
        split = int(ends[-1].item()) + 1
        rationale_mask = valid.clone(); rationale_mask[split:] = False
        decision_mask = valid.clone(); decision_mask[:split] = False
        if rationale_mask.any():
            rationale_sum = rationale_sum + F.cross_entropy(
                row_logits[rationale_mask].float(), row_labels[rationale_mask],
                label_smoothing=rationale_smoothing if mode == "paper" else 0.0,
                reduction="sum")
            n_rationale += int(rationale_mask.sum().item())
        if decision_mask.any():
            decision_sum = decision_sum + F.cross_entropy(
                row_logits[decision_mask].float(), row_labels[decision_mask],
                label_smoothing=weight_smoothing if mode == "paper" else 0.0,
                reduction="sum")
            n_decision += int(decision_mask.sum().item())
    if not n_rationale or not n_decision:
        raise ValueError("SFT batch must contain supervised rationale and decision tokens")
    if mode == "paper":
        loss = rationale_sum / n_rationale + decision_sum / n_decision
    else:
        denom = legacy_think_weight * n_rationale + n_decision
        if denom <= 0:
            raise ValueError("SFT loss has zero total token weight")
        loss = (legacy_think_weight * rationale_sum + decision_sum) / denom
    return loss, n_rationale, n_decision
