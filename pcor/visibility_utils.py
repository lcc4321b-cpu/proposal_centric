from __future__ import annotations

import torch


def visibility_weight_lookup(
    tokens: torch.Tensor,
    weights: list[float] | tuple[float, ...] | None,
    *,
    default: float = 1.0,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if tokens.numel() == 0:
        dtype = dtype or torch.float32
        return torch.zeros((0,), device=tokens.device, dtype=dtype)

    dtype = dtype or torch.float32
    if not weights:
        return torch.full(tokens.shape, float(default), device=tokens.device, dtype=dtype)

    max_token = int(tokens.max().item()) if tokens.numel() > 0 else 0
    lut_len = max(len(weights), max_token + 1)
    lut = torch.full((lut_len,), float(default), device=tokens.device, dtype=dtype)
    lut[: len(weights)] = torch.tensor([float(v) for v in weights], device=tokens.device, dtype=dtype)
    token_idx = tokens.long().clamp(min=0, max=lut_len - 1)
    return lut.index_select(0, token_idx)


def weighted_loss_mean(losses: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
    if losses.numel() == 0:
        return losses.new_tensor(0.0)
    if weights is None or weights.numel() == 0:
        return losses.mean()
    denom = weights.sum().clamp(min=1e-6)
    return (losses * weights).sum() / denom
