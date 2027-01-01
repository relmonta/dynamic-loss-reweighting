"""Diagnostics for gradient conflict between loss terms."""

from typing import Iterable

import torch


def _flat_grad(loss: torch.Tensor, params: Iterable[torch.Tensor]) -> torch.Tensor:
    params = list(params)
    grads = torch.autograd.grad(
        loss,
        params,
        retain_graph=True,
        allow_unused=True,
    )
    pieces = []
    for grad, param in zip(grads, params):
        if grad is None:
            pieces.append(torch.zeros_like(param).reshape(-1))
        else:
            pieces.append(grad.detach().reshape(-1))
    if not pieces:
        return torch.zeros(0)
    return torch.cat(pieces)


def gradient_cosine(
    loss_a: torch.Tensor,
    loss_b: torch.Tensor,
    params: Iterable[torch.Tensor],
) -> float:
    """Cosine similarity between gradients of two scalar losses."""
    ga = _flat_grad(loss_a, params)
    gb = _flat_grad(loss_b, params)
    denom = ga.norm() * gb.norm()
    if float(denom) <= 1e-12:
        return 0.0
    return float((ga @ gb) / denom)
