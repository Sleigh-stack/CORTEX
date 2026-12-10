"""Gradient clipping, applied in place to the accumulated gradients."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .._C import Tensor


def grad_norm(params: Iterable[Tensor]) -> float:
    """Global L2 norm over every gradient that exists."""
    total = 0.0
    for p in params:
        g = p.grad
        if g is None:
            continue
        values = g.to_numpy().astype(np.float64, copy=False)
        total += float(np.dot(values.reshape(-1), values.reshape(-1)))
    return float(np.sqrt(total))


def clip_grad_norm_(params: Iterable[Tensor], max_norm: float, eps: float = 1e-6) -> float:
    """Scale all gradients so their global norm is at most ``max_norm``.

    Returns the norm measured before clipping, so a caller can log it.
    """
    params = list(params)
    if max_norm <= 0:
        raise ValueError("max_norm must be positive")
    norm = grad_norm(params)
    if norm > max_norm:
        scale = max_norm / (norm + eps)
        for p in params:
            if p.grad is not None:
                p.grad.mul_(scale)
    return norm


def clip_grad_value_(params: Iterable[Tensor], clip_value: float) -> None:
    """Clamp every gradient element into ``[-clip_value, clip_value]``."""
    if clip_value <= 0:
        raise ValueError("clip_value must be positive")
    for p in params:
        g = p.grad
        if g is None:
            continue
        values = g.to_numpy().astype(np.float32, copy=False)
        clipped = np.clip(values, -clip_value, clip_value)
        if not np.array_equal(values, clipped):
            from .._C import from_numpy

            g.copy_(from_numpy(np.ascontiguousarray(clipped), False))
