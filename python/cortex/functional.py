"""Stateless differentiable operations.

These functions wrap the native kernels. Nothing is simulated: each call runs
the C++ implementation and records the matching backward rule.
"""

from __future__ import annotations

import numpy as np

from . import _C as C
from ._C import Tensor
from .random import generator


def relu(x: Tensor) -> Tensor:
    return C.relu(x)


def gelu(x: Tensor) -> Tensor:
    return C.gelu(x)


def sigmoid(x: Tensor) -> Tensor:
    return C.sigmoid(x)


def tanh(x: Tensor) -> Tensor:
    return C.tanh(x)


def exp(x: Tensor) -> Tensor:
    return C.exp(x)


def log(x: Tensor) -> Tensor:
    return C.log(x)


def sqrt(x: Tensor) -> Tensor:
    return C.sqrt(x)


def softmax(x: Tensor, dim: int = -1) -> Tensor:
    return C.softmax(x, dim)


def log_softmax(x: Tensor, dim: int = -1) -> Tensor:
    return C.log_softmax(x, dim)


def linear(x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    """y = x @ weight.T + bias, with any number of leading dimensions."""
    squeeze = 0
    if x.ndim == 1:
        x = x.unsqueeze(0)
        squeeze = 1
    shape = list(x.shape)
    rows = 1
    for d in shape[:-1]:
        rows *= d
    flat = x.reshape([rows, shape[-1]])
    out = C.matmul(flat, weight.transpose(0, 1))
    if bias is not None:
        out = out + bias
    out = out.reshape(shape[:-1] + [weight.size(0)])
    return out.squeeze(0) if squeeze else out


def embedding(weight: Tensor, indices) -> Tensor:
    idx = [int(i) for i in np.asarray(indices).reshape(-1)]
    out = C.embedding(weight, idx)
    return out


def dropout(x: Tensor, p: float, training: bool) -> Tensor:
    if not training or p <= 0.0:
        return x
    if p >= 1.0:
        raise ValueError("dropout probability must be < 1")
    keep = generator().random(tuple(x.shape)) >= p
    mask = C.from_numpy(keep.astype(np.float32), False)
    return (x * mask) * (1.0 / (1.0 - p))


def layer_norm(x: Tensor, weight: Tensor, bias: Tensor, eps: float = 1e-5) -> Tensor:
    return C.layer_norm(x, weight, bias, eps)


def scaled_dot_product_attention(q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None = None) -> Tensor:
    """q, k, v: [B, H, T, Dh]; mask: additive [T, T], 0 visible and a large
    negative value for blocked positions (see nn.causal_mask)."""
    scale = 1.0 / (q.size(-1) ** 0.5)
    kt = k.transpose(q.ndim - 1, q.ndim - 2)
    mm = C.batched_matmul if q.ndim > 2 else C.matmul
    scores = mm(q, kt) * scale
    if mask is not None:
        scores = scores + mask
    weights = C.softmax(scores, -1)
    return mm(weights, v)
