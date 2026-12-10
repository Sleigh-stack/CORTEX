"""Tensor creation helpers and numpy interop."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from ._C import Tensor, from_numpy


def _shape(shape: Sequence[int] | int) -> tuple[int, ...]:
    return (int(shape),) if isinstance(shape, int) else tuple(int(d) for d in shape)


def tensor(data: Any, dtype: str = "float32", requires_grad: bool = False) -> Tensor:
    """Create a tensor from nested Python lists or a numpy array."""
    array = np.array(data, dtype=np.float64 if dtype == "float64" else np.float32, order="C")
    return from_numpy(array, requires_grad)


def zeros_like(t: Tensor, requires_grad: bool = False) -> Tensor:
    from ._C import zeros

    return zeros(t.shape, t.dtype, requires_grad)


def ones_like(t: Tensor, requires_grad: bool = False) -> Tensor:
    from ._C import ones

    return ones(t.shape, t.dtype, requires_grad)


def randn(shape: Sequence[int], requires_grad: bool = False) -> Tensor:
    from .random import randn as _randn

    return _randn(shape, requires_grad=requires_grad)


def numpy(t: Tensor) -> np.ndarray:
    """Copy the tensor contents out to a numpy array."""
    return t.to_numpy()


def batch_matmul(a: Tensor, b: Tensor) -> Tensor:
    """Matrix multiply the last two dimensions, looping over leading ones.

    The native kernel is 2-D, so batched products are unrolled here. This keeps
    the engine small and is fast enough for the models shipped with CORTEX.
    """
    from ._C import matmul

    if a.ndim == 2 and b.ndim == 2:
        return matmul(a, b)
    a_shape = list(a.shape)
    b_shape = list(b.shape)
    batch = a_shape[:-2]
    if b_shape[:-2] != batch:
        raise ValueError(f"batch_matmul: batch dims differ: {a_shape} vs {b_shape}")
    m, k = a_shape[-2], a_shape[-1]
    n = b_shape[-1]
    count = 1
    for d in batch:
        count *= d
    a2 = a.reshape([count, m, k])
    b2 = b.reshape([count, k, n])
    out = None
    for i in range(count):
        piece = matmul(a2[i], b2[i])
        out = piece.unsqueeze(0) if out is None else concat([out, piece.unsqueeze(0)], dim=0)
    assert out is not None
    return out.reshape(batch + [m, n])


def concat(tensors: Sequence[Tensor], dim: int = 0) -> Tensor:
    """Concatenate along an existing dimension (copy, autograd-safe)."""
    from ._C import zeros

    if not tensors:
        raise ValueError("concat needs at least one tensor")
    first = tensors[0]
    shape = list(first.shape)
    shape[dim] = sum(t.size(dim) for t in tensors)
    out = zeros(shape, first.dtype)
    offset = 0
    for t in tensors:
        n = t.size(dim)
        target = out.narrow(dim, offset, n)
        target.copy_into(t)
        offset += n
    return out
