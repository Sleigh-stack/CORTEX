"""Numerical gradient checking.

The analytic gradient comes from the native autograd engine; the reference is a
central finite difference computed on float64 tensors. This is the test that
keeps the backward rules honest.
"""

from __future__ import annotations

import numpy as np

from .._C import Tensor, from_numpy


def _evaluate(fn, tensor: Tensor, values: np.ndarray) -> float:
    tensor.copy_(from_numpy(np.ascontiguousarray(values, dtype=np.float64), False))
    out = fn()
    if out.numel != 1:
        raise ValueError("gradcheck functions must return a single-element tensor")
    return float(out.item())


def numeric_gradient(fn, tensor: Tensor, eps: float = 1e-6) -> np.ndarray:
    base = tensor.detach().to_numpy().astype(np.float64, copy=True)
    flat = base.reshape(-1)
    grad = np.zeros_like(flat)
    for i in range(flat.size):
        original = flat[i]
        flat[i] = original + eps
        plus = _evaluate(fn, tensor, base)
        flat[i] = original - eps
        minus = _evaluate(fn, tensor, base)
        flat[i] = original
        grad[i] = (plus - minus) / (2 * eps)
    tensor.copy_(from_numpy(base, False))
    return grad.reshape(base.shape)


def gradcheck(fn, tensors, eps: float = 1e-6, atol: float = 1e-5, rtol: float = 1e-4) -> bool:
    """Compare analytic and numerical gradients for every tensor in ``tensors``."""
    for tensor in tensors:
        if tensor.dtype != "float64":
            raise ValueError("gradcheck needs float64 tensors")
        tensor.zero_grad()
    out = fn()
    out.backward()
    for tensor in tensors:
        analytic = tensor.grad
        if analytic is None:
            raise AssertionError("no gradient was produced for a tensor that requires one")
        expected = numeric_gradient(fn, tensor, eps)
        got = analytic.to_numpy().astype(np.float64)
        if not np.allclose(got, expected, atol=atol, rtol=rtol):
            diff = np.abs(got - expected)
            worst = float(diff.max()) if diff.size else 0.0
            raise AssertionError(f"gradient mismatch: max abs error {worst:.3e}")
    return True
