"""Weight initialisation.

All functions write directly into the tensor's native buffer through numpy,
then copy back, so the parameters stay float32 tensors owned by the engine.
"""

from __future__ import annotations

import math

import numpy as np

from .._C import Tensor, from_numpy
from ..random import generator


def _write(tensor: Tensor, values: np.ndarray) -> Tensor:
    data = np.ascontiguousarray(values.astype(np.float32, copy=False))
    if list(data.shape) != list(tensor.shape):
        raise ValueError("init: shape mismatch")
    tensor.copy_(from_numpy(data, False))
    return tensor


def _np(tensor: Tensor) -> np.ndarray:
    return tensor.detach().to_numpy().astype(np.float64, copy=True)


def zeros_(tensor: Tensor) -> Tensor:
    return _write(tensor, np.zeros(list(tensor.shape), dtype=np.float32))


def ones_(tensor: Tensor) -> Tensor:
    return _write(tensor, np.ones(list(tensor.shape), dtype=np.float32))


def constant_(tensor: Tensor, value: float) -> Tensor:
    return _write(tensor, np.full(list(tensor.shape), value, dtype=np.float32))


def normal_(tensor: Tensor, mean: float = 0.0, std: float = 1.0) -> Tensor:
    return _write(tensor, generator().normal(mean, std, list(tensor.shape)))


def uniform_(tensor: Tensor, low: float = 0.0, high: float = 1.0) -> Tensor:
    return _write(tensor, generator().uniform(low, high, list(tensor.shape)))


def kaiming_uniform_(tensor: Tensor, a: float = math.sqrt(5.0)) -> Tensor:
    """He initialisation, matching the standard fan-in formula."""
    fan_in = tensor.size(-1)
    gain = math.sqrt(2.0 / (1.0 + a * a))
    bound = gain * math.sqrt(3.0 / fan_in)
    return _write(tensor, generator().uniform(-bound, bound, list(tensor.shape)))


def xavier_uniform_(tensor: Tensor) -> Tensor:
    fan_in, fan_out = tensor.size(-1), tensor.size(0)
    bound = math.sqrt(6.0 / (fan_in + fan_out))
    return _write(tensor, generator().uniform(-bound, bound, list(tensor.shape)))


def orthogonal_(tensor: Tensor, gain: float = 1.0) -> Tensor:
    rows, cols = tensor.size(0), tensor.size(1)
    flat = generator().normal(0.0, 1.0, (max(rows, cols), min(rows, cols)))
    q, r = np.linalg.qr(flat)
    q = q * np.sign(np.diag(r))
    if rows < cols:
        q = q.T
    return _write(tensor, q[:rows, :cols] * gain)
