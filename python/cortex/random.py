"""Deterministic random number helpers.

CORTEX keeps one process-wide generator so that initialisation, dropout masks
and data shuffling can all be made reproducible with ``cortex.manual_seed``.
"""

from __future__ import annotations

from typing import Sequence, Union

import numpy as np

from ._C import Tensor, from_numpy

_GENERATOR = np.random.default_rng(0)

Shape = Union[int, Sequence[int]]


def manual_seed(seed: int) -> int:
    """Seed the CORTEX generator and return the seed."""
    global _GENERATOR
    _GENERATOR = np.random.default_rng(int(seed))
    return int(seed)


def generator() -> np.random.Generator:
    return _GENERATOR


def _shape_tuple(shape: Shape) -> tuple[int, ...]:
    if isinstance(shape, int):
        return (shape,)
    return tuple(int(d) for d in shape)


def randn(shape: Shape, dtype: str = "float32", requires_grad: bool = False) -> Tensor:
    """Standard normal samples."""
    data = _GENERATOR.standard_normal(_shape_tuple(shape))
    data = data.astype(np.float64 if dtype == "float64" else np.float32)
    return from_numpy(data, requires_grad)


def uniform(shape: Shape, low: float = 0.0, high: float = 1.0, requires_grad: bool = False) -> Tensor:
    data = _GENERATOR.uniform(low, high, _shape_tuple(shape))
    return from_numpy(data.astype(np.float32), requires_grad)


def rand(shape: Shape, requires_grad: bool = False) -> Tensor:
    return uniform(shape, 0.0, 1.0, requires_grad)


def randint(low: int, high: int, shape: Shape) -> np.ndarray:
    return _GENERATOR.integers(low, high, _shape_tuple(shape))
