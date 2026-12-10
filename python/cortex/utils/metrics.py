"""Small metrics used by the examples, tests and Studio."""

from __future__ import annotations

import numpy as np

from .._C import Tensor


def accuracy(logits: Tensor, targets: Tensor | np.ndarray) -> float:
    """Fraction of rows whose highest logit matches the target label."""
    predictions = np.argmax(logits.to_numpy().reshape(-1, logits.size(-1)), axis=1)
    labels = np.asarray(targets.to_numpy() if isinstance(targets, Tensor) else targets).reshape(-1)
    if predictions.size == 0:
        return 0.0
    return float((predictions == labels).mean())


def confidence(logits: Tensor) -> np.ndarray:
    """Softmax confidence per row, computed from the tensor values."""
    values = logits.to_numpy().reshape(-1, logits.size(-1)).astype(np.float64)
    shifted = values - values.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=1, keepdims=True)
    return probs


def confusion_matrix(logits: Tensor, targets: Tensor | np.ndarray, classes: int) -> np.ndarray:
    predictions = np.argmax(logits.to_numpy().reshape(-1, logits.size(-1)), axis=1)
    labels = np.asarray(targets.to_numpy() if isinstance(targets, Tensor) else targets).reshape(-1)
    matrix = np.zeros((classes, classes), dtype=np.int64)
    for truth, predicted in zip(labels, predictions):
        matrix[int(truth), int(predicted)] += 1
    return matrix
