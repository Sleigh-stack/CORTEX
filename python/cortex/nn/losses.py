"""Loss functions."""

from __future__ import annotations

from .. import _C as C
from .._C import Tensor


class MSELoss:
    def __init__(self, reduction: str = "mean") -> None:
        self.reduction = reduction

    def __call__(self, prediction: Tensor, target: Tensor) -> Tensor:
        diff = prediction - target
        squared = diff * diff
        if self.reduction == "mean":
            return C.mean(squared)
        if self.reduction == "sum":
            return C.sum(squared)
        return squared


class CrossEntropyLoss:
    """Softmax cross-entropy for [N, C] logits and integer targets."""

    def __init__(self) -> None:
        pass

    def __call__(self, logits: Tensor, target: Tensor) -> Tensor:
        rows, cols = logits.size(0), logits.size(1)
        if int(logits.numel) != rows * cols:
            logits = logits.reshape([-1, cols])
        if int(target.numel) != logits.size(0):
            target = target.reshape([-1])
        values = [int(v) for v in target.to_numpy().reshape(-1)]
        return C.cross_entropy(logits, values)


class BCELoss:
    """Binary cross-entropy over probabilities."""

    def __call__(self, prediction: Tensor, target: Tensor) -> Tensor:
        eps = 1e-7
        p = prediction * (1.0 - 2.0 * eps) + eps
        return -C.mean(target * C.log(p) + (1.0 - target) * C.log(1.0 - p))
