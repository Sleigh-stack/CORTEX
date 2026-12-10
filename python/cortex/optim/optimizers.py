"""Gradient descent variants implemented with native tensor updates."""

from __future__ import annotations

from typing import Iterable, List

from .. import _C as C
from .._C import Tensor
from ..context import no_grad


class Optimizer:
    def __init__(self, params: Iterable[Tensor], lr: float) -> None:
        self.params: List[Tensor] = list(params)
        if not self.params:
            raise ValueError("optimizer needs at least one parameter")
        for p in self.params:
            if not p.requires_grad:
                raise ValueError("optimizer received a tensor that does not require gradients")
        self.lr = float(lr)
        self.steps = 0

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()

    def step(self) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    def _increment(self) -> None:
        self.steps += 1


class SGD(Optimizer):
    """Plain stochastic gradient descent, with optional momentum."""

    def __init__(self, params, lr: float = 0.01, momentum: float = 0.0) -> None:
        super().__init__(params, lr)
        self.momentum = float(momentum)
        self.buffers = [C.zeros(list(p.shape), p.dtype) for p in self.params] if momentum else []

    def step(self) -> None:
        with no_grad():
            for i, p in enumerate(self.params):
                g = p.grad
                if g is None:
                    continue
                if self.momentum:
                    buf = self.buffers[i]
                    buf.mul_(self.momentum)
                    buf.add_(g, 1.0)
                    p.add_(buf, -self.lr)
                else:
                    p.add_(g, -self.lr)
        self._increment()


class Adam(Optimizer):
    def __init__(self, params, lr: float = 1e-3, betas=(0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.0) -> None:
        super().__init__(params, lr)
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.m = [C.zeros(list(p.shape), p.dtype) for p in self.params]
        self.v = [C.zeros(list(p.shape), p.dtype) for p in self.params]

    def step(self) -> None:
        self._increment()
        bias1 = 1.0 - self.beta1 ** self.steps
        bias2 = 1.0 - self.beta2 ** self.steps
        with no_grad():
            for i, p in enumerate(self.params):
                g = p.grad
                if g is None:
                    continue
                if self.weight_decay and not isinstance(self, AdamW):
                    g = g + p * self.weight_decay
                m = self.m[i]
                v = self.v[i]
                m.copy_((m * self.beta1) + (g * (1.0 - self.beta1)))
                v.copy_((v * self.beta2) + ((g * g) * (1.0 - self.beta2)))
                m_hat = m * (1.0 / bias1)
                v_hat = v * (1.0 / bias2)
                update = m_hat * (1.0 / (C.sqrt(v_hat) + self.eps))
                p.add_(update, -self.lr)


class AdamW(Adam):
    """Adam with decoupled weight decay."""

    def step(self) -> None:
        self._increment()
        bias1 = 1.0 - self.beta1 ** self.steps
        bias2 = 1.0 - self.beta2 ** self.steps
        with no_grad():
            for i, p in enumerate(self.params):
                g = p.grad
                if g is None:
                    continue
                m = self.m[i]
                v = self.v[i]
                m.copy_((m * self.beta1) + (g * (1.0 - self.beta1)))
                v.copy_((v * self.beta2) + ((g * g) * (1.0 - self.beta2)))
                m_hat = m * (1.0 / bias1)
                v_hat = v * (1.0 / bias2)
                update = m_hat * (1.0 / (C.sqrt(v_hat) + self.eps))
                if self.weight_decay:
                    p.add_(p, -self.lr * self.weight_decay)
                p.add_(update, -self.lr)
