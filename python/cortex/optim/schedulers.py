"""Learning-rate schedules.

A schedule is a callable that returns a learning rate for a step index and has
no hidden state beyond the values passed to it, so it can be serialised by
number and resumed exactly.

    sched = CosineAnnealingLR(optimizer, total_steps=1000, eta_min=1e-5)
    for step in range(1000):
        ... training ...
        sched.step()
"""

from __future__ import annotations

import math

from .optimizers import Optimizer


class LRScheduler:
    """Base class: keeps the base rates and applies the schedule to the optimiser."""

    def __init__(self, optimizer: Optimizer, last_step: int = 0) -> None:
        self.optimizer = optimizer
        self.base_lrs = [optimizer.lr for _ in optimizer.params]
        self.last_step = int(last_step)
        self.apply(self.last_step)

    def lr_at(self, step: int) -> float:  # pragma: no cover - overridden
        raise NotImplementedError

    def apply(self, step: int) -> float:
        lr = self.lr_at(step)
        self.optimizer.lr = lr
        return lr

    def step(self) -> float:
        self.last_step += 1
        return self.apply(self.last_step)

    def state_dict(self) -> dict:
        return {"last_step": self.last_step}

    def load_state_dict(self, state: dict) -> None:
        self.last_step = int(state.get("last_step", 0))
        self.apply(self.last_step)


class ConstantLR(LRScheduler):
    def lr_at(self, step: int) -> float:
        return self.base_lrs[0]


class StepLR(LRScheduler):
    """Multiply the rate by ``gamma`` every ``step_size`` steps."""

    def __init__(self, optimizer: Optimizer, step_size: int, gamma: float = 0.1, last_step: int = 0) -> None:
        if step_size <= 0:
            raise ValueError("step_size must be positive")
        self.step_size = int(step_size)
        self.gamma = float(gamma)
        super().__init__(optimizer, last_step)

    def lr_at(self, step: int) -> float:
        return self.base_lrs[0] * (self.gamma ** (step // self.step_size))


class ExponentialLR(LRScheduler):
    def __init__(self, optimizer: Optimizer, gamma: float = 0.99, last_step: int = 0) -> None:
        self.gamma = float(gamma)
        super().__init__(optimizer, last_step)

    def lr_at(self, step: int) -> float:
        return self.base_lrs[0] * (self.gamma ** step)


class CosineAnnealingLR(LRScheduler):
    """Cosine decay from the base rate to ``eta_min`` over ``total_steps``."""

    def __init__(
        self,
        optimizer: Optimizer,
        total_steps: int,
        eta_min: float = 0.0,
        last_step: int = 0,
    ) -> None:
        if total_steps <= 0:
            raise ValueError("total_steps must be positive")
        self.total_steps = int(total_steps)
        self.eta_min = float(eta_min)
        super().__init__(optimizer, last_step)

    def lr_at(self, step: int) -> float:
        clamped = min(max(step, 0), self.total_steps)
        ratio = 0.5 * (1.0 + math.cos(math.pi * clamped / self.total_steps))
        return self.eta_min + (self.base_lrs[0] - self.eta_min) * ratio


class WarmupCosineLR(LRScheduler):
    """Linear warm-up for ``warmup_steps``, then cosine decay to ``eta_min``."""

    def __init__(
        self,
        optimizer: Optimizer,
        warmup_steps: int,
        total_steps: int,
        eta_min: float = 0.0,
        last_step: int = 0,
    ) -> None:
        if total_steps <= warmup_steps or warmup_steps < 1:
            raise ValueError("total_steps must exceed warmup_steps (>= 1)")
        self.warmup_steps = int(warmup_steps)
        self.total_steps = int(total_steps)
        self.eta_min = float(eta_min)
        super().__init__(optimizer, last_step)

    def lr_at(self, step: int) -> float:
        base = self.base_lrs[0]
        if step < self.warmup_steps:
            return base * max(step, 1) / self.warmup_steps
        clamped = min(step, self.total_steps)
        span = self.total_steps - self.warmup_steps
        ratio = 0.5 * (1.0 + math.cos(math.pi * (clamped - self.warmup_steps) / span))
        return self.eta_min + (base - self.eta_min) * ratio
