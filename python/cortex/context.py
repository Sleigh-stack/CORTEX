"""Context managers for autograd control."""

from __future__ import annotations

from contextlib import contextmanager

from . import _C as C


def is_autograd_enabled() -> bool:
    return bool(C.autograd_enabled())


@contextmanager
def no_grad():
    """Run a block without building a graph.

    Used for evaluation, optimiser updates and metrics. The previous setting is
    restored on exit, including when the block raises.
    """
    previous = C.autograd_enabled()
    C.set_autograd_enabled(False)
    try:
        yield
    finally:
        C.set_autograd_enabled(previous)


@contextmanager
def enable_grad():
    """Force graph construction inside a ``no_grad`` block."""
    previous = C.autograd_enabled()
    C.set_autograd_enabled(True)
    try:
        yield
    finally:
        C.set_autograd_enabled(previous)
