"""Forward+backward timing for multi-head attention.

The "legacy" path reproduces the pre-0.2.0 implementation: a Python loop over
batch*heads that calls the 2-D matmul kernel once per head and writes each piece
into a preallocated output with copy_. It is kept here only as a measurement
baseline; the engine itself no longer uses it.

    PYTHONPATH=python python scripts/bench_attention.py
"""

from __future__ import annotations

import statistics
import time

import numpy as np

import cortex
from cortex import _C as C
from cortex._C import from_numpy

B, H, T, D = 8, 8, 64, 64
STEPS = 12


def legacy_batched_matmul(a, b):
    batch, heads = a.size(0), a.size(1)
    rows, inner = a.size(2), a.size(3)
    cols = b.size(3)
    a2 = a.reshape([batch * heads, rows, inner])
    b2 = b.reshape([batch * heads, inner, cols])
    out = C.zeros([batch * heads, rows, cols], a.dtype)
    for i in range(batch * heads):
        piece = C.matmul(a2.narrow(0, i, 1).reshape([rows, inner]),
                         b2.narrow(0, i, 1).reshape([inner, cols]))
        out.narrow(0, i, 1).reshape([rows, cols]).copy_(piece)
    return out.reshape([batch, heads, rows, cols])


def attention(mm, q, k, v):
    scores = mm(q, k.transpose(2, 3)) * (1.0 / np.sqrt(D))
    weights = C.softmax(scores, -1)
    return mm(weights, v)


def run(mm, grad: bool) -> float:
    rng = np.random.default_rng(0)
    q = from_numpy(rng.standard_normal((B, H, T, D)).astype(np.float32), grad)
    k = from_numpy(rng.standard_normal((B, H, T, D)).astype(np.float32), grad)
    v = from_numpy(rng.standard_normal((B, H, T, D)).astype(np.float32), grad)
    # Warm-up keeps allocator and thread-pool effects out of the measurement.
    for _ in range(2):
        out = attention(mm, q, k, v)
        if grad:
            C.sum(out * out).backward()
            q.zero_grad(), k.zero_grad(), v.zero_grad()
    samples = []
    for _ in range(STEPS):
        start = time.perf_counter()
        out = attention(mm, q, k, v)
        if grad:
            C.sum(out * out).backward()
            q.zero_grad(), k.zero_grad(), v.zero_grad()
        samples.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(samples)


def main() -> None:
    print(f"attention {B}x{H}x{T}x{D} (B, heads, tokens, head_dim), median of {STEPS}")
    for label, mm in (("python head loop", legacy_batched_matmul), ("native batched", C.batched_matmul)):
        fwd = run(mm, grad=False)
        fwd_bwd = run(mm, grad=True)
        print(f"  {label:<18} forward {fwd:7.2f} ms   forward+backward {fwd_bwd:7.2f} ms")


if __name__ == "__main__":
    main()
