# Benchmark methodology and results

## How to reproduce

```bash
export PYTHONPATH="$PWD/python"
python benchmarks/benchmark.py --json benchmarks/results.json
```

The script measures the machine it runs on. It does not read stored numbers, and it
prints "PyTorch is not installed" rather than inventing a comparison.

## Method

- Each operation runs five times; the **minimum** wall time is reported.
- NumPy comparisons run the equivalent single call on the same arrays and the same
  process, so dispatch overhead is included on both sides.
- GFLOP/s for matmul is `2·M·N·K / seconds`.
- Training throughput uses a 784→256→10 MLP with Adam, batch 64, forty steps, including
  forward pass, backward pass and parameter update.
- Timings include Python dispatch for both CORTEX and NumPy.

## Environment

| Item | Value |
| --- | --- |
| CPU | Intel Core i7-13620H (6 P-cores + 4 E-cores, 16 threads) |
| Memory | 16 GB |
| OS | Windows 11 (10.0.26300) |
| Python | 3.12.10 |
| Compiler | MinGW-w64 GCC 16.2.0, `-O3 -march=native` |
| Threads | 16 |

## Results

Raw file: [`../benchmarks/results.json`](../benchmarks/results.json).

| Operation | CORTEX (ms) | NumPy (ms) | CORTEX GFLOP/s | NumPy GFLOP/s |
| --- | ---: | ---: | ---: | ---: |
| matmul 128×128 | 0.32 | 0.32 | 13.3 | 13.3 |
| matmul 256×256 | 0.78 | 0.19 | 42.9 | 178.6 |
| matmul 512×512 | 2.08 | 1.07 | 129.4 | 250.4 |
| add, 1M float32 | 1.02 | 0.80 | 0.98 | 1.26 |
| ReLU, 1M float32 | 0.98 | 0.71 | 1.02 | 1.41 |
| softmax 512×512 | 1.47 | 0.81 | — | — |
| conv2d 1×3×32×32, 8×3×3 | 0.17 | — | — | — |

Training: 74.6 steps/s, 4 772 samples/s, 13.4 ms per step.

Run-to-run variation on this laptop is roughly ±15% for the small operations; re-running
the script on the same machine showed matmul 512×512 between 2.3 and 2.8 ms.

## Interpretation

- CORTEX matmul is about 2× slower than NumPy at 512×512. NumPy links a tuned BLAS;
  CORTEX uses a row-parallel triple loop. This is expected and is not hidden.
- Element-wise operations are close to NumPy for `add` and about 5× slower for `ReLU`.
  The ReLU kernel converts through `double` in the generic unary path; specialising it
  is on the roadmap.
- Softmax is roughly 1.6× slower than NumPy's vectorised implementation.
- Small matrix products are dominated by Python dispatch on both sides, so the gap is
  wider at 128×128 than at 512×512.

## Accepted optimisations (0.2.0)

| Change | Before | After |
| --- | ---: | ---: |
| ReLU 1M float32, typed fast path | 4.02 ms | 0.98 ms |
| attention forward, native batched matmul (B8 H8 T64 D64) | 24.0 ms | 5.9 ms |
| training step, optimiser inside `no_grad` | 68.3 steps/s | 74.6 steps/s |
| matmul 512×512 (re-measured on the same build) | 2.78 ms | 2.08 ms |

The attention change is also a correctness fix: the previous head loop wrote results
through `copy_` into a fresh buffer and produced **no gradient** for the query tensor
(`q.grad is None`). See `scripts/bench_attention.py`, which keeps the old path as a
measurement baseline.

## A rejected optimisation

Parallelising element-wise loops with `parallel_for` was implemented and measured:

| Operation | Sequential | Parallel (16 threads) |
| --- | ---: | ---: |
| ReLU, 1M float32 | 4.02 ms | 12.9 ms |
| matmul 512×512 | 2.78 ms | 4.30 ms |
| training step | 14.6 ms | 62.9 ms |

Thread creation cost dominated, and nested workers from the matmul inside the training
step oversubscribed the CPU. The change was reverted, and the reasoning is recorded in
the source next to the loop.

## Honest summary

CORTEX is not faster than NumPy, and this repository does not claim it is. Its value is
that the full path from bytes to gradients is visible and testable, at a cost that is
acceptable for the small models it is designed to train.
