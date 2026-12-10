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
| matmul 128×128 | 0.28 | 0.06 | 14.8 | 76.4 |
| matmul 256×256 | 0.91 | 0.24 | 36.7 | 142.8 |
| matmul 512×512 | 2.78 | 0.96 | 96.7 | 281.2 |
| add, 1M float32 | 1.09 | 0.83 | 0.91 | 1.21 |
| ReLU, 1M float32 | 4.02 | 0.70 | 0.25 | 1.43 |
| softmax 512×512 | 1.58 | 0.96 | — | — |
| conv2d 1×3×32×32, 8×3×3 | 0.20 | — | — | — |

Training: 68.3 steps/s, 4 373 samples/s, 14.6 ms per step.

Run-to-run variation on this laptop is roughly ±15% for the small operations; re-running
the script on the same machine showed matmul 512×512 between 2.3 and 2.8 ms.

## Interpretation

- CORTEX matmul is 2–3× slower than NumPy at 512×512. NumPy links a tuned BLAS;
  CORTEX uses a row-parallel triple loop. This is expected and is not hidden.
- Element-wise operations are close to NumPy for `add` and about 5× slower for `ReLU`.
  The ReLU kernel converts through `double` in the generic unary path; specialising it
  is on the roadmap.
- Softmax is roughly 1.6× slower than NumPy's vectorised implementation.
- Small matrix products are dominated by Python dispatch on both sides, so the gap is
  wider at 128×128 than at 512×512.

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
