# Limitations

This file lists what CORTEX does not do. Anything listed here is absent from the code,
not hidden behind a placeholder.

## Performance

- **No BLAS.** Matrix multiplication is a portable triple loop with row-level
  multithreading. It reaches about 97 GFLOP/s at 512×512 versus roughly 281 GFLOP/s for
  NumPy's OpenBLAS build on the same machine.
- **No SIMD intrinsics.** The compiler auto-vectorises `-O3 -march=native` builds, but
  there are no hand-written AVX kernels.
- **Element-wise kernels are single-threaded.** Parallelising them measured slower, as
  documented in [benchmarks.md](benchmarks.md).
- **No GPU support.** There is no CUDA, Metal or ROCm backend, and no plan to add one in
  the near term.

## Numerics

- Only `float32` and `float64` are supported. No `float16`, `bfloat16`, quantisation or
  mixed precision.
- Gradients are always dense; there is no sparse or masked gradient representation.
- No numerically stable `logsumexp` primitive beyond the fused cross-entropy path.
- Reduction order is fixed, so results are deterministic for a given thread count but
  can differ slightly between thread counts.

## Autograd

- The graph is freed with the step; there is no checkpointing or graph retention.
- Higher-order gradients (gradients of gradients) are not implemented.
- In-place operations on tensors that are part of a live graph are not tracked. The
  optimiser updates parameters only after `backward()`, which is safe, but user code
  must not mutate tensors mid-graph.
- No hooks, no custom `Function` subclassing from Python.

## Neural network layer

- No pooling layers, batch normalisation, grouped or dilated convolution, or padding
  modes other than zeros.
- Attention uses one native batched matmul per projection; there is no fused attention
  kernel, flash-attention style blocking, or KV cache.
- Dropout uses the framework generator; there is no per-device RNG.
- No weight tying, no mixed-precision master weights.

## Training utilities

- No gradient accumulation or early stopping.
- Checkpoints store weights, optimiser moments and schedule position and resume exactly
  (`utils/checkpoint.py`), but the data-loader position is not stored, so a resumed run
  reshuffles from the saved seed.
- No distributed or multi-process training.

## Studio

- One backend process; runs execute in threads and share the GIL, so two concurrent
  runs slow each other down.
- Experiment history is JSON on disk; there is no database.
- Model import inspects a `.cortex` file and reports its tensors; it does not rebuild a
  model object from arbitrary files.
- No authentication: Studio is a local development tool and binds to `127.0.0.1`.

## Platform

- Developed and tested on Windows 11 with MinGW-w64; CI also builds and tests on Ubuntu.
  macOS is expected to work through the same CMake project but is not exercised in CI.
- Python 3.9–3.12 are targeted; builds are validated on 3.12.

## Scope

CORTEX is an educational and research-scale framework. It is not intended for training
production models, serving inference at scale, or as a drop-in replacement for PyTorch.
