# Changelog

All notable changes are recorded here. The format follows Keep a Changelog and the
project uses semantic versioning.

## [0.2.0] — 2026-12-10

Second pass: independent audit, correctness fixes, measured optimisation and training
utilities. Numbers below were measured on the development machine.

### Fixed

- **Attention produced no gradient.** `MultiheadAttention` computed its products with a
  Python loop that wrote into a fresh buffer through `copy_`; the query tensor received
  no gradient at all (`q.grad is None`). Replaced with a native batched matmul that has a
  real backward rule. Transformer training now updates every parameter.
- **`cortex.randn` ignored its dtype argument.** It returned float64 tensors even with the
  default `"float32"`, which made models mixed-dtype and raised at the first matmul.
- **Optimiser steps built a graph.** Adam/AdamW/SGD arithmetic ran with autograd enabled,
  allocating nodes and temporaries every step. All updates now run inside `no_grad()`.
- **Studio reported zero parameters** until a run finished, because the snapshot was only
  refreshed on terminal status. It now refreshes on every status change.
- **Studio screenshot script clicked the wrong tab** after tab labels gained indices.
- **MSVC build**: the extension now lands in the importable directory for multi-config
  generators, and native tests no longer use C99 compound literals.

### Added

- Native `batched_matmul` for rank ≥ 3 (no batch broadcasting) with backward support.
  Attention forward is 4× faster (24.0 ms → 5.9 ms at B8 H8 T64 D64) and correct.
- `cortex.no_grad()` / `cortex.enable_grad()` context managers.
- `optim.clip_grad_norm_`, `optim.clip_grad_value_`, `optim.grad_norm`.
- `optim.schedulers`: constant, step, exponential, cosine annealing, warm-up cosine.
  Schedules are pure functions of the step index and serialise to one integer.
- `utils.checkpoint`: save and resume weights, optimiser moments, schedule position and
  step; verified to continue training bit-identically with a fresh model and optimiser.
- `utils.analysis`: per-parameter statistics, gradient norms, parameter groups and a
  text summary table.
- `scripts/audit_numerics.py`: 31 independent checks against NumPy references and central
  finite differences (broadcasting, matmul, attention, convolution, losses, Adam,
  XOR convergence, determinism, memory growth).
- `scripts/bench_attention.py`: reproducible attention benchmark that keeps the old
  loop-based implementation as a baseline.
- Studio: keyboard shortcuts (1–6, R, S, ?, Esc), ARIA tab semantics, dismissible error
  toast, keyboard help dialog, horizontally scrollable graph canvas.
- Issue templates, pull-request template, `docs/ENGINEERING_GUIDE.md`.
- 17 new Python tests (70 total).

### Changed

- ReLU has a typed fast path: 4.02 ms → 0.98 ms for 1M float32 elements.
- Matmul 512×512 re-measured at 2.08 ms (129 GFLOP/s) versus 2.78 ms before.
- Training throughput for the 784-256-10 MLP: 68.3 → 74.6 steps/s.
- `functional.scaled_dot_product_attention` takes an additive mask, matching
  `nn.causal_mask`, and uses the batched kernel for rank ≥ 3.
- `cortex.tensor.batch_matmul` calls the native kernel instead of a Python loop.

## [0.1.0] — 2026-12-10

First working release.

### Core

- N-dimensional tensor with shared storage, arbitrary strides and element offsets.
- Zero-copy transpose, slice, squeeze, unsqueeze and contiguous reshape.
- Broadcasting with stride-zero planning and gradient reduction to input shapes.
- Matrix multiplication, element-wise arithmetic, reductions, softmax, log-softmax,
  layer normalisation, cross-entropy, embedding, index select and 2-D convolution.
- Reference-counted, 64-byte aligned storage with live and peak byte accounting.
- Row-parallel kernels on `std::thread`; runtime thread-count control.

### Autograd

- Dynamic graph with iterative topological traversal.
- Reverse-mode gradients for every differentiable operation, including views.
- Gradient accumulation, `zero_grad`, `detach`, and a global autograd switch.
- View backward that scatters gradients through storage offsets.
- Weak references in nodes that reuse their forward output, removing a per-step leak.

### Python API

- `cortex.nn`: Linear, Conv2d, Embedding, LayerNorm, Dropout, activations, Flatten,
  Sequential, MultiheadAttention, TransformerBlock, PositionalEncoding, losses.
- `cortex.optim`: SGD, momentum, Adam, AdamW.
- `cortex.utils`: MNIST and text loading, batching, metrics, gradient checking, and
  `.cortex` model persistence with a SHA-256 payload check.
- Deterministic RNG for weights, dropout and shuffling.

### Studio

- FastAPI backend with threaded runs, SSE streaming and real process telemetry.
- React/TypeScript/D3 interface: loss and accuracy plots, gradient magnitude, autograd
  graph captured from the engine, tensor inspector with histograms, activation maps,
  live benchmarks and experiment history.

### Tooling and documentation

- CTest suite (28 tests) and pytest suite (53 tests).
- Reproducible benchmark script with measured results against NumPy.
- Six demonstration models: XOR, linear regression, MNIST MLP, MNIST CNN, character
  transformer, plus gradient checking utilities.
- GitHub Actions workflow for Linux, Windows and the frontend build.
- Architecture, API, benchmark, li
- Architecture, API, benchmark, limitation and roadmap documents.
