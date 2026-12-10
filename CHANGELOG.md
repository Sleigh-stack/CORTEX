# Changelog

All notable changes are recorded here. The format follows Keep a Changelog and the
project uses semantic versioning.

## [0.1.0] — 2026-12-10

First working release. Everything below was implemented and tested in this repository.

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
- Architecture, API, benchmark, limitation and roadmap documents.
