<p align="center">
  <img src="assets/banner.svg" alt="CORTEX — intelligence, engineered from the ground up" width="100%">
</p>

<p align="center">
  <code>C++20 engine</code> · <code>Python API</code> · <code>Apache-2.0</code> · <code>CPU only</code> · <code>v0.2.0</code>
</p>

**CORTEX is a machine learning framework written from first principles.** The tensor
engine, the reverse-mode automatic differentiation, the convolution, the attention
block and the training loop are implemented in this repository. Nothing sits on top
of PyTorch, TensorFlow or JAX.

It exists to show what a framework actually does: how a shape becomes a stride, how a
stride becomes a buffer, how a backward rule turns one gradient into many, and what
those numbers look like while a model is training.

<p align="center">
  <img src="assets/screenshots/studio-training-live.png" alt="CORTEX Studio showing a live training run" width="100%">
</p>

---

## Contents

- [What is inside](#what-is-inside)
- [Quick start](#quick-start)
- [A first model](#a-first-model)
- [Architecture](#architecture)
- [CORTEX Studio](#cortex-studio)
- [Benchmarks](#benchmarks)
- [Testing](#testing)
- [Examples](#examples)
- [Project status](#project-status)
- [Limitations](#limitations)
- [Documentation](#documentation)
- [Licence](#licence)

## What is inside

| Layer | What is implemented | Evidence |
| --- | --- | --- |
| **Tensor** | N-dimensional tensors, shape and stride arithmetic, zero-copy views (transpose, slice, reshape, squeeze), broadcasting, dtype conversion | `core/src/tensor.cpp`, `tests/cpp/test_tensor.cpp` |
| **Kernels** | Element-wise arithmetic, matrix multiplication, reductions, softmax, log-softmax, layer normalisation, cross-entropy, embeddings, index select, 2-D convolution | `core/src/ops.cpp`, `core/src/conv.cpp` |
| **Autograd** | Dynamic graph construction, topological traversal, reverse-mode backpropagation, gradient accumulation, detach, no-grad mode, view-aware scattering | `core/src/tensor.cpp`, `core/src/ops.cpp` |
| **Neural API** | Linear, Conv2d, Embedding, LayerNorm, Dropout, activations, Sequential, MSE, cross-entropy, multi-head attention, transformer block, positional encoding | `python/cortex/nn/` |
| **Optimisers** | SGD, momentum, Adam, AdamW, gradient clipping, step / exponential / cosine / warm-up-cosine schedules, all written against the public tensor operations | `python/cortex/optim/` |
| **Memory** | 64-byte aligned allocation, reference-counted storage, live and peak byte accounting, leak regression test | `core/src/memory.cpp` |
| **Training utilities** | `no_grad` / `enable_grad`, checkpoint save and resume (weights, optimiser moments, schedule position, step), parameter statistics and summaries | `python/cortex/context.py`, `utils/checkpoint.py`, `utils/analysis.py` |
| **Studio** | FastAPI backend with real training threads and SSE, React/TypeScript/D3 interface for loss, graphs, tensors, activations and benchmarks | `studio/` |

Every number in the interface comes from a computation that happened, not from a mock.
Gradients are checked against central finite differences on `float64` tensors.

## Quick start

Requirements: a C++20 compiler, CMake ≥ 3.20, Python ≥ 3.9 and Node ≥ 18 (Studio only).
On Windows the toolchain used for development was MinGW-w64 GCC 16.2 with Ninja; MSVC
works through the same CMake project.

### Windows

```bat
git clone https://github.com/Sleigh-stack/CORTEX.git
cd CORTEX

python -m venv .venv
.venv\Scripts\python -m pip install -U pip
.venv\Scripts\python -m pip install pybind11 cmake ninja numpy pytest
.venv\Scripts\python -m pip install -r studio\backend\requirements.txt

.venv\Scripts\cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -Dpybind11_DIR="%CD%\.venv\Lib\site-packages\pybind11\share\cmake\pybind11" ^
  -DPython_EXECUTABLE="%CD%\.venv\Scripts\python.exe"
.venv\Scripts\cmake --build build

set PYTHONPATH=%CD%\python
.venv\Scripts\python examples\xor.py
```

### Linux / macOS

```bash
git clone https://github.com/Sleigh-stack/CORTEX.git
cd CORTEX
python3 -m venv .venv && . .venv/bin/activate
pip install pybind11 cmake ninja numpy pytest

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build build

export PYTHONPATH="$PWD/python"
python examples/xor.py
```

The build produces `python/cortex/_C.<platform>.pyd` (or `.so`) and the native test
binary `build/tests/cortex_tests`. No global installation is needed.

## A first model

```python
import cortex
from cortex import nn, optim

cortex.manual_seed(7)

# 4 samples, 2 classes, one hidden layer
x = cortex.from_numpy([[0, 0], [0, 1], [1, 0], [1, 1]], dtype="float32")
y = cortex.from_numpy([0, 1, 1, 0], dtype="float32")

model = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 2))
optimizer = optim.Adam(model.parameters(), lr=0.03)
loss_fn = nn.CrossEntropyLoss()

for step in range(400):
    loss = loss_fn(model(x), y)
    optimizer.zero_grad()     # drop old gradients
    loss.backward()           # reverse-mode over the recorded graph
    optimizer.step()          # in-place tensor updates
    if step % 100 == 0:
        print(step, round(loss.item(), 5))
```

Custom layers are ordinary Python classes:

```python
class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads=4)
        self.ff = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x, mask=None):
        x = x + self.attn(self.norm(x), mask)
        return x + self.ff(self.norm(x))
```

## Architecture

<p align="center">
  <img src="assets/architecture.svg" alt="CORTEX architecture" width="92%">
</p>

The Python package never touches element memory. Every operation becomes a call into
the native module, which owns the buffers and records the gradient function. A tensor
holds shared storage plus a shape, strides and an element offset, so `transpose` and
`slice` cost nothing and `contiguous()` is the only place that copies.

The backward pass is a recorded graph, not a symbolic derivative:

1. Each differentiable call attaches a `GradNode` holding its inputs and the values its
   backward rule needs.
2. `Tensor.backward()` walks the graph iteratively (no recursion on deep models), builds
   a post-order list, then visits it in reverse.
3. Each node pushes its output gradient into its inputs, where it is accumulated. Views
   scatter gradients back through the original storage offsets, which is why
   `Linear.weight` receives a correct gradient through a transposed weight matrix.

See [docs/architecture.md](docs/architecture.md) for the full description, including the
memory model and the threading strategy.

## CORTEX Studio

Studio is a local research environment: a FastAPI server that runs the training loop in
a background thread and streams each step over SSE, and a React interface that plots
what arrives.

```bash
cd studio/frontend && npm install && npm run build && cd ../..
set PYTHONPATH=%CD%\python
.venv\Scripts\python -m uvicorn studio.backend.app:app --host 127.0.0.1 --port 8000
# open http://127.0.0.1:8000
```

| Panel | What it shows |
| --- | --- |
| Training | Loss on a log scale, evaluation accuracy, gradient magnitude, throughput, progress |
| Graph | The autograd graph captured from a real forward pass, with shapes per node |
| Tensors | Every parameter and buffer: shape, mean, standard deviation, gradient norm, weight histogram, gradient histogram |
| Activations | Feature maps and histograms from a real forward pass of the selected task |
| Benchmarks | Live matmul, ReLU and softmax timings against NumPy on the same machine |
| History | Completed runs stored under `runs/studio/`, with final loss and accuracy |

<p align="center">
  <img src="assets/screenshots/studio-graph.png" alt="Autograd graph in Studio" width="49%">
  <img src="assets/screenshots/studio-tensors.png" alt="Tensor inspector in Studio" width="49%">
</p>

## Benchmarks

Measured with `python benchmarks/benchmark.py` on the development machine:
**Intel Core i7-13620H, 16 threads, Windows 11, Python 3.12, MinGW-w64 GCC 16.2 (-O3 -march=native)**.
Best of five runs. Raw output: [`benchmarks/results.json`](benchmarks/results.json).

| Operation | CORTEX | NumPy | CORTEX GFLOP/s | NumPy GFLOP/s |
| --- | ---: | ---: | ---: | ---: |
| matmul 128×128 | 0.32 ms | 0.32 ms | 13.3 | 13.3 |
| matmul 256×256 | 0.78 ms | 0.19 ms | 42.9 | 178.6 |
| matmul 512×512 | 2.08 ms | 1.07 ms | 129.4 | 250.4 |
| add, 1M float32 | 1.02 ms | 0.80 ms | 0.98 | 1.26 |
| ReLU, 1M float32 | 0.98 ms | 0.71 ms | 1.02 | 1.41 |
| softmax 512×512 | 1.47 ms | 0.81 ms | — | — |
| conv2d 1×3×32×32, 8 filters 3×3 | 0.17 ms | — | — | — |

Training throughput, 784→256→10 MLP, batch 64, Adam:

| Measurement | Result |
| --- | ---: |
| Steps per second | 74.6 |
| Samples per second | 4 772 |
| Milliseconds per step | 13.4 |

**CORTEX is slower than NumPy, and that is reported as measured.** NumPy calls OpenBLAS
with hand-tuned blocked kernels; the CORTEX matmul is a straightforward triple loop with
row-level multithreading and no external BLAS. Element-wise operations after the 0.2.0
ReLU fast path are within 1.4× of NumPy. The point of this project is a framework
whose entire path — allocation, layout, gradient, update — is readable and inspectable,
not to win a BLAS comparison. PyTorch was not installed in the environment where these
numbers were taken, so no PyTorch figure is claimed.

## Testing

```bash
export PYTHONPATH="$PWD/python"
python -m pytest tests -q          # 70 Python tests
cd build && ctest                  # 28 native tests (GoogleTest)
cd studio/frontend && npm test     # frontend unit tests
```

The suites cover:

- tensor shapes, strides, broadcasting and view semantics;
- numerical gradient checks for every differentiable operation, including views,
  convolution, embedding and cross-entropy;
- layer shapes, attention causality, optimiser convergence, state-dict round trips;
- serialisation integrity (a flipped byte is rejected by the stored SHA-256);
- an end-to-end leak test that asserts tensor memory stays flat over 60 training steps;
- `scripts/audit_numerics.py`, 31 independent checks against NumPy references and finite
  differences, including batched attention, convolution gradients and optimiser updates.

## Examples

| Script | What it demonstrates | Typical result |
| --- | --- | --- |
| `examples/xor.py` | Non-linear classification, sigmoid + MSE | Loss ≈ 1e-4 in under a second |
| `examples/linear_regression.py` | SGD with momentum recovering an exact slope | Weight error < 0.01 |
| `examples/mnist_mlp.py` | 784→128→10 perceptron on an MNIST subset | ≈ 90% test accuracy in ≈ 10 s |
| `examples/mnist_cnn.py` | Two convolution stages and a dense head | ≈ 89% test accuracy in ≈ 17 s |
| `examples/transformer_lm.py` | Miniature GPT on Tiny Shakespeare | Loss falls below 2.0, then samples text |

MNIST and Tiny Shakespeare are downloaded on first use into `data/` (ignored by Git).

## Project status

Implemented and verified: tensor engine, autograd, convolution, attention, all listed
layers and losses, optimisers, serialisation, Studio, CI, benchmarks, examples.

Deliberately not implemented (documented rather than faked): GPU support, BLAS
integration, `float16`/bfloat16, grouped or dilated convolution, pooling layers, batch
normalisation, learning-rate schedules, checkpoint resume, distributed training,
mixed precision. See [docs/limitations.md](docs/limitations.md).

## Limitations

- Matmul is a portable triple loop; it is slower than OpenBLAS at 512×512 (2.08 ms vs 1.07 ms).
- Batched matrix multiplication is a native kernel but does not broadcast batch dimensions.
- Element-wise kernels run on one thread: thread creation cost measured higher than
  the work for vector sizes up to one million elements.
- Autograd keeps the full graph of the current step only; there is no checkpointing.
- Studio runs one training thread per run; several runs can exist, but memory grows
  with each.
- The transformer is small by design; this is not a path to training production LLMs.

## Documentation

- [Engineering guide](docs/ENGINEERING_GUIDE.md) — teaches the framework from first principles
- [Architecture](docs/architecture.md) — tensor layout, graph engine, kernels, memory
- [API reference](docs/api.md) — public modules and functions
- [Benchmarks](docs/benchmarks.md) — methodology and raw numbers
- [Limitations](docs/limitations.md) — what is not implemented and why
- [Roadmap](docs/roadmap.md) — next steps
- [Contributing](CONTRIBUTING.md)
- [Changelog](CHANGELOG.md)

## Licence

Apache License 2.0. See [LICENSE](LICENSE).

<p align="center"><sub>CORTEX · built to be read as much as run.</sub></p>
