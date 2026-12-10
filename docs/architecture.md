# CORTEX architecture

This document describes what the code actually does. File names are included so the
claims can be checked against the source.

## 1. Layer map

```
Python        cortex.nn, cortex.optim, cortex.utils      python/cortex/
Bindings      pybind11 module `cortex._C`                 bindings/module.cpp
Core          tensor, autograd, ops, conv, memory         core/src/
Interface     C++ headers                                 core/include/cortex/
Tools         Studio backend (FastAPI)                    studio/backend/
              Studio frontend (React + D3)                studio/frontend/
```

The Python layer performs no element-wise arithmetic. It composes native operations; a
training step is a sequence of calls into the engine, each of which returns a new tensor
with a recorded gradient function.

## 2. Tensors: storage, shape, strides

`cortex::Tensor` (`core/include/cortex/tensor.h`) holds:

- a `std::shared_ptr<Storage>` — an aligned, reference-counted byte buffer;
- `shape`, `strides`, and an element `offset` into that storage;
- `requires_grad`, an optional gradient tensor, and an optional `GradNode`.

A tensor never owns its data directly, which produces the usual consequences:

| Operation | Cost | Mechanism |
| --- | --- | --- |
| `transpose(0, 1)` | O(1) | swap two strides, shared storage |
| `narrow(dim, start, length)` | O(1) | adjust shape and offset |
| `reshape` (contiguous input) | O(1) | new strides, same buffer |
| `contiguous()` | O(n) | gather through strides into a dense copy |
| element-wise op | O(n) | reads through broadcast strides |

Storage is allocated with 64-byte alignment (`memory.cpp`) so that AVX loads never
straddle a cache line. Every allocation is counted; `cortex.memory_stats()` returns live
bytes, peak bytes and live buffers, which Studio displays.

## 3. Broadcasting

`plan_broadcast` aligns shapes from the right and gives each operand a stride vector with
zero on broadcast axes. The binary kernel walks an odometer over the output shape,
advancing operand pointers by those strides, and takes a flat fast path when both inputs
are dense and equally shaped. Backward reduces an output gradient to an input shape by
summing along the broadcast axes (`reduce_grad_to`).

## 4. Reverse-mode autograd

Every differentiable operation returns a tensor whose `grad_fn` is a concrete `GradNode`
subclass. The node stores its inputs and whatever the backward rule needs — for example,
`MatmulBackward` keeps both operands, `LayerNormBackward` keeps the input, weight and
epsilon.

`Tensor::backward()`:

1. seeds the output gradient (ones, or a supplied tensor);
2. builds a post-order list with an explicit stack — the traversal is iterative, so
   thousand-step chains cannot overflow the C++ stack;
3. visits that list in reverse and calls `backward(gradient)` on each node;
4. each node accumulates into `input.grad`, so multiple uses of one tensor sum correctly;
5. `zero_grad()` drops accumulated gradients; `detach()` returns a tensor that shares
   storage but has no graph.

### 4.1 Views need scattering, not reshaping

A transposed view maps logical element *i* to a different storage slot than a flat copy.
`ViewBackward` therefore records the view's shape, strides and offset, plus the parent's
shape, strides and offset. In the backward pass each gradient element is placed at the
parent's dense slot corresponding to the same storage offset:

```
slot = Σ_d ((offset / parent_stride[d]) % parent_shape[d]) * dense_stride[d]
```

This single rule covers transpose, slice, squeeze, unsqueeze, reshape and `contiguous()`.
`contiguous()` and `clone()` use the identity fast path because logical order is
preserved. An earlier version simply reshaped the gradient; the numerical checks caught
it, and `tests/cpp/test_autograd.cpp` now pins the corrected behaviour.

### 4.2 No reference cycles

A gradient node lives inside its output tensor. Nodes that would otherwise keep that
output alive (unary operations and softmax, which reuse their forward result) hold a
`std::weak_ptr` instead. Without this, each training step leaked a graph chain; the
leak was found by watching `memory_stats()` across 300 steps and is now guarded by a
regression test.

## 5. Kernels

| Kernel | Strategy |
| --- | --- |
| element-wise | odometer over the output shape, dense fast path, single thread (measured faster than spawning workers at ≤1M elements) |
| matmul | row-parallel triple loop; each row is an independent dot-product accumulation |
| reductions | axis-aware outer/dim/inner loops |
| softmax / log-softmax | per-slice max subtraction, then exponentiation and normalisation |
| layer norm | per-row mean and variance, then affine transform |
| cross-entropy | fused softmax + negative log-likelihood, mean over rows |
| convolution | direct O(N·O·H·W·C·KH·KW) loops, parallel over `N × O`, with hand-written backward for input, weight and bias |
| embedding, index select | row gather with scatter-add backward |

All kernels dispatch on dtype to `float` or `double` template instantiations. Tests use
`float64` so finite differences are meaningful; models default to `float32`.

## 6. Threading

`parallel_for(total, body, min_chunk)` splits work into at most `num_threads()` chunks
and runs them on `std::thread`. It is used where the work per row is large: matmul rows,
convolution output channels and batch items. `cortex.set_num_threads()` changes the
limit at runtime.

An experiment with parallel element-wise loops is recorded in
`docs/benchmarks.md`: it made ReLU 3× slower and training 4× slower, because thread
start-up dominated. The change was reverted; the comment in `ops.cpp` says why.

## 7. Serialisation

`cortex.utils.save` writes a `.cortex` file:

```
magic "CORTEXST" | u32 header length | JSON header | raw float32 payload
```

The header lists every tensor (name, shape, dtype, offset, byte count), optional
metadata, and a SHA-256 of the payload. Loading verifies the hash and rejects corrupted
files. `state_dict()` includes parameters and buffers (for example positional encodings),
so a reloaded model reproduces its outputs exactly.

## 8. Studio

The backend (`studio/backend`) starts one thread per run. Each iteration performs a real
optimiser step, reads real process telemetry, and publishes a JSON event to subscribed
SSE channels. The frontend (`studio/frontend`) keeps a bounded history (600 points),
plots it with D3, and requests tensor tables, activation maps and the autograd graph on
demand.

The graph shown in the Graph panel is produced by `cortex._C.autograd_graph`, which walks
the same `GradNode` objects the engine used, so the picture is the computation, not a
diagram of the intended architecture.
