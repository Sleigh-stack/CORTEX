# The CORTEX engineering guide

This document teaches the framework: the ideas, the code that implements them,
and the questions a reviewer should be able to answer afterwards. It assumes you
can read C++ and Python but assumes no prior knowledge of tensor libraries.

Read it in order. Each section names the file to open next to it.

---

## Part 1 — What a tensor actually is

A tensor is a block of memory plus a rule for turning an index into an address.
Nothing more. CORTEX stores:

```
storage  ──► [ f0 f1 f2 f3 f4 f5 f6 f7 ]   one flat allocation
shape    = [2, 4]
strides  = [4, 1]
offset   = 0
```

`strides` are measured in elements, not bytes. The address of element `(i, j)` is
`offset + i*4 + j*1`.

With that rule, most "operations" become arithmetic on metadata:

| Operation | New shape | New strides | Cost |
| --- | --- | --- | --- |
| `transpose(0, 1)` | `[4, 2]` | `[1, 4]` | O(1) |
| `narrow(1, 1, 2)` | `[2, 2]` | `[4, 1]`, offset 1 | O(1) |
| `reshape([8])` on contiguous data | `[8]` | `[1]` | O(1) |
| `contiguous()` | same | dense | O(n) copy |

`core/src/tensor.cpp` implements this. `Tensor::is_contiguous()` checks the
row-major invariant `strides[i] == shape[i+1] * strides[i+1]`.

**Why this matters.** Training a transformer with five projection layers would
copy the same activations a dozen times if views did not exist. Views also explain
a whole class of bugs: a view and its parent share memory, so a gradient that
arrives in view order must be scattered back into parent order.

Questions you should be able to answer:

1. Why is `a.transpose(0,1).contiguous()` O(n) but `a.transpose(0,1)` free?
2. What are the strides of a `[3, 1, 5]` tensor whose last axis has stride 2?
3. Why can a tensor with `numel() == 0` still be contiguous?

---

## Part 2 — Broadcasting

Adding `[4, 5]` and `[5]` requires the second operand to pretend it has shape
`[1, 5]`, and then to reuse the same five values on every row. CORTEX implements
this with **stride zero**: a dimension of size 1 that is repeated gets stride 0,
so advancing along it does not move the pointer.

```
a: shape [4,5]  strides [5,1]  offset 0
b: shape [4,5]  strides [0,1]  offset 0   ← the [5] vector, seen as [4,5]
```

`plan_broadcast` in `core/src/engine.cpp` aligns shapes from the right, validates
compatibility, and produces those stride vectors. The binary kernel walks an
odometer over the output shape and adds the operand strides.

Backward is the mirror image: a gradient of shape `[4, 5]` must be summed along
axis 0 before it can be accumulated into a `[5]` leaf. `reduce_grad_to` does this
with `sum_dim` until the shapes match.

Watch out for: reading an operand out of bounds when a shape is smaller than the
output. The plan guarantees stride 0 on those axes, so the pointer stays put, but
only if the strides are computed, never guessed.

---

## Part 3 — Reverse-mode automatic differentiation

Forward code builds a graph as a side effect:

```python
loss = criterion(model(x), y)   # every call records a node
loss.backward()                  # one reverse sweep
```

Each `GradNode` stores its inputs and the values its backward rule needs.
`MatmulBackward` keeps both operands; `LayerNormBackward` keeps the input, the
scale and epsilon; `SoftmaxBackward` keeps the softmax output.

`Tensor::backward()` (`core/src/tensor.cpp`):

1. seed the output gradient with ones;
2. build a post-order list with an explicit stack — not recursion, so a
   1000-layer chain cannot overflow the C++ stack;
3. walk the list in reverse;
4. each node calls `input->accumulate_grad(partial)`, so a tensor used twice
   sums both contributions;
5. `zero_grad()` clears accumulations; `detach()` stops the graph.

### Why views need a scatter

Take `y = x.transpose(0, 1)`. The gradient arrives with the transposed layout,
but `x.grad` must be in `x`'s layout. `ViewBackward` stores both layouts and
maps by **storage offset**:

```
for each logical index of y:
    offset = y.offset + Σ y_index[d] * y_stride[d]
    slot   = Σ ((offset / x_stride[d]) % x_shape[d]) * x_dense_stride[d]
    x_grad[slot] += g[index]
```

This one rule covers transpose, narrow, squeeze and unsqueeze. `contiguous()`
and `clone()` keep logical order and use the identity fast path.

The first implementation simply reshaped the gradient. The finite-difference
checks caught it, and `tests/test_autograd.py` now covers the behaviour.

### Why nodes sometimes need a weak pointer

A node lives inside its output tensor. If a node also held a strong reference to
that output (unary ops and softmax reuse their result), the reference count could
never reach zero: a leak of about 750 bytes per training step, 1.1 GB over 600
steps. Those nodes hold `std::weak_ptr` instead. `tests/test_hardening.py` and
the memory test assert flat usage across 60+ steps.

Questions you should be able to answer:

1. Why does a post-order list guarantee every node sees its complete gradient?
2. What breaks if a node accumulates instead of assigns?
3. Why is `x.grad` dense in logical order even when `x` is a view?

---

## Part 4 — Kernels

`core/src/ops.cpp` holds the kernels, `core/src/conv.cpp` the convolution.

| Kernel | Loop order | Why |
| --- | --- | --- |
| element-wise | odometer over output | handles broadcast and any rank |
| matmul | parallel rows, inner `k` | rows are independent, cache-friendly reuse of `B` row |
| softmax | max, exp, normalise | stability |
| layer norm | row mean, variance, affine | one pass per row |
| cross-entropy | fused log-softmax + gather | avoids materialising two big tensors |
| conv2d | parallel over `N × O`, direct loops | no im2col buffer, backward written by hand |

All kernels dispatch on dtype with `for_each_dtype`, instantiating `float` and
`double`.

### Measured optimisation decisions

- **Parallel element-wise loops were rejected.** At 1M elements, spawning 16
  workers cost more than the work: ReLU went from 4.0 ms to 12.9 ms.
- **A typed ReLU fast path was accepted.** Removing the double promotion cut ReLU
  from 4.02 ms to 0.98 ms.
- **Native batched matmul was accepted.** Replacing the Python head loop made
  attention 4× faster (24.0 ms → 5.9 ms forward) and, more importantly, restored
  gradients that the loop-based version never produced.

### Threading

`parallel_for` splits work into at most `num_threads()` chunks. It is used where
per-row work is large: matmul rows, convolution output channels, and the flattened
`batch × M` rows of a batched product. `cortex.set_num_threads(n)` controls it.

---

## Part 5 — The neural network layer

`python/cortex/nn/` is thin on purpose: every layer composes engine operations,
so gradients come from the autograd rules rather than hand-written Python.

`Module` registers tensors assigned to attributes as parameters, non-trainable
tensors as buffers, and child modules recursively. `state_dict()` walks both sets,
which is why the sinusoidal position table survives a save.

`Linear.forward` reshapes inputs to 2-D, multiplies by `weight.T`, adds bias and
restores the leading dimensions — the transpose is a free view.

`MultiheadAttention.forward`:

```
qkv      = Linear(x)                 [B, T, 3D]
q,k,v    = three narrow() views      [B, T, D]
heads    = reshape + permute         [B, H, T, Dh]
scores   = batched_matmul(q, kᵀ)/√Dh + mask
weights  = softmax(scores, axis=-1)
context  = batched_matmul(weights, v)
merged   = permute + reshape         [B, T, D]
```

The mask is **additive**: 0 where reading is allowed, a large negative value where
blocked. `nn.causal_mask(T)` builds it.

`TransformerBlock` is pre-norm: `x + attn(ln1(x))`, then `x + ff(ln2(x))`.

Questions you should be able to answer:

1. Why does `contact = batched_matmul(weights, v)` need gradients for `v` but not
   for the mask?
2. What does pre-norm change compared with post-norm?
3. Why are positional encodings a buffer rather than a parameter?

---

## Part 6 — Optimiser mathematics

`python/cortex/optim/optimizers.py`.

SGD with momentum keeps a velocity buffer `v ← μv + g` and updates `p ← p − lr·v`.

Adam keeps first and second moments with bias correction:

```
m ← β₁m + (1−β₁)g
v ← β₂v + (1−β₂)g²
m̂ = m / (1−β₁ᵗ)      v̂ = v / (1−β₂ᵗ)
p ← p − lr · m̂ / (√v̂ + ε)
```

AdamW applies decoupled weight decay (`p ← p − lr·λ·p`) instead of adding
`λ·p` to the gradient.

Every update runs inside `no_grad()`: the optimiser must not build a graph.
`tests/test_hardening.py` compares the Adam update with a NumPy reference.

Gradient clipping (`optim/clip.py`) computes the global L2 norm, then scales every
gradient in place — one pass to measure, one to scale.

Schedules (`optim/schedulers.py`) are pure functions of the step index, so their
state is a single integer and a checkpoint resumes them exactly.

---

## Part 7 — Convolution

`conv2d` takes NCHW input and OIHW weights. For each output element it multiplies
a `C×KH×KW` patch by one filter. The backward pass computes:

- `dX` by scattering `dOut · W` back over the input patch positions;
- `dW` by accumulating `dOut · patch` over batch and spatial positions;
- `dB` by summing `dOut` over batch and space.

This is O(N·O·H·W·C·KH·KW) with no im2col buffer. The trade-off: it recomputes
patch addresses rather than reading a materialised matrix. At the sizes CORTEX
targets (28×28 digits) it is fast enough and keeps memory flat.

`scripts/audit_numerics.py` compares it with a NumPy reference and checks `dX` and
`dW` by finite differences.

---

## Part 8 — Memory and lifetime

`core/src/memory.cpp`:

- 64-byte aligned allocation so SIMD loads never straddle cache lines;
- reference-counted `Storage`, shared by every view;
- live and peak byte counters surfaced by `cortex.memory_stats()` and Studio.

Because views share storage, dropping the parent is safe while a view lives; the
storage dies with the last reference. The danger is keeping a huge base tensor
alive through a small view — a known property, documented in limitations.

---

## Part 9 — The Studio backend

`studio/backend/runner.py` starts one thread per run. Each iteration performs a
real training step, reads process telemetry (`psutil` is not required: counts come
from `resource`/`psutil` when present and from the engine's own counters), then
publishes a JSON event to SSE subscribers. The frontend keeps a bounded history
(600 points) and requests tensors, activations and the autograd graph on demand.

The graph panel is not a diagram of the intended architecture: it walks the
`GradNode` objects the engine just used (`cortex._C.autograd_graph`).

---

## Part 10 — Questions for review

If you can answer these, you understand the framework.

1. Why does broadcasting use stride 0 instead of materialising the expanded tensor?
2. Why is the backward traversal iterative?
3. Why can a transposed view not simply reshape its gradient?
4. Why do some grad nodes need `std::weak_ptr`?
5. What is the complexity of the direct convolution, and when does im2col win?
6. Why is the ReLU fast path faster, and why was parallel element-wise rejected?
7. Why does the optimiser step run inside `no_grad`?
8. What exactly does a `.cortex` checkpoint contain, and what protects it?
9. Why are attention masks additive rather than boolean?
10. What would break if `state_dict()` omitted buffers?

---

## Where to go next

- `docs/architecture.md` — the same system, described in one page per layer.
- `docs/api.md` — public surface.
- `docs/benchmarks.md` — measured numbers and method.
- `docs/limitations.md` — what is not implemented.
- `scripts/audit_numerics.py` — the executable version of every numerical claim.
