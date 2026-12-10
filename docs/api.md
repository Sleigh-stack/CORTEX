# CORTEX API reference

Everything listed here is implemented in this repository. Signatures are the public
surface; internal helpers are omitted.

## Top-level package

```python
import cortex
```

| Name | Description |
| --- | --- |
| `cortex.Tensor` | Native tensor type. Created by factories, never constructed directly. |
| `cortex.from_numpy(array, requires_grad=False)` | Copy a `float32`/`float64` numpy array into a tensor. |
| `cortex.zeros/ones/full/arange(shape, ...)` | Tensor factories. |
| `cortex.matmul(a, b)` | 2-D matrix product. |
| `cortex.softmax(x, dim=-1)` | Numerically stable softmax. |
| `cortex.log_softmax(x, dim=-1)` | Log of softmax, used by fused losses. |
| `cortex.layer_norm(x, weight, bias, eps=1e-5)` | Layer normalisation over the last axis. |
| `cortex.cross_entropy(logits, targets)` | Mean softmax cross-entropy, `targets` a list of class indices. |
| `cortex.conv2d(x, weight, bias=None, stride=1, padding=0)` | NCHW convolution. |
| `cortex.embedding(weight, indices)` | Row gather returning `[len(indices), dim]`. |
| `cortex.memory_stats()` | `{allocated_bytes, peak_bytes, live_buffers}`. |
| `cortex.set_num_threads(n)`, `cortex.num_threads()` | Control the worker pool. |
| `cortex.set_autograd_enabled(flag)` | Build graphs or not. |
| `cortex.manual_seed(seed)` | Seed the framework generator (weights, dropout, shuffling). |

## Tensor

Metadata is read-only; layout operations return new tensors, mostly zero-copy.

| Member | Meaning |
| --- | --- |
| `shape`, `strides`, `ndim`, `numel`, `dtype` | Layout metadata (`dtype` is `"float32"` or `"float64"`). |
| `is_contiguous`, `is_view`, `storage_bytes` | Storage inspection. |
| `requires_grad`, `grad`, `has_grad`, `grad_fn`, `is_leaf` | Autograd state. |
| `item()` | Scalar value; raises for non-scalars. |
| `to_numpy()`, `tolist()` | Copy values out. |
| `reshape(shape)`, `flatten()`, `squeeze(dim)`, `unsqueeze(dim)` | Shape operations. |
| `transpose(d0, d1)`, `permute(order)` | Zero-copy stride permutation. |
| `narrow(dim, start, length)`, `slice(start, stop)` | Zero-copy slices. |
| `index_select(indices)`, `tensor[[0, 4, 9]]` | Row gather. |
| `contiguous()`, `clone()`, `detach()` | Copies or graph severing. |
| `backward(gradient=None)` | Reverse-mode differentiation. |
| `zero_grad()` | Drop accumulated gradients. |
| `copy_(src)`, `fill_(value)`, `mul_(factor)`, `add_(other, alpha)` | In-place updates used by optimisers. |
| `+ - * / **`, unary `-`, scalar operands | Operator overloads routed through the engine. |

## `cortex.nn`

| Class | Notes |
| --- | --- |
| `Module` | Registers parameters, buffers and children; `parameters()`, `named_parameters()`, `buffers()`, `state_dict()`, `load_state_dict()`, `train()`, `eval()`, `zero_grad()`, `parameter_count()`. |
| `Linear(in_features, out_features, bias=True)` | He initialisation. |
| `Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True)` | Uniform initialisation scaled by fan-in. |
| `Embedding(num_embeddings, embedding_dim)` | Normal(0, 0.02) initialisation. |
| `LayerNorm(normalized_shape, eps=1e-5)` | Learnable scale and shift. |
| `Dropout(p=0.5)` | Inverted scaling, active in training mode only. |
| `ReLU`, `GELU`, `Tanh`, `Sigmoid` | Activation modules for `Sequential`. |
| `Flatten()` | `[N, ...] -> [N, numel/N]`. |
| `Sequential(*modules)` | Ordered container, indexable. |
| `MultiheadAttention(embed_dim, num_heads, dropout=0.0)` | Causal or additive mask argument. |
| `TransformerBlock(embed_dim, num_heads, mlp_ratio=4.0, dropout=0.0)` | Pre-norm, GELU MLP. |
| `PositionalEncoding(embed_dim, max_length=512)` | Sinusoidal table registered as a buffer. |
| `causal_mask(length)` | Additive mask: 0 allowed, -1e9 blocked. |
| `MSELoss`, `CrossEntropyLoss`, `BCELoss` | Loss functions. |
| `nn.init.*` | `zeros_`, `ones_`, `constant_`, `normal_`, `uniform_`, `kaiming_uniform_`, `xavier_uniform_`, `orthogonal_`. |

## `cortex.optim`

| Class | State |
| --- | --- |
| `SGD(params, lr, momentum=0.0)` | Optional velocity buffer. |
| `Adam(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)` | First and second moments, bias correction. |
| `AdamW(params, ...)` | Adam with decoupled weight decay. |

All optimisers expose `step()`, `zero_grad()` and a `steps` counter. Parameters must have
`requires_grad=True`.

## `cortex.utils`

| Name | Description |
| --- | --- |
| `load_mnist(root=None, train=True, limit=None)` | Downloads IDX files once, returns `(images [N,1,28,28], labels)`. |
| `load_text(limit=None)` | Tiny Shakespeare into one string, cached in `data/`. |
| `TensorDataset(features, labels)`, `DataLoader(dataset, batch_size, shuffle)` | Batching with the framework generator. |
| `accuracy(logits, targets)`, `confidence(logits)`, `confusion_matrix(...)` | Metrics computed from tensor values. |
| `gradcheck(fn, tensors, ...)`, `numeric_gradient(fn, tensor)` | Finite-difference validation. |
| `save(state, path, metadata)`, `load(path)`, `save_model(model, path, metadata)` | `.cortex` persistence with a SHA-256 payload check. |

## Native extras

`cortex._C` also exposes `autograd_graph(tensor)` (used by Studio) and
`graph_node_count()` for the status bar. These are implementation details; they are
documented because the interface depends on them.
