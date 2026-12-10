"""Multi-head self-attention and a pre-norm transformer block."""

from __future__ import annotations

import math

from .. import _C as C
from .._C import Tensor
from .layers import Dropout, LayerNorm, Linear
from .module import Module


def causal_mask(length: int) -> Tensor:
    """Additive mask: 0 where a position may be read, -1e9 where it may not."""
    import numpy as np

    allowed = np.tril(np.ones((length, length), dtype=np.float32))
    additive = (1.0 - allowed) * -1e9
    return C.from_numpy(np.ascontiguousarray(additive, dtype=np.float32), False)


def _heads(x: Tensor, batch: int, length: int, heads: int, head_dim: int) -> Tensor:
    return x.reshape([batch, length, heads, head_dim]).permute([0, 2, 1, 3])


def _merge_heads(x: Tensor, batch: int, length: int, heads: int, head_dim: int) -> Tensor:
    return x.permute([0, 2, 1, 3]).reshape([batch, length, heads * head_dim])


def _batched_matmul(a: Tensor, b: Tensor) -> Tensor:
    """[B, H, T, D] x [B, H, D, S] -> [B, H, T, S] using the 2-D kernel.

    ``[B, H, T, D]`` is already in memory order for a ``[B*H, T, D]`` reshape, so
    each head only needs its own matrix product; the results are written back
    into a preallocated output view.
    """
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


class MultiheadAttention(Module):
    """Standard scaled dot-product attention with an explicit head loop."""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        self.qkv = Linear(self.embed_dim, 3 * self.embed_dim)
        self.proj = Linear(self.embed_dim, self.embed_dim)
        self.attn_dropout = Dropout(dropout)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        batch, length = x.size(0), x.size(1)
        qkv = self.qkv(x)
        q = qkv.narrow(2, 0, self.embed_dim)
        k = qkv.narrow(2, self.embed_dim, self.embed_dim)
        v = qkv.narrow(2, 2 * self.embed_dim, self.embed_dim)
        q = _heads(q, batch, length, self.num_heads, self.head_dim)
        k = _heads(k, batch, length, self.num_heads, self.head_dim)
        v = _heads(v, batch, length, self.num_heads, self.head_dim)

        scores = _batched_matmul(q, k.permute([0, 1, 3, 2]))
        scores = scores * (1.0 / math.sqrt(self.head_dim))
        if mask is not None:
            scores = scores + mask
        weights = C.softmax(scores, -1)
        weights = self.attn_dropout(weights)
        ctx = _batched_matmul(weights, v)
        merged = _merge_heads(ctx, batch, length, self.num_heads, self.head_dim)
        return self.proj(merged)


class TransformerBlock(Module):
    """Pre-LayerNorm transformer block: attention then a GELU feed-forward."""

    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0) -> None:
        super().__init__()
        hidden = int(embed_dim * mlp_ratio)
        self.ln1 = LayerNorm(embed_dim)
        self.attn = MultiheadAttention(embed_dim, num_heads, dropout)
        self.ln2 = LayerNorm(embed_dim)
        self.ff1 = Linear(embed_dim, hidden)
        self.ff2 = Linear(hidden, embed_dim)
        self.drop = Dropout(dropout)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        x = x + self.drop(self.attn(self.ln1(x), mask))
        h = C.gelu(self.ff1(self.ln2(x)))
        x = x + self.drop(self.ff2(h))
        return x


class PositionalEncoding(Module):
    """Sinusoidal absolute position encoding, computed once and reused."""

    def __init__(self, embed_dim: int, max_length: int = 512) -> None:
        super().__init__()
        import numpy as np

        positions = np.arange(max_length)[:, None]
        div = np.exp(np.arange(0, embed_dim, 2) * (-math.log(10000.0) / embed_dim))
        table = np.zeros((max_length, embed_dim), dtype=np.float32)
        table[:, 0::2] = np.sin(positions * div)
        table[:, 1::2] = np.cos(positions * div[: table[:, 1::2].shape[1]])
        self.embed_dim = int(embed_dim)
        self.max_length = int(max_length)
        self.register_buffer("table", C.from_numpy(table, False))

    def register_buffer(self, name: str, tensor: Tensor) -> None:
        object.__setattr__(self, name, tensor)
        self._buffers = getattr(self, "_buffers", {})
        self._buffers[name] = tensor

    def forward(self, x: Tensor) -> Tensor:
        length = x.size(1)
        if length > self.max_length:
            raise ValueError(f"sequence length {length} exceeds positional table {self.max_length}")
        return x + self.table.narrow(0, 0, length).unsqueeze(0)
