"""Neural network layers, all built on the native operations."""

from __future__ import annotations

import math

from .. import _C as C
from .._C import Tensor
from ..functional import linear
from . import init
from .module import Module


class Linear(Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = C.zeros([self.out_features, self.in_features], "float32", True)
        init.kaiming_uniform_(self.weight)
        if bias:
            self.bias = C.zeros([self.out_features], "float32", True)
            bound = 1.0 / math.sqrt(self.in_features)
            init.uniform_(self.bias, -bound, bound)
        else:
            self.bias = None

    def forward(self, x: Tensor) -> Tensor:
        return linear(x, self.weight, self.bias)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"


class Conv2d(Module):
    """2-D convolution over NCHW inputs."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)
        self.weight = C.zeros(
            [self.out_channels, self.in_channels, self.kernel_size, self.kernel_size], "float32", True
        )
        fan_in = self.in_channels * self.kernel_size * self.kernel_size
        bound = 1.0 / math.sqrt(fan_in)
        init.uniform_(self.weight, -bound, bound)
        if bias:
            self.bias = C.zeros([self.out_channels], "float32", True)
            init.uniform_(self.bias, -bound, bound)
        else:
            self.bias = None

    def forward(self, x: Tensor) -> Tensor:
        return C.conv2d(x, self.weight, self.bias, self.stride, self.padding)

    def extra_repr(self) -> str:
        return (
            f"{self.in_channels}->{self.out_channels}, kernel={self.kernel_size}, "
            f"stride={self.stride}, padding={self.padding}"
        )


class Embedding(Module):
    def __init__(self, num_embeddings: int, embedding_dim: int) -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.weight = C.zeros([self.num_embeddings, self.embedding_dim], "float32", True)
        init.normal_(self.weight, 0.0, 0.02)

    def forward(self, tokens: Tensor) -> Tensor:
        values = tokens.to_numpy().reshape(-1) if isinstance(tokens, Tensor) else list(tokens)
        out = C.embedding(self.weight, [int(v) for v in values])
        return out.reshape(list(tokens.shape) + [self.embedding_dim])


class LayerNorm(Module):
    def __init__(self, normalized_shape: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.normalized_shape = int(normalized_shape)
        self.eps = float(eps)
        self.weight = C.ones([self.normalized_shape], "float32", True)
        self.bias = C.zeros([self.normalized_shape], "float32", True)

    def forward(self, x: Tensor) -> Tensor:
        return C.layer_norm(x, self.weight, self.bias, self.eps)


class Dropout(Module):
    def __init__(self, p: float = 0.5) -> None:
        super().__init__()
        self.p = float(p)

    def forward(self, x: Tensor) -> Tensor:
        from ..functional import dropout

        return dropout(x, self.p, self.training)


class Flatten(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.reshape([x.size(0), int(x.numel // x.size(0))])


class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return C.relu(x)

    def __repr__(self) -> str:
        return "ReLU()"


class GELU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return C.gelu(x)

    def __repr__(self) -> str:
        return "GELU()"


class Tanh(Module):
    def forward(self, x: Tensor) -> Tensor:
        return C.tanh(x)

    def __repr__(self) -> str:
        return "Tanh()"


class Sigmoid(Module):
    def forward(self, x: Tensor) -> Tensor:
        return C.sigmoid(x)

    def __repr__(self) -> str:
        return "Sigmoid()"


class Sequential(Module):
    def __init__(self, *modules: Module) -> None:
        super().__init__()
        for index, module in enumerate(modules):
            self.register_module(str(index), module)

    def __iter__(self):
        return iter(self._modules.values())

    def __len__(self) -> int:
        return len(self._modules)

    def __getitem__(self, index):
        return list(self._modules.values())[index]

    def forward(self, x: Tensor) -> Tensor:
        for module in self._modules.values():
            x = module(x)
        return x

    def __repr__(self) -> str:
        body = "\n".join(f"  ({name}): {mod}" for name, mod in self._modules.items())
        return f"Sequential(\n{body}\n)"
