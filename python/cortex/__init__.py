"""CORTEX — intelligence, engineered from the ground up.

A small, readable machine learning framework with a native C++ engine.
Everything in this package runs on tensor operations executed by the native
kernel library; there is no PyTorch, TensorFlow or JAX underneath.
"""

from . import _C
from ._C import (
    Tensor,
    add,
    add_scalar,
    argmax_rows,
    autograd_enabled,
    conv2d,
    cross_entropy,
    embedding,
    exp,
    gelu,
    hardware_threads,
    layer_norm,
    log,
    log_softmax,
    matmul,
    max_value,
    mean,
    memory_stats,
    mul,
    mul_scalar,
    num_threads,
    ones,
    pow,
    relu,
    reset_peak_memory,
    rsub_scalar,
    set_autograd_enabled,
    set_num_threads,
    sigmoid,
    softmax,
    sqrt,
    sub,
    sub_scalar,
    sum,
    tanh,
    variance,
    zeros,
    arange,
    full,
    graph_node_count,
    from_numpy,
    div,
    batched_matmul,
)
from . import functional, nn, optim, utils
from . import functional as F
from .context import enable_grad, no_grad
from .random import manual_seed, rand, randint, randn, uniform

__version__ = "0.2.0"
__all__ = [
    "Tensor",
    "no_grad",
    "enable_grad",
    "functional",
    "nn",
    "optim",
    "utils",
    "F",
    "manual_seed",
    "randn",
    "rand",
    "uniform",
    "randint",
    "zeros",
    "ones",
    "full",
    "arange",
    "from_numpy",
    "matmul",
    "batched_matmul",
    "softmax",
    "log_softmax",
    "layer_norm",
    "cross_entropy",
    "embedding",
    "conv2d",
    "memory_stats",
    "set_num_threads",
    "num_threads",
    "hardware_threads",
    "graph_node_count",
]
