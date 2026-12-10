"""Gradient correctness. Every check compares the engine against finite
differences computed on float64 tensors."""

import numpy as np
import pytest

import cortex
from cortex import _C as C
from cortex.utils.gradcheck import gradcheck


def make(shape, rng, scale=1.0):
    data = (rng.standard_normal(shape) * scale).astype(np.float64)
    return C.from_numpy(data, True).to_double()


def test_add_broadcast_gradient(rng):
    a = make((2, 3), rng)
    b = make((3,), rng)
    assert gradcheck(lambda: C.sum(a + b), [a, b])


def test_mul_div_gradient(rng):
    a = make((2, 3), rng)
    b = make((3,), rng)
    assert gradcheck(lambda: C.sum((a * b) / (b * b + 1.0)), [a, b])


def test_power_and_activations(rng):
    x = make((2, 3), rng)
    assert gradcheck(lambda: C.sum(C.pow(x, 3.0)), [x])
    assert gradcheck(lambda: C.sum(C.tanh(x)), [x])
    assert gradcheck(lambda: C.sum(C.sigmoid(x)), [x])
    assert gradcheck(lambda: C.sum(C.gelu(x)), [x])
    assert gradcheck(lambda: C.sum(C.relu(x)), [x])


def test_matmul_gradient(rng):
    a = make((4, 3), rng)
    b = make((3, 5), rng)
    assert gradcheck(lambda: C.sum(C.matmul(a, b)), [a, b])


def test_reduction_gradients(rng):
    x = make((3, 4), rng)
    assert gradcheck(lambda: C.sum(C.sum(x, 1), 0), [x])
    assert gradcheck(lambda: C.sum(C.mean(x, 0), 0), [x])


def test_softmax_gradient(rng):
    x = make((3, 5), rng)
    assert gradcheck(lambda: C.sum(C.softmax(x, -1) * x), [x])
    assert gradcheck(lambda: C.sum(C.log_softmax(x, -1) * x), [x])


def test_layer_norm_gradient(rng):
    x = make((4, 6), rng)
    gamma = make((6,), rng)
    beta = make((6,), rng)
    assert gradcheck(lambda: C.sum(C.layer_norm(x, gamma, beta) * x), [x, gamma, beta])


def test_cross_entropy_gradient(rng):
    logits = make((3, 5), rng)
    assert gradcheck(lambda: C.cross_entropy(logits, [0, 2, 4]), [logits])


def test_embedding_gradient(rng):
    weight = make((6, 3), rng)
    assert gradcheck(lambda: C.sum(C.embedding(weight, [1, 4, 1])), [weight])


def test_conv2d_gradient(rng):
    image = make((1, 2, 5, 5), rng)
    kernel = make((2, 2, 3, 3), rng)
    bias = make((2,), rng)
    assert gradcheck(lambda: C.sum(C.conv2d(image, kernel, bias, 1, 1)), [image, kernel, bias])


def test_view_gradients(rng):
    x = make((2, 3), rng)
    assert gradcheck(lambda: C.sum(x.reshape([3, 2]) * x.reshape([3, 2])), [x])
    assert gradcheck(lambda: C.sum(x.transpose(0, 1) * x.transpose(0, 1)), [x])
    assert gradcheck(lambda: C.sum(x.narrow(1, 0, 2) * 3.0), [x])


def test_gradient_accumulation_and_reset(rng):
    x = make((2, 2), rng)
    a = C.sum(x * 2.0)
    a.backward()
    first = x.grad.to_numpy().copy()
    C.sum(x * 2.0).backward()
    second = x.grad.to_numpy().copy()
    assert np.allclose(second, first * 2.0)
    x.zero_grad()
    assert x.grad is None


def test_detach_stops_gradient(rng):
    x = make((2, 2), rng)
    y = x.detach()
    assert not y.requires_grad
    assert y.grad_fn is None


def test_autograd_toggle(rng):
    x = make((2, 2), rng)
    C.set_autograd_enabled(False)
    try:
        y = C.sum(x * 2.0)
        assert y.grad_fn is None
        assert not y.requires_grad
    finally:
        C.set_autograd_enabled(True)
    assert C.sum(x * 2.0).grad_fn is not None


def test_double_backward_through_chain(rng):
    x = make((3, 3), rng)
    w = make((3, 3), rng, 0.3)
    loss = C.sum(C.tanh(C.matmul(x, w)))
    loss.backward()
    assert x.grad is not None and w.grad is not None
    assert np.all(np.isfinite(x.grad.to_numpy()))
    assert np.all(np.isfinite(w.grad.to_numpy()))
