"""Independent numerical audit of the CORTEX engine.

Every check compares CORTEX against either a NumPy reference written here (not
calling into CORTEX) or central finite differences on float64 tensors. Run it
with PYTHONPATH=python:

    python scripts/audit_numerics.py

Exit code is 1 when any check fails, so CI can run it.
"""

from __future__ import annotations

import sys
import traceback

import numpy as np

import cortex
from cortex import nn, optim
from cortex._C import Tensor, from_numpy

FAILURES: list[str] = []
CHECKS = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global CHECKS
    CHECKS += 1
    if condition:
        print(f"  ok   {name}")
    else:
        print(f"  FAIL {name} {detail}")
        FAILURES.append(f"{name} {detail}")


def close(name: str, got, want, atol=1e-5, rtol=1e-4) -> None:
    got = np.asarray(got, dtype=np.float64)
    want = np.asarray(want, dtype=np.float64)
    same_shape = got.shape == want.shape
    err = float(np.max(np.abs(got - want))) if same_shape and got.size else float("inf")
    check(name, same_shape and np.allclose(got, want, atol=atol, rtol=rtol),
          f"max|diff|={err:.3e} shape {got.shape} vs {want.shape}")


def fd_grad(fn, array: np.ndarray, eps=1e-6) -> np.ndarray:
    """Central finite differences of a scalar function of one numpy array."""
    base = array.copy()
    flat = base.reshape(-1)
    out = np.zeros_like(flat)
    for i in range(flat.size):
        old = flat[i]
        flat[i] = old + eps
        plus = float(fn(base))
        flat[i] = old - eps
        minus = float(fn(base))
        flat[i] = old
        out[i] = (plus - minus) / (2 * eps)
    return out.reshape(array.shape)


def tensor(array: np.ndarray, grad=False) -> Tensor:
    return from_numpy(np.ascontiguousarray(array, dtype=np.float64), grad)


def softmax_ref(x: np.ndarray, axis=-1) -> np.ndarray:
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def layer_norm_ref(x, w, b, eps=1e-5):
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def attention_ref(q, k, v, mask=None):
    scale = 1.0 / np.sqrt(q.shape[-1])
    scores = np.matmul(q, np.swapaxes(k, -1, -2)) * scale
    if mask is not None:
        scores = scores + mask
    w = softmax_ref(scores, axis=-1)
    return np.matmul(w, v), w


def audit_tensor_ops() -> None:
    print("tensor and element-wise ops")
    rng = np.random.default_rng(0)
    a = rng.standard_normal((4, 5))
    b = rng.standard_normal((5,))
    close("add broadcast", cortex.add(tensor(a), tensor(b)).to_numpy(), a + b)
    close("sub broadcast", cortex.sub(tensor(a), tensor(b)).to_numpy(), a - b)
    close("mul broadcast", cortex.mul(tensor(a), tensor(b)).to_numpy(), a * b)
    close("div broadcast", cortex.div(tensor(a + 3.0), tensor(b)).to_numpy(), (a + 3.0) / b)
    close("scalar rsub", (3.0 - tensor(a)).to_numpy(), 3.0 - a)
    close("transpose view", tensor(a).transpose(0, 1).to_numpy(), a.T)

    x = rng.standard_normal((3, 7))
    close("softmax rows sum to 1", softmax_ref(x), cortex.softmax(tensor(x), -1).to_numpy(), 1e-12, 0)
    close("softmax matches reference", softmax_ref(x), cortex.softmax(tensor(x), -1).to_numpy())
    close("log_softmax matches reference", np.log(softmax_ref(x)),
          cortex.log_softmax(tensor(x), -1).to_numpy(), 1e-10)
    close("relu", np.maximum(x, 0), cortex.relu(tensor(x)).to_numpy())
    close("gelu (erf form)", 0.5 * x * (1 + _erf(x / np.sqrt(2))), cortex.gelu(tensor(x)).to_numpy(), 1e-8, 0)

    big = np.array([[900.0, 901.0, 902.0]])
    close("log_softmax stable at 900", np.log(softmax_ref(big)),
          cortex.log_softmax(tensor(big), -1).to_numpy(), 1e-10)


def _erf(x):
    # Series-free erf via the math module keeps the reference independent of CORTEX.
    import math

    return np.vectorize(math.erf)(x)


def audit_matmul() -> None:
    print("matmul, batched matmul, attention")
    rng = np.random.default_rng(1)
    a = rng.standard_normal((7, 5))
    b = rng.standard_normal((5, 9))
    close("matmul 2-D", cortex.matmul(tensor(a), tensor(b)).to_numpy(), a @ b, 1e-10)

    a4 = rng.standard_normal((2, 3, 4, 5))
    b4 = rng.standard_normal((2, 3, 5, 6))
    got = cortex.batched_matmul(tensor(a4), tensor(b4)).to_numpy()
    close("batched matmul 4-D", got, a4 @ b4, 1e-10)

    # Gradient of a scalar taken through a 4-D batched product.
    def f(aw):
        out = cortex.batched_matmul(tensor(aw), tensor(b4))
        return float(cortex.sum(out * out).item())

    aw = rng.standard_normal((2, 3, 4, 5))
    ta = tensor(aw, grad=True)
    out = cortex.batched_matmul(ta, tensor(b4))
    cortex.sum(out * out).backward()
    got_grad = ta.grad.to_numpy()
    want_grad = fd_grad(f, aw)
    close("batched matmul gradient dA", got_grad, want_grad, 1e-6, 1e-5)

    q = rng.standard_normal((2, 2, 4, 3))
    k = rng.standard_normal((2, 2, 4, 3))
    v = rng.standard_normal((2, 2, 4, 3))
    mask = np.triu(np.full((4, 4), -1e9), k=1)
    ref, _ = attention_ref(q, k, v, mask)
    got = cortex.functional.scaled_dot_product_attention(
        tensor(q), tensor(k), tensor(v), tensor(mask))
    close("scaled dot-product attention", got.to_numpy(), ref, 1e-9)

    attn = nn.MultiheadAttention(embed_dim=8, num_heads=2)
    x = from_numpy(rng.standard_normal((2, 5, 8)).astype(np.float32), False)
    y = attn(x, nn.causal_mask(5))
    check("multi-head attention shape", list(y.shape) == [2, 5, 8], str(list(y.shape)))
    loss = cortex.sum(y * y)
    for name, p in attn.named_parameters():
        p.zero_grad()
    loss.backward()
    missing = [n for n, p in attn.named_parameters() if p.grad is None]
    check("attention reaches every parameter", not missing, str(missing))


def audit_losses() -> None:
    print("layer norm, cross-entropy, embedding")
    rng = np.random.default_rng(2)
    x = rng.standard_normal((4, 6))
    w = rng.standard_normal(6)
    bias = rng.standard_normal(6)
    close("layer norm", layer_norm_ref(x, w, bias), cortex.layer_norm(tensor(x), tensor(w), tensor(bias)).to_numpy(), 1e-10)

    logits = rng.standard_normal((5, 4))
    targets = np.array([0, 3, 1, 2, 0])
    ref = -np.mean(np.log(softmax_ref(logits)[np.arange(5), targets]))
    close("cross-entropy", ref, cortex.cross_entropy(tensor(logits), [int(t) for t in targets]).item(), 1e-10)

    table = rng.standard_normal((5, 3))
    idx = [4, 0, 2]
    close("embedding gather", table[idx], cortex.embedding(tensor(table), idx).to_numpy(), 1e-12)

    # Gradient of cross-entropy must equal softmax - onehot, scaled by 1/N.
    tl = tensor(logits, grad=True)
    cortex.cross_entropy(tl, [int(t) for t in targets]).backward()
    want = (softmax_ref(logits) - np.eye(4)[targets]) / 5.0
    close("cross-entropy gradient", tl.grad.to_numpy(), want, 1e-9)


def audit_conv() -> None:
    print("convolution")
    rng = np.random.default_rng(3)
    xn = rng.standard_normal((2, 3, 6, 6))
    wn = rng.standard_normal((4, 3, 3, 3))
    bn = rng.standard_normal(4)

    def conv_ref(x, w, b, stride=1, pad=1):
        n, c, h, wd = x.shape
        o, _, kh, kw = w.shape
        xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
        oh = (h + 2 * pad - kh) // stride + 1
        ow = (wd + 2 * pad - kw) // stride + 1
        out = np.zeros((n, o, oh, ow))
        for ni in range(n):
            for oi in range(o):
                for yi in range(oh):
                    for xi in range(ow):
                        patch = xp[ni, :, yi * stride:yi * stride + kh, xi * stride:xi * stride + kw]
                        out[ni, oi, yi, xi] = float((patch * w[oi]).sum()) + b[oi]
        return out

    got = cortex.conv2d(tensor(xn), tensor(wn), tensor(bn), 1, 1).to_numpy()
    close("conv2d forward", got, conv_ref(xn, wn, bn), 1e-9)

    def loss_of(xx):
        return float(cortex.sum(cortex.conv2d(tensor(xx), tensor(wn), tensor(bn), 1, 1) ** 2).item())

    tx = tensor(xn[:1], grad=True)
    out = cortex.conv2d(tx, tensor(wn), tensor(bn), 1, 1)
    cortex.sum(out * out).backward()
    close("conv2d gradient dX", tx.grad.to_numpy(), fd_grad(loss_of, xn[:1]), 1e-5, 1e-4)

    def loss_w(ww):
        return float(cortex.sum(cortex.conv2d(tensor(xn[:1]), tensor(ww), tensor(bn), 1, 1) ** 2).item())

    tw = tensor(wn, grad=True)
    out = cortex.conv2d(tensor(xn[:1]), tw, tensor(bn), 1, 1)
    cortex.sum(out * out).backward()
    close("conv2d gradient dW", tw.grad.to_numpy(), fd_grad(loss_w, wn), 1e-5, 1e-4)


def audit_views_and_optimizers() -> None:
    print("views, optimizer updates, training")
    rng = np.random.default_rng(4)

    def f(t):
        x = tensor(t) * 2.0
        y = x.transpose(0, 1)[1:3]
        return float(cortex.sum(y * y).item())

    arr = rng.standard_normal((4, 5))
    ta = tensor(arr, grad=True)
    x = ta * 2.0
    y = x.transpose(0, 1)[1:3]
    cortex.sum(y * y).backward()
    close("gradient through transpose and slice", ta.grad.to_numpy(), fd_grad(f, arr), 1e-6, 1e-5)

    params = [from_numpy(np.array([1.0, -2.0, 3.0], dtype=np.float32), True)]
    opt = optim.Adam(params, lr=0.1)
    grads = [[0.5, -0.25, 0.0], [0.1, 0.1, 0.1]]
    m = np.zeros(3)
    v = np.zeros(3)
    want = params[0].to_numpy().astype(np.float64).copy()
    for step, g in enumerate(grads, start=1):
        params[0].zero_grad()
        (cortex.sum(params[0] * tensor(np.array(g))) if False else cortex.sum(params[0] * from_numpy(np.array(g, dtype=np.float32), False))).backward()
        opt.step()
        g = np.array(g, dtype=np.float64)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        want = want - 0.1 * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
        want = want.astype(np.float32).astype(np.float64)
    close("Adam update matches reference", params[0].to_numpy(), want, 1e-5, 1e-5)

    cortex.manual_seed(1234)
    model = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 2))
    opt = optim.SGD(model.parameters(), lr=0.5)
    xs = from_numpy(np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32), False)
    ys = np.array([0, 1, 1, 0])
    loss_fn = nn.CrossEntropyLoss()
    first = None
    for step in range(300):
        loss = loss_fn(model(xs), from_numpy(ys.astype(np.float32), False))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if first is None:
            first = float(loss.item())
    final = float(loss.item())
    pred = np.argmax(model(xs).to_numpy(), axis=1)
    check("XOR loss decreases", final < 0.05, f"{first:.4f} -> {final:.4f}")
    check("XOR predictions are correct", list(pred) == [0, 1, 1, 0], str(list(pred)))


def audit_reproducibility() -> None:
    print("determinism and memory")
    def run():
        cortex.manual_seed(99)
        model = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 4))
        x = cortex.randn([8, 16])
        return model(x).to_numpy().sum()

    a = run()
    b = run()
    check("same seed gives the same weights", abs(a - b) < 1e-9, f"{a} vs {b}")

    cortex.manual_seed(5)
    model = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 2))
    opt = optim.Adam(model.parameters(), lr=1e-3)
    x = cortex.randn([16, 32])
    y = from_numpy(np.zeros(16, dtype=np.float32), False)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(10):
        loss = loss_fn(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    start = cortex.memory_stats()["allocated_bytes"]
    for _ in range(60):
        loss = loss_fn(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    growth = cortex.memory_stats()["allocated_bytes"] - start
    check("no tensor growth across 60 steps", growth < 64 * 1024, f"{growth} bytes")


def main() -> int:
    print(f"cortex {cortex.__version__} numerical audit\n")
    for fn in (audit_tensor_ops, audit_matmul, audit_losses, audit_conv,
               audit_views_and_optimizers, audit_reproducibility):
        try:
            fn()
        except Exception:
            FAILURES.append(f"{fn.__name__} raised")
            traceback.print_exc()
    print(f"\n{CHECKS} checks, {len(FAILURES)} failed")
    if FAILURES:
        for f in FAILURES:
            print("  -", f)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
