"""Phase II tests: batched matmul, schedules, clipping, checkpoints, no-grad."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

import cortex
from cortex import nn, optim
from cortex._C import from_numpy


def f32(values, grad=False):
    return from_numpy(np.ascontiguousarray(values, dtype=np.float32), grad)


def f64(values, grad=False):
    return from_numpy(np.ascontiguousarray(values, dtype=np.float64), grad)


def test_randn_default_is_float32():
    t = cortex.randn([4, 3])
    assert t.dtype == "float32"
    assert t.shape == [4, 3]


def test_batched_matmul_matches_numpy():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((2, 3, 4, 5))
    b = rng.standard_normal((2, 3, 5, 6))
    got = cortex.batched_matmul(f64(a), f64(b)).to_numpy()
    assert np.allclose(got, a @ b, atol=1e-10)


def test_batched_matmul_rejects_mismatched_batches():
    with pytest.raises(ValueError):
        cortex.batched_matmul(f32(np.zeros((2, 2, 3), dtype=np.float32)),
                              f32(np.zeros((3, 3, 2), dtype=np.float32)))


def test_attention_gradient_is_numerically_correct():
    """Finite differences on float64 tensors, through batched matmul and softmax."""
    rng = np.random.default_rng(1)
    q = f64(rng.standard_normal((2, 2, 3, 4)), grad=True)
    k = f64(rng.standard_normal((2, 2, 3, 4)), grad=True)
    v = f64(rng.standard_normal((2, 2, 3, 4)), grad=True)
    allowed = np.tril(np.ones((3, 3)))
    mask = f64((1.0 - allowed) * -1e9)

    def objective():
        out = cortex.functional.scaled_dot_product_attention(q, k, v, mask)
        return cortex.sum(out * out)

    assert cortex.utils.gradcheck(objective, [q, k, v], eps=1e-6, atol=1e-6, rtol=1e-5)


def test_multihead_attention_reaches_every_parameter():
    cortex.manual_seed(3)
    attn = nn.MultiheadAttention(embed_dim=4, num_heads=2)
    x = f32(np.random.default_rng(1).standard_normal((2, 3, 4)))
    cortex.sum(attn(x, nn.causal_mask(3)) ** 2).backward()
    for name, param in attn.named_parameters():
        assert param.grad is not None, name
        assert np.all(np.isfinite(param.grad.to_numpy())), name


def test_softmax_attention_shapes_and_masking():
    q = f32(np.random.default_rng(2).standard_normal((2, 2, 3, 4)))
    k = f32(np.random.default_rng(3).standard_normal((2, 2, 3, 4)))
    v = f32(np.random.default_rng(4).standard_normal((2, 2, 3, 4)))
    out = cortex.functional.scaled_dot_product_attention(q, k, v)
    assert list(out.shape) == [2, 2, 3, 4]

    # Causal masking: position 0 may only read position 0, so its output is v[...,0,:].
    mask = f32(np.triu(np.full((3, 3), -1e9, dtype=np.float32), 1))
    masked = cortex.functional.scaled_dot_product_attention(q, k, v, mask).to_numpy()
    assert np.allclose(masked[..., 0, :], v.to_numpy()[..., 0, :], atol=1e-5)


def test_no_grad_disables_graph_construction():
    x = f32(np.ones((2, 2)), grad=True)
    with cortex.no_grad():
        y = x * 2.0
        assert y.grad_fn is None
    z = x * 2.0
    assert z.grad_fn is not None


def test_grad_clipping_scales_to_max_norm():
    params = [f32(np.array([3.0, 4.0]), grad=True)]
    cortex.sum(params[0] * f32(np.array([6.0, 8.0]))).backward()
    before = optim.grad_norm(params)
    assert before == pytest.approx(10.0)
    measured = optim.clip_grad_norm_(params, max_norm=1.0)
    assert measured == pytest.approx(10.0)
    assert optim.grad_norm(params) == pytest.approx(1.0, rel=1e-6)


def test_clip_grad_value_clamps_elements():
    p = f32(np.array([1.0, -2.0, 3.0]), grad=True)
    cortex.sum(p * f32(np.array([10.0, -10.0, 0.5]))).backward()
    optim.clip_grad_value_([p], 1.0)
    assert np.allclose(p.grad.to_numpy(), [1.0, -1.0, 0.5])


def test_cosine_schedule_endpoints_and_midpoint():
    p = f32(np.zeros(3), grad=True)
    opt = optim.SGD([p], lr=1.0)
    sched = optim.CosineAnnealingLR(opt, total_steps=10)
    assert sched.lr_at(0) == pytest.approx(1.0)
    assert sched.lr_at(10) == pytest.approx(0.0, abs=1e-12)
    assert sched.lr_at(5) == pytest.approx(0.5, abs=1e-9)
    sched.step()
    assert opt.lr == pytest.approx(sched.lr_at(1))


def test_warmup_cosine_schedule():
    p = f32(np.zeros(3), grad=True)
    opt = optim.SGD([p], lr=2.0)
    sched = optim.WarmupCosineLR(opt, warmup_steps=4, total_steps=20)
    assert sched.lr_at(1) == pytest.approx(0.5)
    assert sched.lr_at(4) == pytest.approx(2.0)
    assert sched.lr_at(20) == pytest.approx(0.0, abs=1e-12)


def test_step_schedule_quarters():
    p = f32(np.zeros(2), grad=True)
    opt = optim.SGD([p], lr=1.0)
    sched = optim.StepLR(opt, step_size=2, gamma=0.5)
    assert sched.lr_at(0) == 1.0
    assert sched.lr_at(2) == 0.5
    assert sched.lr_at(6) == 0.125


def _train_steps(model, optimizer, x, y, steps):
    loss_fn = nn.CrossEntropyLoss()
    losses = []
    for _ in range(steps):
        loss = loss_fn(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    return losses


def test_checkpoint_resumes_training_exactly(tmp_path: Path):
    rng = np.random.default_rng(7)
    x = f32(rng.standard_normal((8, 4)))
    y = f32(rng.integers(0, 3, size=8).astype(np.float32))

    cortex.manual_seed(11)
    model = nn.Sequential(nn.Linear(4, 6), nn.ReLU(), nn.Linear(6, 3))
    optimizer = optim.Adam(model.parameters(), lr=1e-2)
    _train_steps(model, optimizer, x, y, 5)

    path = tmp_path / "checkpoint.cortex"
    cortex.utils.save_checkpoint(path, model, optimizer, step=5)

    continued = _train_steps(model, optimizer, x, y, 3)

    # Restore into a fresh model and optimiser; the next three losses must match.
    cortex.manual_seed(999)
    fresh = nn.Sequential(nn.Linear(4, 6), nn.ReLU(), nn.Linear(6, 3))
    fresh_opt = optim.Adam(fresh.parameters(), lr=1e-2)
    meta = cortex.utils.load_checkpoint(path, fresh, fresh_opt)
    assert meta["step"] == 5
    assert fresh_opt.steps == 5
    resumed = _train_steps(fresh, fresh_opt, x, y, 3)

    assert np.allclose(continued, resumed, atol=1e-6)


def test_model_state_round_trip_is_exact(tmp_path: Path):
    cortex.manual_seed(5)
    model = nn.Sequential(nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 2))
    x = f32(np.random.default_rng(3).standard_normal((4, 3)))
    before = model(x).to_numpy()

    path = tmp_path / "model.cortex"
    cortex.utils.save_model(model, path, {"note": "round trip"})
    state, meta = cortex.utils.load(path)
    assert meta["note"] == "round trip"

    cortex.manual_seed(77)
    clone = nn.Sequential(nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 2))
    clone.load_state_dict(state)
    assert np.array_equal(before, clone(x).to_numpy())


def test_parameter_analysis_reports_real_statistics():
    model = nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 2))
    rows = cortex.utils.parameter_stats(model)
    names = [r["name"] for r in rows]
    assert names == ["0.weight", "0.bias", "2.weight", "2.bias"]
    total = sum(int(r["count"]) for r in rows)
    assert total == model.parameter_count()
    for row in rows:
        assert math.isfinite(float(row["mean"]))
        assert float(row["std"]) >= 0.0
    text = cortex.utils.model_summary(model)
    assert "total" in text and "0.weight" in text
    groups = cortex.utils.parameter_groups(model)
    assert sum(groups.values()) == total


def test_evaluation_under_no_grad_is_deterministic_and_graph_free():
    cortex.manual_seed(1)
    model = nn.Sequential(nn.Linear(6, 4), nn.ReLU(), nn.Linear(4, 2))
    model.eval()
    x = f32(np.random.default_rng(9).standard_normal((5, 6)))
    with cortex.no_grad():
        a = model(x)
        b = model(x)
    assert a.grad_fn is None
    assert np.array_equal(a.to_numpy(), b.to_numpy())


def test_dropout_only_active_in_training_mode():
    x = f32(np.ones((50, 50)))
    drop = nn.Dropout(0.5)
    drop.train()
    train_out = drop(x).to_numpy()
    assert not np.array_equal(train_out, x.to_numpy())
    drop.eval()
    assert np.array_equal(drop(x).to_numpy(), x.to_numpy())
