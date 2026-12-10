"""End-to-end training tests on small synthetic data."""

import numpy as np

import cortex
from cortex import _C as C, nn, optim
from cortex.utils import accuracy, confusion_matrix


def make_classification(samples=256, classes=3, features=6):
    rng = np.random.default_rng(5)
    centres = rng.standard_normal((classes, features)) * 2.0
    labels = rng.integers(0, classes, size=samples)
    data = centres[labels] + rng.standard_normal((samples, features)) * 0.4
    return cortex.from_numpy(data.astype(np.float32)), cortex.from_numpy(labels.astype(np.float32))


def test_mlp_learns_separable_clusters():
    cortex.manual_seed(1)
    x, y = make_classification()
    model = nn.Sequential(nn.Linear(6, 16), nn.ReLU(), nn.Linear(16, 3))
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(120):
        loss = loss_fn(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    logits = model(x)
    assert accuracy(logits, y) > 0.9
    matrix = confusion_matrix(logits, y, 3)
    assert matrix.shape == (3, 3)
    assert matrix.sum() == 256


def test_conv_net_trains_on_synthetic_images():
    cortex.manual_seed(2)
    rng = np.random.default_rng(2)
    images = np.zeros((64, 1, 8, 8), dtype=np.float32)
    labels = rng.integers(0, 2, size=64)
    images[np.arange(64), 0, :, :] = 0.1
    images[labels == 1, 0, 2:6, 2:6] = 0.9
    x = cortex.from_numpy(images)
    y = cortex.from_numpy(labels.astype(np.float32))
    model = nn.Sequential(nn.Conv2d(1, 4, 3, 1, 1), nn.ReLU(), nn.Flatten(), nn.Linear(4 * 8 * 8, 2))
    optimizer = optim.SGD(model.parameters(), lr=0.05)
    loss_fn = nn.CrossEntropyLoss()
    first = None
    for step in range(30):
        loss = loss_fn(model(x), y)
        if first is None:
            first = loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < first * 0.5
    assert accuracy(model(x), y) > 0.85


def test_transformer_can_overfit_a_sequence():
    cortex.manual_seed(3)
    tokens = np.array([[1, 2, 3, 4, 1, 2, 3, 4]] * 4, dtype=np.float32)
    targets = np.array([[2, 3, 4, 1, 2, 3, 4, 1]] * 4, dtype=np.float32)
    vocab = 6
    model = nn.Sequential(nn.Embedding(vocab, 16), nn.Linear(16, vocab))
    optimizer = optim.Adam(model.parameters(), lr=0.02)
    loss_fn = nn.CrossEntropyLoss()
    x = cortex.from_numpy(tokens)
    y = cortex.from_numpy(targets)
    for _ in range(80):
        logits = model(x)
        loss = loss_fn(logits.reshape([32, vocab]), y.reshape([-1]))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.05


def test_training_loop_does_not_leak_tensors():
    cortex.manual_seed(4)
    x = C.from_numpy(np.random.default_rng(4).standard_normal((16, 32)).astype(np.float32))
    y = C.from_numpy(np.random.default_rng(5).integers(0, 4, 16).astype(np.float32))
    model = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 4))
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(5):
        loss = loss_fn(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    baseline = C.memory_stats()["allocated_bytes"]
    for _ in range(60):
        loss = loss_fn(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    growth = C.memory_stats()["allocated_bytes"] - baseline
    assert growth < 512 * 1024, f"tensor memory grew by {growth} bytes over 60 steps"


def test_gradient_descent_handles_zero_grad_reuse():
    x = C.ones([2, 2])
    w = C.ones([2, 2], requires_grad=True)
    loss = C.sum(C.matmul(w, x))
    loss.backward()
    first = w.grad.to_numpy().copy()
    w.zero_grad()
    loss2 = C.sum(C.matmul(w, x))
    loss2.backward()
    assert np.allclose(first, w.grad.to_numpy())
