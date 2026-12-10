import numpy as np
import pytest

import cortex
from cortex import _C as C


def test_shape_strides_and_numel():
    t = C.zeros([2, 3, 4])
    assert t.shape == [2, 3, 4]
    assert t.strides == [12, 4, 1]
    assert t.numel == 24
    assert t.is_contiguous
    assert t.dtype == "float32"


def test_from_numpy_roundtrip(rng):
    data = rng.standard_normal((3, 5)).astype(np.float32)
    t = cortex.from_numpy(data)
    assert np.allclose(t.to_numpy(), data)
    assert t.to_numpy().dtype == np.float32


def test_broadcast_add_matches_numpy():
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    b = np.array([10.0, 20.0, 30.0], dtype=np.float32)
    result = (cortex.from_numpy(a) + cortex.from_numpy(b)).to_numpy()
    assert np.allclose(result, a + b)


def test_broadcast_rejects_incompatible_shapes():
    with pytest.raises((ValueError, RuntimeError)):
        C.add(C.zeros([2, 3]), C.zeros([4]))


def test_matmul_matches_numpy(rng):
    a = rng.standard_normal((7, 5)).astype(np.float32)
    b = rng.standard_normal((5, 3)).astype(np.float32)
    out = C.matmul(cortex.from_numpy(a), cortex.from_numpy(b)).to_numpy()
    assert np.allclose(out, a @ b, rtol=1e-5, atol=1e-5)


def test_transpose_is_a_view_not_a_copy():
    t = C.arange(6).reshape([2, 3])
    transposed = t.transpose(0, 1)
    assert transposed.shape == [3, 2]
    assert transposed.is_view
    assert transposed.storage_bytes == t.storage_bytes
    assert np.allclose(transposed.to_numpy(), t.to_numpy().T)


def test_slice_view_values():
    t = cortex.from_numpy(np.arange(12, dtype=np.float32).reshape(3, 4))
    assert np.allclose(t.slice(1, 3).to_numpy(), t.to_numpy()[1:3])
    assert np.allclose(t.narrow(1, 1, 2).to_numpy(), t.to_numpy()[:, 1:3])


def test_reshape_validation():
    t = C.zeros([2, 3])
    assert t.reshape([3, 2]).shape == [3, 2]
    assert t.reshape([-1]).shape == [6]
    with pytest.raises((ValueError, RuntimeError)):
        t.reshape([4, 2])


def test_squeeze_and_unsqueeze():
    t = C.zeros([1, 3, 1])
    assert t.squeeze(0).shape == [3, 1]
    assert t.squeeze(-1).shape == [1, 3]
    assert t.unsqueeze(0).shape == [1, 1, 3, 1]


def test_reductions_match_numpy(rng):
    data = rng.standard_normal((4, 6)).astype(np.float32)
    t = cortex.from_numpy(data)
    assert np.isclose(C.sum(t).item(), float(data.sum()), rtol=1e-4)
    assert np.allclose(C.sum(t, 0).to_numpy(), data.sum(axis=0), rtol=1e-4)
    assert np.allclose(C.mean(t, 1).to_numpy(), data.mean(axis=1), rtol=1e-5)
    assert np.allclose(C.variance(t, 1).to_numpy(), data.var(axis=1), rtol=1e-4)


def test_softmax_normalises_rows():
    logits = cortex.from_numpy(np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]], dtype=np.float32))
    probs = C.softmax(logits, -1).to_numpy()
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    assert np.all(probs >= 0.0)


def test_index_select_and_embedding():
    t = cortex.from_numpy(np.arange(20, dtype=np.float32).reshape(5, 4))
    picked = t.index_select([3, 0, 3]).to_numpy()
    assert np.allclose(picked, t.to_numpy()[[3, 0, 3]])
    weight = C.zeros([6, 2])
    out = C.embedding(weight, [1, 4])
    assert out.shape == [2, 2]


def test_memory_reporting():
    before = C.memory_stats()["allocated_bytes"]
    big = C.zeros([256, 256])
    during = C.memory_stats()["allocated_bytes"]
    assert during >= before + 256 * 256 * 4
    assert big.storage_bytes == 256 * 256 * 4
    del big
    after = C.memory_stats()["allocated_bytes"]
    assert after <= during
