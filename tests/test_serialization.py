import json

import numpy as np
import pytest

import cortex
from cortex import _C as C, nn
from cortex.utils.serialization import load, save, save_model


def test_round_trip_preserves_values(tmp_path):
    model = nn.Sequential(nn.Linear(4, 3), nn.Linear(3, 2))
    path = tmp_path / "model.cortex"
    save_model(model, path, {"note": "unit test"})
    state, metadata = load(path)
    assert metadata["model_class"] == "Sequential"
    assert metadata["note"] == "unit test"
    for name, tensor in model.state_dict().items():
        assert np.allclose(state[name].to_numpy(), tensor.to_numpy())


def test_loading_restores_a_model(tmp_path):
    cortex.manual_seed(9)
    a = nn.Sequential(nn.Linear(5, 3), nn.Linear(3, 2))
    path = tmp_path / "weights.cortex"
    save_model(a, path)
    b = nn.Sequential(nn.Linear(5, 3), nn.Linear(3, 2))
    state, _ = load(path)
    b.load_state_dict(state)
    probe = C.from_numpy(np.random.default_rng(0).standard_normal((2, 5)).astype(np.float32))
    assert np.allclose(a(probe).to_numpy(), b(probe).to_numpy())


def test_corruption_is_detected(tmp_path):
    path = tmp_path / "broken.cortex"
    save({"w": C.ones([2, 2])}, path)
    data = bytearray(path.read_bytes())
    data[-1] ^= 0xFF
    path.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="corrupt"):
        load(path)


def test_bad_magic_is_rejected(tmp_path):
    path = tmp_path / "nope.bin"
    path.write_bytes(b"NOTCORTEX" + b"\x00" * 16)
    with pytest.raises(ValueError, match="CORTEX state file"):
        load(path)


def test_header_is_valid_json(tmp_path):
    path = tmp_path / "check.cortex"
    save({"w": C.zeros([3])}, path)
    raw = path.read_bytes()
    assert raw[:8] == b"CORTEXST"
    header_len = int.from_bytes(raw[8:12], "little")
    header = json.loads(raw[12 : 12 + header_len])
    assert header["format"] == "cortex-state"
    assert header["tensors"][0]["shape"] == [3]
    assert len(header["sha256"]) == 64
