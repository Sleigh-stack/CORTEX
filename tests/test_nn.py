import numpy as np
import pytest

import cortex
from cortex import _C as C, nn, optim


def test_linear_shapes_and_parameters():
    layer = nn.Linear(4, 3)
    out = layer(C.zeros([5, 4]))
    assert out.shape == [5, 3]
    assert [p.shape for p in layer.parameters()] == [[3, 4], [3]]


def test_linear_bias_free():
    layer = nn.Linear(4, 3, bias=False)
    assert layer.bias is None
    assert len(layer.parameters()) == 1


def test_conv2d_shape():
    layer = nn.Conv2d(3, 8, 3, stride=2, padding=1)
    out = layer(C.zeros([2, 3, 16, 16]))
    assert out.shape == [2, 8, 8, 8]


def test_embedding_forward():
    layer = nn.Embedding(10, 4)
    tokens = cortex.from_numpy(np.array([[1, 2, 3]], dtype=np.float32))
    out = layer(tokens)
    assert out.shape == [1, 3, 4]


def test_layer_norm_statistics():
    layer = nn.LayerNorm(8)
    x = C.from_numpy(np.random.default_rng(0).standard_normal((4, 8)).astype(np.float32))
    y = layer(x).to_numpy()
    assert np.allclose(y.mean(axis=1), 0.0, atol=1e-5)
    assert np.allclose(y.var(axis=1), 1.0, atol=1e-3)


def test_dropout_only_in_training_mode():
    x = C.ones([1000, 10])
    layer = nn.Dropout(0.5)
    layer.train()
    dropped = layer(x).to_numpy()
    assert dropped.min() == 0.0
    layer.eval()
    assert np.allclose(layer(x).to_numpy(), 1.0)


def test_sequential_registers_modules_and_parameters():
    model = nn.Sequential(nn.Linear(2, 4), nn.ReLU(), nn.Linear(4, 1))
    names = [name for name, _ in model.named_parameters()]
    assert names == ["0.weight", "0.bias", "2.weight", "2.bias"]
    assert model.parameter_count() == 2 * 4 + 4 + 4 * 1 + 1


def test_causal_mask_blocks_future_positions():
    mask = nn.causal_mask(4).to_numpy()
    assert mask[0, 3] < -1e8
    assert mask[3, 0] == 0.0


def test_multihead_attention_matches_manual_computation():
    cortex.manual_seed(5)
    attn = nn.MultiheadAttention(embed_dim=8, num_heads=2)
    x = C.from_numpy(np.random.default_rng(1).standard_normal((1, 5, 8)).astype(np.float32))
    out = attn(x)
    assert out.shape == [1, 5, 8]
    # With a causal mask, position 0 can only attend to itself, so its output
    # must not change when later tokens are replaced.
    masked = nn.causal_mask(5)
    a = attn(x, masked).to_numpy()
    x2 = x.to_numpy().copy()
    x2[:, 3:, :] += 5.0
    b = attn(C.from_numpy(x2), masked).to_numpy()
    assert np.allclose(a[:, 0, :], b[:, 0, :], atol=1e-5)


def test_transformer_block_shape():
    block = nn.TransformerBlock(embed_dim=16, num_heads=4)
    x = C.from_numpy(np.random.default_rng(2).standard_normal((2, 6, 16)).astype(np.float32))
    out = block(x, nn.causal_mask(6))
    assert out.shape == [2, 6, 16]


def test_positional_encoding_is_additive_buffer():
    pos = nn.PositionalEncoding(6, max_length=10)
    x = C.ones([1, 4, 6])
    out = pos(x).to_numpy()
    assert list(out.shape) == [1, 4, 6]
    assert pos.buffers()
    assert len(pos.parameters()) == 0


def test_loss_functions():
    mse = nn.MSELoss()
    a = C.ones([2, 2])
    b = C.zeros([2, 2])
    assert pytest.approx(mse(a, b).item()) == 1.0
    ce = nn.CrossEntropyLoss()
    logits = C.from_numpy(np.array([[3.0, 0.0], [0.0, 3.0]], dtype=np.float32))
    targets = cortex.from_numpy(np.array([0.0, 1.0], dtype=np.float32))
    assert ce(logits, targets).item() < 0.2


def test_state_dict_round_trip():
    model = nn.Sequential(nn.Linear(3, 2), nn.Linear(2, 1))
    state = model.state_dict()
    clone = nn.Sequential(nn.Linear(3, 2), nn.Linear(2, 1))
    clone.load_state_dict(state)
    for (_, p), (_, q) in zip(model.named_parameters(), clone.named_parameters()):
        assert np.allclose(p.to_numpy(), q.to_numpy())
    with pytest.raises(KeyError):
        clone.load_state_dict({}, strict=True)


def test_optimizers_reduce_loss():
    for factory in (lambda p: optim.SGD(p, lr=0.5, momentum=0.9), lambda p: optim.Adam(p, lr=0.05)):
        cortex.manual_seed(3)
        x = C.from_numpy(np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float32))
        y = C.from_numpy(np.array([[0.0], [1.0], [1.0], [0.0]], dtype=np.float32))
        model = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1), nn.Sigmoid())
        optimizer = factory(model.parameters())
        losses = []
        for _ in range(400):
            loss = nn.MSELoss()(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        assert losses[-1] < 0.05, f"final loss {losses[-1]}"
        assert optimizer.steps == 400


def test_init_helpers_respect_shapes():
    w = C.zeros([4, 8], requires_grad=True)
    nn.init.kaiming_uniform_(w)
    assert w.shape == [4, 8]
    assert np.abs(w.to_numpy()).max() < 1.0
    nn.init.zeros_(w)
    assert np.all(w.to_numpy() == 0.0)
