"""Linear regression: fitting y = 3x - 2 from noisy samples.

Run:  python examples/linear_regression.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import cortex  # noqa: E402
from cortex import nn, optim  # noqa: E402

TRUE_WEIGHT = 3.0
TRUE_BIAS = -2.0


def main(samples: int = 256, epochs: int = 200) -> None:
    cortex.manual_seed(11)
    rng = np.random.default_rng(11)
    x = rng.uniform(-2.0, 2.0, size=(samples, 1)).astype(np.float32)
    y = (TRUE_WEIGHT * x + TRUE_BIAS + rng.normal(0.0, 0.15, size=(samples, 1))).astype(np.float32)

    features = cortex.from_numpy(x)
    targets = cortex.from_numpy(y)

    model = nn.Linear(1, 1)
    optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    loss_fn = nn.MSELoss()

    for epoch in range(epochs):
        prediction = model(features)
        loss = loss_fn(prediction, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if epoch % 50 == 0:
            print(f"epoch {epoch:3d}  mse {loss.item():.5f}")

    weight = float(model.weight.to_numpy().reshape(-1)[0])
    bias = float(model.bias.to_numpy().reshape(-1)[0])
    print(f"\ntrue     y = {TRUE_WEIGHT:+.3f} x {TRUE_BIAS:+.3f}")
    print(f"learned  y = {weight:+.3f} x {bias:+.3f}")
    print(f"weight error {abs(weight - TRUE_WEIGHT):.3f}, bias error {abs(bias - TRUE_BIAS):.3f}")
    assert abs(weight - TRUE_WEIGHT) < 0.2, "regression did not recover the slope"


if __name__ == "__main__":
    main()
