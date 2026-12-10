"""XOR: the smallest test that a network can express a non-linear function.

Run:  python examples/xor.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import cortex  # noqa: E402
from cortex import nn, optim  # noqa: E402

INPUTS = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float32)
TARGETS = np.array([[0.0], [1.0], [1.0], [0.0]], dtype=np.float32)


def main(steps: int = 800) -> None:
    cortex.manual_seed(7)
    x = cortex.from_numpy(INPUTS)
    y = cortex.from_numpy(TARGETS)

    model = nn.Sequential(nn.Linear(2, 8), nn.Linear(8, 1))
    optimizer = optim.Adam(model.parameters(), lr=0.05)
    loss_fn = nn.MSELoss()

    started = time.perf_counter()
    for step in range(steps):
        hidden = cortex.tanh(model[0](x))
        prediction = cortex.sigmoid(model[1](hidden))
        loss = loss_fn(prediction, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 100 == 0 or step == steps - 1:
            print(f"step {step:4d}  loss {loss.item():.6f}")

    elapsed = time.perf_counter() - started
    print(f"\n{model.parameter_count()} parameters trained in {elapsed * 1000:.0f} ms\n")
    print("  a  b   target   prediction")
    for (a, b), target, pred in zip(INPUTS, TARGETS, prediction.to_numpy().reshape(-1)):
        print(f"  {int(a)}  {int(b)}     {int(target[0])}        {pred:.4f}")
    assert loss.item() < 0.01, "XOR did not converge"
    print("\nXOR learned with the native engine only.")


if __name__ == "__main__":
    main()
