"""Handwritten digit recognition with a two-layer perceptron.

The first run downloads MNIST (~11 MB) into ``data/``. The subset below keeps a
full epoch near ten seconds on the reference laptop.

Run:  python examples/mnist_mlp.py [--train 6000] [--test 1000] [--epochs 4]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import cortex  # noqa: E402
from cortex import nn, optim  # noqa: E402
from cortex.utils import DataLoader, TensorDataset, accuracy, load_mnist  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=6000)
    parser.add_argument("--test", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    cortex.manual_seed(0)
    train_x, train_y = load_mnist(limit=args.train)
    test_x, test_y = load_mnist(train=False, limit=args.test)
    train_flat = train_x.reshape([train_x.size(0), 784])
    test_flat = test_x.reshape([test_x.size(0), 784])

    model = nn.Sequential(nn.Linear(784, 128), nn.Linear(128, 10))
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(train_flat, train_y), batch_size=args.batch, shuffle=True)

    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        running = 0.0
        batches = 0
        for batch_x, batch_y in loader:
            logits = model[1](cortex.relu(model[0](batch_x)))
            loss = loss_fn(logits, batch_y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += loss.item()
            batches += 1
        test_logits = model[1](cortex.relu(model[0](test_flat)))
        test_accuracy = accuracy(test_logits, test_y)
        epoch_loss = running / max(1, batches)
        history.append({"epoch": epoch, "loss": epoch_loss, "test_accuracy": test_accuracy})
        print(
            f"epoch {epoch}  train loss {epoch_loss:.4f}  test accuracy {test_accuracy:.3f}  "
            f"({time.perf_counter() - started:.1f}s)"
        )

    out = Path("runs")
    out.mkdir(exist_ok=True)
    from cortex.utils import save_model

    save_model(
        model,
        out / "mnist_mlp.cortex",
        {
            "dataset": "mnist",
            "train_samples": args.train,
            "epochs": args.epochs,
            "params": model.parameter_count(),
            "test_accuracy": history[-1]["test_accuracy"],
            "history": history,
        },
    )
    (out / "mnist_mlp.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"\nfinal test accuracy {history[-1]['test_accuracy']:.3f} in {time.perf_counter() - started:.1f}s")
    print("saved runs/mnist_mlp.cortex")


if __name__ == "__main__":
    main()
