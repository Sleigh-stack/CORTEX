"""Convolutional digit classifier: conv -> stride-2 conv -> dense.

Run:  python examples/mnist_cnn.py [--train 3000] [--test 1000] [--epochs 3]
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
from cortex.utils import DataLoader, TensorDataset, accuracy, load_mnist, save_model  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=3000)
    parser.add_argument("--test", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    args = parser.parse_args()

    cortex.manual_seed(2)
    train_x, train_y = load_mnist(limit=args.train)
    test_x, test_y = load_mnist(train=False, limit=args.test)

    # 28x28 -> conv 3x3 (8 maps) -> conv 3x3 stride 2 (16 maps, 14x14) -> 3136 -> 10
    model = nn.Sequential(
        nn.Conv2d(1, 8, kernel_size=3, stride=1, padding=1),
        nn.ReLU(),
        nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(16 * 14 * 14, 10),
    )
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(train_x, train_y), batch_size=args.batch, shuffle=True)

    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        running = 0.0
        batches = 0
        for batch_x, batch_y in loader:
            logits = model(batch_x)
            loss = loss_fn(logits, batch_y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += loss.item()
            batches += 1
        test_logits = model(test_x)
        test_accuracy = accuracy(test_logits, test_y)
        epoch_loss = running / max(1, batches)
        history.append({"epoch": epoch, "loss": epoch_loss, "test_accuracy": test_accuracy})
        print(
            f"epoch {epoch}  train loss {epoch_loss:.4f}  test accuracy {test_accuracy:.3f}  "
            f"({time.perf_counter() - started:.1f}s)"
        )

    out = Path("runs")
    out.mkdir(exist_ok=True)
    save_model(
        model,
        out / "mnist_cnn.cortex",
        {
            "dataset": "mnist",
            "train_samples": args.train,
            "epochs": args.epochs,
            "params": model.parameter_count(),
            "test_accuracy": history[-1]["test_accuracy"],
            "history": history,
        },
    )
    (out / "mnist_cnn.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"\nfinal test accuracy {history[-1]['test_accuracy']:.3f}")
    print("saved runs/mnist_cnn.cortex")


if __name__ == "__main__":
    main()
