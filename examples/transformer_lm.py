"""A miniature GPT: character-level language modelling on Tiny Shakespeare.

The model is small on purpose (2 layers, 96 dimensions, 128-token windows) so a
CPU laptop can train it in minutes. It uses the CORTEX transformer block, which
is built from the engine's own matmul, softmax and layer-norm kernels.

Run:  python examples/transformer_lm.py [--steps 600]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import cortex  # noqa: E402
from cortex import nn, optim  # noqa: E402
from cortex.utils import load_text, save_model  # noqa: E402


class CharGPT(nn.Module):
    def __init__(self, vocab_size: int, dim: int, heads: int, layers: int, block: int) -> None:
        super().__init__()
        self.block = block
        self.token = nn.Embedding(vocab_size, dim)
        self.position = nn.PositionalEncoding(dim, block + 8)
        self.blocks = [nn.TransformerBlock(dim, heads, mlp_ratio=4.0) for _ in range(layers)]
        for index, layer in enumerate(self.blocks):
            self.register_module(f"block{index}", layer)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size)
        self.mask = nn.causal_mask(block + 8)

    def forward(self, tokens):
        length = tokens.size(1)
        hidden = self.position(self.token(tokens))
        mask = self.mask.narrow(0, 0, length).narrow(1, 0, length)
        for layer in self.blocks:
            hidden = layer(hidden, mask)
        return self.head(self.norm(hidden))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--block", type=int, default=64)
    parser.add_argument("--dim", type=int, default=96)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-3)
    args = parser.parse_args()

    cortex.manual_seed(3)
    text = load_text(limit=400_000)
    chars = sorted(set(text))
    vocab = len(chars)
    stoi = {c: i for i, c in enumerate(chars)}
    encoded = np.array([stoi[c] for c in text], dtype=np.int32)

    windows = np.lib.stride_tricks.sliding_window_view(encoded, args.block + 1)
    inputs = windows[:, :-1].astype(np.float32)
    targets = windows[:, 1:].astype(np.float32)
    rng = np.random.default_rng(3)

    model = CharGPT(vocab, args.dim, args.heads, args.layers, args.block)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    loss_fn = nn.CrossEntropyLoss()
    print(
        f"vocab {vocab}, block {args.block}, dim {args.dim}, layers {args.layers}, "
        f"{model.parameter_count():,} parameters"
    )

    history = []
    started = time.perf_counter()
    for step in range(1, args.steps + 1):
        take = rng.integers(0, len(inputs) - 1, size=args.batch)
        batch_x = cortex.from_numpy(inputs[take])
        batch_y = cortex.from_numpy(targets[take])
        logits = model(batch_x)
        loss = loss_fn(logits.reshape([args.batch * args.block, vocab]), batch_y.reshape([-1]))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 25 == 0 or step == 1:
            elapsed = time.perf_counter() - started
            history.append({"step": step, "loss": loss.item()})
            print(f"step {step:4d}  loss {loss.item():.4f}  ({elapsed:.1f}s, {step / elapsed:.2f} steps/s)")

    # Greedy decoding keeps the demo deterministic.
    context = inputs[0][:16].astype(np.float32).reshape(1, -1)
    generated = []
    for _ in range(120):
        logits = model(cortex.from_numpy(context))
        last = logits.narrow(1, logits.size(1) - 1, 1).reshape([1, vocab])
        next_id = int(np.argmax(last.to_numpy().reshape(-1)))
        generated.append(chars[next_id])
        context = np.concatenate([context.reshape(-1), [next_id]]).astype(np.float32)[-args.block:].reshape(1, -1)

    sample = "".join(generated)
    print("\n--- sample ---\n" + sample + "\n--------------")

    out = Path("runs")
    out.mkdir(exist_ok=True)
    save_model(
        model,
        out / "charlm.cortex",
        {
            "dataset": "tinyshakespeare",
            "vocab": vocab,
            "block": args.block,
            "dim": args.dim,
            "layers": args.layers,
            "steps": args.steps,
            "final_loss": history[-1]["loss"],
            "sample": sample,
            "history": history,
        },
    )
    (out / "charlm.json").write_text(json.dumps({"history": history, "sample": sample}, indent=2), encoding="utf-8")
    print("saved runs/charlm.cortex")


if __name__ == "__main__":
    main()
