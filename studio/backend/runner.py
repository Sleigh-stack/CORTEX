"""Training runs for CORTEX Studio.

A run owns a model, an optimizer and a thread that performs real optimisation
steps. Every number the interface shows is measured here.
"""

from __future__ import annotations

import json
import math
import queue
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

import cortex
from cortex import _C as C, nn, optim

from .telemetry import ProcessTelemetry

STUDIO_DIR = Path(__file__).resolve().parents[2] / "runs" / "studio"

FALLBACK_CORPUS = (
    "the engine measures what it computes, and it computes only what it can measure. "
    "a tensor is a shape, a stride and a buffer. a gradient is a claim that a small change "
    "moves the loss. nothing here is a promise; every number comes from arithmetic that "
    "the machine actually performed, and every graph shown is the graph that was built. "
) * 40


def _activation(name: str):
    return {"relu": C.relu, "tanh": C.tanh, "gelu": C.gelu, "sigmoid": C.sigmoid}[name]


def _mlp(input_dim: int, hidden: int, layers: int, output_dim: int, activation: str) -> nn.Module:
    modules: list[nn.Module] = []
    dim = input_dim
    for _ in range(layers):
        modules.append(nn.Linear(dim, hidden))
        modules.append({"relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU, "sigmoid": nn.Sigmoid}[activation]())
        dim = hidden
    modules.append(nn.Linear(dim, output_dim))
    return nn.Sequential(*modules)


class Task:
    """Common interface: produce a batch, compute a loss, measure accuracy."""

    kind = "task"
    name = "task"

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.model: nn.Module = nn.Sequential()
        self.input_shape: List[int] = []

    def sample_batch(self):
        raise NotImplementedError

    def forward_loss(self, batch):
        raise NotImplementedError

    def evaluate(self, batch) -> float:
        raise NotImplementedError

    def describe(self) -> List[Dict[str, Any]]:
        return []

    def activations(self) -> List[Dict[str, Any]]:
        return []

    def sample_text(self) -> str:
        return ""


class XorTask(Task):
    kind = "xor"
    name = "XOR classifier"

    def __init__(self, config):
        super().__init__(config)
        self.x = cortex.from_numpy(
            np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float32)
        )
        self.y = cortex.from_numpy(np.array([0.0, 1.0, 1.0, 0.0], dtype=np.float32))
        self.model = _mlp(2, int(config["hidden"]), int(config["layers"]), 2, config["activation"])

    def sample_batch(self):
        return self.x, self.y

    def forward_loss(self, batch):
        logits = self.model(batch[0])
        return nn.CrossEntropyLoss()(logits, batch[1]), logits

    def evaluate(self, batch):
        logits = self.model(batch[0])
        predictions = np.argmax(logits.to_numpy(), axis=1)
        return float((predictions == batch[1].to_numpy().astype(int)).mean())

    def describe(self):
        return [{"name": f"layer {i}", "op": type(m).__name__, "detail": str(m)} for i, m in enumerate(self.model)]


class DigitsMlpTask(Task):
    kind = "digits-mlp"
    name = "Handwritten digits (MLP)"

    def __init__(self, config):
        super().__init__(config)
        from cortex.utils import load_mnist

        train_x, train_y = load_mnist(limit=6000)
        test_x, test_y = load_mnist(train=False, limit=1000)
        self.train_x = train_x.reshape([train_x.size(0), 784])
        self.train_y = train_y
        self.test_x = test_x.reshape([test_x.size(0), 784])
        self.test_y = test_y
        self.model = _mlp(784, int(config["hidden"]), int(config["layers"]), 10, config["activation"])
        self._rng = np.random.default_rng(int(config.get("seed", 7)))

    def sample_batch(self):
        index = self._rng.integers(0, self.train_x.size(0), int(self.config["batch"]))
        return self.train_x.index_select(index.tolist()), self.train_y.index_select(index.tolist())

    def forward_loss(self, batch):
        logits = self.model(batch[0])
        return nn.CrossEntropyLoss()(logits, batch[1]), logits

    def evaluate(self, batch):
        logits = self.model(batch[0])
        return float((np.argmax(logits.to_numpy(), axis=1) == batch[1].to_numpy().astype(int)).mean())

    def describe(self):
        return [{"name": f"layer {i}", "op": type(m).__name__, "detail": str(m)} for i, m in enumerate(self.model)]

    def activations(self):
        sample = self.train_x.narrow(0, 0, 8)
        maps = []
        h = sample
        for index, module in enumerate(self.model.children()):
            h = module(h)
            if index < 4:
                values = h.to_numpy()
                maps.append(
                    {
                        "name": f"layer {index} ({type(module).__name__}) output",
                        "shape": list(values.shape),
                        "sample": values[:4].reshape(4, -1)[:, :128].tolist(),
                        "histogram": np.histogram(values, bins=24)[0].tolist(),
                    }
                )
        return maps


class DigitsCnnTask(Task):
    kind = "digits-cnn"
    name = "Convolutional digits"

    def __init__(self, config):
        super().__init__(config)
        from cortex.utils import load_mnist

        width = int(config["hidden"])
        train_x, train_y = load_mnist(limit=4000)
        test_x, test_y = load_mnist(train=False, limit=600)
        self.train_x, self.train_y = train_x, train_y
        self.test_x, self.test_y = test_x, test_y
        self.model = nn.Sequential(
            nn.Conv2d(1, width, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(width, width * 2, 3, 2, 1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(width * 2 * 14 * 14, 10),
        )
        self._rng = np.random.default_rng(int(config.get("seed", 7)))

    def sample_batch(self):
        index = self._rng.integers(0, self.train_x.size(0), int(self.config["batch"]))
        return self.train_x.index_select(index.tolist()), self.train_y.index_select(index.tolist())

    def forward_loss(self, batch):
        logits = self.model(batch[0])
        return nn.CrossEntropyLoss()(logits, batch[1]), logits

    def evaluate(self, batch):
        logits = self.model(batch[0])
        return float((np.argmax(logits.to_numpy(), axis=1) == batch[1].to_numpy().astype(int)).mean())

    def describe(self):
        return [{"name": f"layer {i}", "op": type(m).__name__, "detail": str(m)} for i, m in enumerate(self.model)]

    def activations(self):
        sample = self.train_x.narrow(0, 0, 6)
        conv1 = C.relu(self.model[0](sample))
        conv2 = C.relu(self.model[1](conv1))
        maps = []
        for name, tensor in (("conv 1 features", conv1), ("conv 2 features", conv2)):
            values = tensor.to_numpy()
            maps.append(
                {
                    "name": name,
                    "shape": list(values.shape),
                    "image": values[0, :4].mean(axis=0).tolist(),
                    "histogram": np.histogram(values, bins=24)[0].tolist(),
                    "mean": float(values.mean()),
                    "std": float(values.std()),
                }
            )
        return maps


class CharGptTask(Task):
    kind = "char-gpt"
    name = "Character transformer"

    def __init__(self, config):
        super().__init__(config)
        text = self._load_corpus()
        self.chars = sorted(set(text))
        self.vocab = len(self.chars)
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for c, i in self.stoi.items()}
        encoded = np.array([self.stoi[c] for c in text], dtype=np.int32)
        self.block = int(config.get("block", 32))
        windows = np.lib.stride_tricks.sliding_window_view(encoded, self.block + 1)
        self.inputs = windows[:, :-1].astype(np.float32)
        self.targets = windows[:, 1:].astype(np.float32)
        self._rng = np.random.default_rng(int(config.get("seed", 7)))

        dim = int(config["hidden"])
        heads = int(config.get("heads", 4))
        layers = int(config["layers"])
        self.token = nn.Embedding(self.vocab, dim)
        self.position = nn.PositionalEncoding(dim, self.block + 8)
        self.blocks = [nn.TransformerBlock(dim, heads) for _ in range(layers)]
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, self.vocab)
        self.mask = nn.causal_mask(self.block + 8)
        model = nn.Module()
        model.register_module("token", self.token)
        model.register_module("position", self.position)
        for index, block in enumerate(self.blocks):
            model.register_module(f"block{index}", block)
        model.register_module("norm", self.norm)
        model.register_module("head", self.head)
        model.register_buffer("mask", self.mask)
        self.model = model

    def _load_corpus(self) -> str:
        try:
            from cortex.utils import load_text

            return load_text(limit=60_000)
        except Exception:
            return FALLBACK_CORPUS

    def sample_batch(self):
        index = self._rng.integers(0, len(self.inputs), int(self.config["batch"]))
        return cortex.from_numpy(self.inputs[index]), cortex.from_numpy(self.targets[index])

    def forward_loss(self, batch):
        x, y = batch
        length = x.size(1)
        hidden = self.position(self.token(x))
        mask = self.mask.narrow(0, 0, length).narrow(1, 0, length)
        for block in self.blocks:
            hidden = block(hidden, mask)
        logits = self.head(self.norm(hidden))
        rows = x.size(0) * length
        loss = nn.CrossEntropyLoss()(logits.reshape([rows, self.vocab]), y.reshape([rows]))
        return loss, logits

    def evaluate(self, batch):
        _, logits = self.forward_loss(batch)
        x, y = batch
        predictions = np.argmax(logits.to_numpy(), axis=-1)
        return float((predictions == y.to_numpy()).mean())

    def describe(self):
        return [
            {"name": "token embedding", "op": "Embedding", "detail": f"{self.vocab} -> {self.token.embedding_dim}"},
            {"name": "positional", "op": "PositionalEncoding", "detail": f"max {self.block + 8}"},
            *[
                {"name": f"transformer block {i}", "op": "TransformerBlock", "detail": f"dim {self.blocks[0].attn.embed_dim}"}
                for i in range(len(self.blocks))
            ],
            {"name": "norm + head", "op": "LayerNorm + Linear", "detail": f"{self.vocab} tokens"},
        ]

    def activations(self):
        sample, _ = self.sample_batch()
        x = sample.narrow(0, 0, 1)
        hidden = self.position(self.token(x))
        mask = self.mask.narrow(0, 0, x.size(1)).narrow(1, 0, x.size(1))
        maps = [{
            "name": "token + position embedding",
            "shape": list(hidden.shape),
            "image": hidden.to_numpy()[0].T[:, :64].tolist(),
            "histogram": np.histogram(hidden.to_numpy(), bins=24)[0].tolist(),
        }]
        for index, block in enumerate(self.blocks):
            hidden = block(hidden, mask)
            maps.append({
                "name": f"block {index} output",
                "shape": list(hidden.shape),
                "image": hidden.to_numpy()[0].T[:, :64].tolist(),
                "histogram": np.histogram(hidden.to_numpy(), bins=24)[0].tolist(),
            })
        return maps

    def sample_text(self, length: int = 160) -> str:
        context = self.inputs[0][:16].astype(np.float32).reshape(1, -1)
        out = []
        for _ in range(length):
            hidden = self.position(self.token(cortex.from_numpy(context)))
            mask = self.mask.narrow(0, 0, context.shape[1]).narrow(1, 0, context.shape[1])
            for block in self.blocks:
                hidden = block(hidden, mask)
            logits = self.head(self.norm(hidden))
            last = logits.narrow(1, logits.size(1) - 1, 1).reshape([1, self.vocab])
            probs = C.softmax(last, -1).to_numpy().reshape(-1).astype(np.float64)
            probs = np.clip(probs, 1e-8, None)
            probs /= probs.sum()
            next_id = int(np.random.default_rng(len(out)).choice(self.vocab, p=probs))
            out.append(self.itos[next_id])
            context = np.concatenate([context.reshape(-1), [next_id]]).astype(np.float32)[-self.block:].reshape(1, -1)
        return "".join(out)


TASKS = {
    "xor": XorTask,
    "digits-mlp": DigitsMlpTask,
    "digits-cnn": DigitsCnnTask,
    "char-gpt": CharGptTask,
}


def build_optimizer(name: str, params, lr: float):
    if name == "sgd":
        return optim.SGD(params, lr=lr, momentum=0.9)
    if name == "adamw":
        return optim.AdamW(params, lr=lr, weight_decay=0.01)
    return optim.Adam(params, lr=lr)


class Run:
    def __init__(self, config: Dict[str, Any]) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.config = config
        self.task: Task | None = None
        self.optimizer = None
        self.status = "queued"
        self.error: str | None = None
        self.started_at = time.time()
        self.finished_at: float | None = None
        self.history: list[dict] = []
        self.telemetry = ProcessTelemetry()
        self.latest_telemetry: dict = {}
        self.loss: float | None = None
        self.accuracy: float | None = None
        self.grad_norm: float | None = None
        self.step = 0
        self.graph: dict = {"nodes": [], "edges": []}
        self.sample = ""
        self._subscribers: list[queue.Queue] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._last_loss = None
        self._model_path = STUDIO_DIR / f"{self.id}.cortex"

    # -- lifecycle --------------------------------------------------------
    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name=f"cortex-run-{self.id}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def subscribe(self) -> queue.Queue:
        channel: queue.Queue = queue.Queue()
        self._subscribers.append(channel)
        return channel

    def unsubscribe(self, channel: queue.Queue) -> None:
        if channel in self._subscribers:
            self._subscribers.remove(channel)

    def _publish(self, event: dict) -> None:
        for channel in list(self._subscribers):
            try:
                channel.put_nowait(event)
            except queue.Full:
                pass

    # -- training ---------------------------------------------------------
    def _loop(self) -> None:
        try:
            cortex.manual_seed(int(self.config.get("seed", 7)))
            self.status = "preparing"
            self._publish({"type": "status", "status": "preparing"})
            self.task = TASKS[self.config["preset"]](self.config)
            params = self.task.model.parameters()
            self.optimizer = build_optimizer(self.config.get("optimizer", "adam"), params, float(self.config["lr"]))
            self.status = "training"
            self._publish({"type": "status", "status": "training"})
            started = time.perf_counter()
            eval_batch = self.task.sample_batch()
            for step in range(int(self.config["steps"])):
                if self._stop.is_set():
                    break
                batch = self.task.sample_batch()
                loss, logits = self.task.forward_loss(batch)
                self.optimizer.zero_grad()
                loss.backward()
                if step % 10 == 0:
                    self.graph = C.autograd_graph(logits)
                self.grad_norm = float(sum(float(np.abs(p.grad.to_numpy()).sum()) for p in params if p.grad is not None))
                self.optimizer.step()
                self.step = step + 1
                self.loss = loss.item()
                if step % 5 == 0 or step == int(self.config["steps"]) - 1:
                    self.accuracy = self.task.evaluate(eval_batch)
                event = {
                    "type": "step",
                    "step": self.step,
                    "loss": round(self.loss, 6),
                    "accuracy": None if self.accuracy is None else round(self.accuracy, 4),
                    "grad_norm": round(self.grad_norm, 4),
                    "lr": float(self.config["lr"]),
                    "elapsed": round(time.perf_counter() - started, 2),
                }
                if step % 10 == 0:
                    self.latest_telemetry = self.telemetry.sample()
                    event.update({k: self.latest_telemetry[k] for k in ("cpu_percent", "rss_mb", "tensor_bytes")})
                self.history.append(event)
                if len(self.history) > 4000:
                    self.history = self.history[-2000:]
                self._publish(event)
                if step % 40 == 0:
                    time.sleep(0.001)
            self.status = "stopped" if self._stop.is_set() else "complete"
            if self.task.kind == "char-gpt":
                self.sample = self.task.sample_text()
            self.finished_at = time.time()
            self._save()
        except Exception as error:  # surfaced to the UI instead of hanging
            self.status = "failed"
            self.error = f"{type(error).__name__}: {error}"
            self._publish({"type": "error", "message": self.error})
        finally:
            self.finished_at = time.time()
            self._publish({"type": "status", "status": self.status})
            if self.status in {"complete", "stopped"} and self.task is not None:
                try:
                    from cortex.utils import save_model

                    save_model(
                        self.task.model,
                        self._model_path,
                        {
                            "preset": self.task.kind,
                            "config": self.config,
                            "steps": self.step,
                            "loss": self.loss,
                            "accuracy": self.accuracy,
                        },
                    )
                except Exception:
                    pass

    def _save(self) -> None:
        STUDIO_DIR.mkdir(parents=True, exist_ok=True)
        summary = {
            "id": self.id,
            "preset": self.config["preset"],
            "config": self.config,
            "status": self.status,
            "steps": self.step,
            "loss": self.loss,
            "accuracy": self.accuracy,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration": round((self.finished_at or time.time()) - self.started_at, 2),
            "history": self.history[:: max(1, len(self.history) // 200)],
            "parameters": self.task.model.parameter_count() if self.task else 0,
        }
        (STUDIO_DIR / f"{self.id}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # -- inspection -------------------------------------------------------
    def tensor_table(self) -> list[dict]:
        if self.task is None:
            return []
        rows = []
        for name, tensor in self.task.model.state_dict().items():
            values = tensor.to_numpy().astype(np.float64)
            grad = None
            for pname, param in self.task.model.named_parameters():
                if pname == name and param.grad is not None:
                    grad = param.grad.to_numpy().astype(np.float64)
            rows.append(
                {
                    "name": name,
                    "shape": list(tensor.shape),
                    "elements": int(values.size),
                    "mean": round(float(values.mean()), 6),
                    "std": round(float(values.std()), 6),
                    "min": round(float(values.min()), 6),
                    "max": round(float(values.max()), 6),
                    "grad_norm": None if grad is None else round(float(np.sqrt((grad ** 2).sum())), 6),
                    "histogram": np.histogram(values, bins=24)[0].tolist(),
                    "grad_histogram": (
                        np.histogram(grad, bins=24, range=(-abs(grad).max() - 1e-9, abs(grad).max() + 1e-9))[0].tolist()
                        if grad is not None and grad.size and abs(grad).max() > 0
                        else None
                    ),
                }
            )
        return rows

    def snapshot(self) -> dict:
        return {
            "id": self.id,
            "config": self.config,
            "status": self.status,
            "error": self.error,
            "step": self.step,
            "steps": int(self.config["steps"]),
            "loss": self.loss,
            "accuracy": self.accuracy,
            "grad_norm": self.grad_norm,
            "history": self.history[-600:],
            "telemetry": self.latest_telemetry,
            "graph": self.graph,
            "architecture": self.task.describe() if self.task else [],
            "parameters": self.task.model.parameter_count() if self.task else 0,
            "sample": self.sample,
            "dataset": self.task.name if self.task else "",
            "export_ready": self._model_path.exists(),
        }


__all__ = ["Run", "TASKS", "STUDIO_DIR", "build_optimizer"]
