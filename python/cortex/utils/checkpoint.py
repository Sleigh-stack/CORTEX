"""Training checkpoints: weights, optimiser state, schedule position and metadata.

A checkpoint is written with the same ``.cortex`` container used for model
weights, so the SHA-256 payload check protects it too. Optimiser moments are
stored as tensors under the ``optimizer.`` prefix; step counters and other
scalars live in the JSON metadata.

    save_checkpoint("runs/x/checkpoint.cortex", model, optimizer, step=120,
                    scheduler=sched)
    resume = load_checkpoint("runs/x/checkpoint.cortex", model, optimizer)
    start_step = resume["step"]
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from .._C import Tensor
from .serialization import load, save

CHUNK = 64


def save_checkpoint(
    path: str | Path,
    model,
    optimizer=None,
    step: int = 0,
    scheduler=None,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    state: Dict[str, Tensor] = dict(model.state_dict())
    meta: Dict[str, Any] = {
        "kind": "checkpoint",
        "step": int(step),
        "model_class": type(model).__name__,
        "parameters": model.parameter_count(),
    }
    if optimizer is not None:
        counters = {"steps": optimizer.steps, "lr": optimizer.lr}
        chunks: list[Tensor] = []
        for i, p in enumerate(optimizer.params):
            for label, value in (("m", getattr(optimizer, "m", None)), ("v", getattr(optimizer, "v", None)), ("buffer", getattr(optimizer, "buffers", None))):
                if value:
                    chunks.append(value[i])
        for i, tensor in enumerate(chunks):
            state[f"optimizer.{i}"] = tensor.detach().clone()
        counters["tensor_count"] = len(chunks)
        meta["optimizer"] = counters
    if scheduler is not None:
        meta["scheduler"] = scheduler.state_dict()
    if extra:
        meta.update(extra)
    return save(state, path, meta)


def load_checkpoint(path: str | Path, model, optimizer=None, scheduler=None) -> Dict[str, Any]:
    state, meta = load(path)
    if meta.get("kind") != "checkpoint":
        raise ValueError(f"{path} is a model state file, not a training checkpoint")
    weights = {k: v for k, v in state.items() if not k.startswith("optimizer.")}
    model.load_state_dict(weights, strict=True)

    if optimizer is not None and "optimizer" in meta:
        counters = meta["optimizer"]
        chunks = [state[k] for k in sorted((k for k in state if k.startswith("optimizer.")),
                                           key=lambda name: int(name.split(".")[1]))]
        cursor = 0
        for i, _param in enumerate(optimizer.params):
            for label in ("m", "v", "buffer"):
                container = getattr(optimizer, {"m": "m", "v": "v", "buffer": "buffers"}[label], None)
                if container:
                    if cursor >= len(chunks):
                        raise ValueError("checkpoint has fewer optimiser tensors than the model expects")
                    container[i].copy_(chunks[cursor])
                    cursor += 1
        optimizer.steps = int(counters.get("steps", 0))
        optimizer.lr = float(counters.get("lr", optimizer.lr))
    if scheduler is not None and "scheduler" in meta:
        scheduler.load_state_dict(meta["scheduler"])
    return meta
