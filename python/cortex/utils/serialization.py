"""Model persistence.

A ``.cortex`` file is a small binary container:

    magic 8 bytes   b"CORTEXST"
    u32            header length (little endian)
    header         JSON: metadata, tensor table, sha256 of the payload
    payload        raw little-endian float32 tensors, concatenated

The hash is checked on load, so a truncated or edited file fails loudly instead
of silently producing wrong weights.
"""

from __future__ import annotations

import hashlib
import json
import struct
import time
from pathlib import Path
from typing import Any, Dict, Tuple

from .._C import Tensor, from_numpy

MAGIC = b"CORTEXST"
VERSION = 1


def save(state: Dict[str, Tensor], path: str | Path, metadata: Dict[str, Any] | None = None) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    entries = []
    chunks = []
    offset = 0
    for name, tensor in state.items():
        if not isinstance(tensor, Tensor):
            raise TypeError(f"state entry {name!r} is not a CORTEX tensor")
        data = tensor.detach().to_numpy().astype("float32", copy=False).tobytes(order="C")
        entries.append(
            {
                "name": name,
                "shape": list(tensor.shape),
                "dtype": "float32",
                "offset": offset,
                "nbytes": len(data),
            }
        )
        chunks.append(data)
        offset += len(data)
    payload = b"".join(chunks)
    header = {
        "format": "cortex-state",
        "version": VERSION,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "metadata": metadata or {},
        "tensors": entries,
        "payload_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with target.open("wb") as handle:
        handle.write(MAGIC)
        handle.write(struct.pack("<I", len(blob)))
        handle.write(blob)
        handle.write(payload)
    return target


def load(path: str | Path) -> Tuple[Dict[str, Tensor], Dict[str, Any]]:
    import numpy as np

    source = Path(path)
    raw = source.read_bytes()
    if len(raw) < 12 or raw[:8] != MAGIC:
        raise ValueError(f"{source} is not a CORTEX state file")
    (header_len,) = struct.unpack("<I", raw[8:12])
    header = json.loads(raw[12 : 12 + header_len].decode("utf-8"))
    payload = raw[12 + header_len :]
    if header.get("version") != VERSION:
        raise ValueError(f"unsupported CORTEX state version {header.get('version')}")
    if hashlib.sha256(payload).hexdigest() != header["sha256"]:
        raise ValueError("state file is corrupted (sha256 mismatch)")
    state: Dict[str, Tensor] = {}
    for entry in header["tensors"]:
        start = entry["offset"]
        stop = start + entry["nbytes"]
        array = np.frombuffer(payload[start:stop], dtype=np.float32).reshape(entry["shape"]).copy()
        state[entry["name"]] = from_numpy(array, False)
    return state, header.get("metadata", {})


def save_model(model, path: str | Path, metadata: Dict[str, Any] | None = None) -> Path:
    meta = dict(metadata or {})
    meta.setdefault("model_class", type(model).__name__)
    meta.setdefault("parameters", model.parameter_count())
    return save(model.state_dict(), path, meta)
