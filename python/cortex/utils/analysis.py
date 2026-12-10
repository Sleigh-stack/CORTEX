"""Model parameter analysis, computed from the live tensors."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from .._C import Tensor


def _stats(tensor: Tensor) -> Dict[str, float]:
    values = tensor.detach().to_numpy().astype(np.float64, copy=False)
    flat = values.reshape(-1)
    if flat.size == 0:
        return {"count": 0, "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "zeros": 0.0}
    return {
        "count": int(flat.size),
        "mean": float(flat.mean()),
        "std": float(flat.std()),
        "min": float(flat.min()),
        "max": float(flat.max()),
        "zeros": float((flat == 0).mean()),
    }


def parameter_stats(model) -> List[Dict[str, object]]:
    """Per-parameter shape, value statistics and gradient norm."""
    rows: List[Dict[str, object]] = []
    for name, param in model.named_parameters():
        row: Dict[str, object] = {
            "name": name,
            "shape": list(param.shape),
            "requires_grad": bool(param.requires_grad),
        }
        row.update(_stats(param))
        grad = param.grad
        row["grad_norm"] = float(np.linalg.norm(grad.to_numpy().astype(np.float64))) if grad is not None else 0.0
        rows.append(row)
    return rows


def parameter_groups(model) -> Dict[str, int]:
    """Parameter count split by top-level child module."""
    counts: Dict[str, int] = {}
    for name, param in model.named_parameters():
        key = name.split(".")[0]
        counts[key] = counts.get(key, 0) + int(param.numel)
    return counts


def model_summary(model) -> str:
    """A fixed-width table: name, shape, count and gradient norm per parameter."""
    rows = parameter_stats(model)
    total = sum(int(r["count"]) for r in rows)
    width = max([len(str(r["name"])) for r in rows] + [4])
    lines = [f"{'parameter':<{width}}  {'shape':<14}  {'count':>8}  {'grad norm':>10}"]
    lines.append("-" * (width + 38))
    for r in rows:
        shape = "x".join(str(d) for d in r["shape"])
        lines.append(
            f"{r['name']:<{width}}  {shape:<14}  {r['count']:>8}  {r['grad_norm']:>10.4f}"
        )
    lines.append("-" * (width + 38))
    lines.append(f"{'total':<{width}}  {'':<14}  {total:>8}")
    return "\n".join(lines)
