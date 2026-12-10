"""Reproducible CORTEX benchmarks.

Every number here is measured at runtime on the machine that runs the script.
Nothing is hard-coded. PyTorch is compared only when it is importable.

    python benchmarks/benchmark.py --json benchmarks/results.json
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import cortex  # noqa: E402
from cortex import _C as C, nn, optim  # noqa: E402


def best_of(fn, repeats: int = 5) -> float:
    times = []
    for _ in range(repeats):
        started = time.perf_counter()
        fn()
        times.append(time.perf_counter() - started)
    return min(times)


def cpu_name() -> str:
    if sys.platform == "win32":
        try:
            import subprocess

            out = subprocess.check_output(
                ["wmic", "cpu", "get", "name"], text=True, stderr=subprocess.DEVNULL
            )
            lines = [line.strip() for line in out.splitlines() if line.strip()]
            if len(lines) > 1:
                return lines[1]
        except Exception:
            pass
    return platform.processor() or "unknown CPU"


def bench_matmul(sizes=(128, 256, 512)) -> list[dict]:
    rows = []
    rng = np.random.default_rng(0)
    for size in sizes:
        a_np = rng.standard_normal((size, size)).astype(np.float32)
        b_np = rng.standard_normal((size, size)).astype(np.float32)
        a = cortex.from_numpy(a_np)
        b = cortex.from_numpy(b_np)
        cortex_time = best_of(lambda: C.matmul(a, b))
        numpy_time = best_of(lambda: a_np @ b_np)
        flops = 2.0 * size**3
        rows.append(
            {
                "op": f"matmul {size}x{size}",
                "cortex_ms": round(cortex_time * 1000, 3),
                "numpy_ms": round(numpy_time * 1000, 3),
                "cortex_gflops": round(flops / cortex_time / 1e9, 2),
                "numpy_gflops": round(flops / numpy_time / 1e9, 2),
            }
        )
    return rows


def bench_elementwise() -> list[dict]:
    rng = np.random.default_rng(1)
    rows = []
    n = 1_000_000
    a_np = rng.standard_normal((n,)).astype(np.float32)
    b_np = rng.standard_normal((n,)).astype(np.float32)
    a = cortex.from_numpy(a_np)
    b = cortex.from_numpy(b_np)
    cortex_time = best_of(lambda: C.add(a, b))
    numpy_time = best_of(lambda: a_np + b_np)
    rows.append(
        {
            "op": "add 1M float32",
            "cortex_ms": round(cortex_time * 1000, 3),
            "numpy_ms": round(numpy_time * 1000, 3),
            "cortex_gflops": round(n / cortex_time / 1e9, 3),
            "numpy_gflops": round(n / numpy_time / 1e9, 3),
        }
    )
    cortex_time = best_of(lambda: C.relu(a))
    numpy_time = best_of(lambda: np.maximum(a_np, 0))
    rows.append(
        {
            "op": "relu 1M float32",
            "cortex_ms": round(cortex_time * 1000, 3),
            "numpy_ms": round(numpy_time * 1000, 3),
            "cortex_gflops": round(n / cortex_time / 1e9, 3),
            "numpy_gflops": round(n / numpy_time / 1e9, 3),
        }
    )
    return rows


def bench_softmax() -> list[dict]:
    rng = np.random.default_rng(2)
    data = rng.standard_normal((512, 512)).astype(np.float32)
    t = cortex.from_numpy(data)

    def numpy_softmax():
        shifted = data - data.max(axis=1, keepdims=True)
        values = np.exp(shifted)
        return values / values.sum(axis=1, keepdims=True)

    cortex_time = best_of(lambda: C.softmax(t, -1))
    numpy_time = best_of(numpy_softmax)
    return [
        {
            "op": "softmax 512x512",
            "cortex_ms": round(cortex_time * 1000, 3),
            "numpy_ms": round(numpy_time * 1000, 3),
            "cortex_gflops": None,
            "numpy_gflops": None,
        }
    ]


def bench_conv() -> list[dict]:
    rng = np.random.default_rng(3)
    x = cortex.from_numpy(rng.standard_normal((1, 3, 32, 32)).astype(np.float32))
    w = cortex.from_numpy(rng.standard_normal((8, 3, 3, 3)).astype(np.float32))
    return [
        {
            "op": "conv2d 1x3x32x32, 8@3x3",
            "cortex_ms": round(best_of(lambda: C.conv2d(x, w, None, 1, 1)) * 1000, 3),
            "numpy_ms": None,
            "cortex_gflops": None,
            "numpy_gflops": None,
        }
    ]


def bench_training() -> dict:
    cortex.manual_seed(0)
    rng = np.random.default_rng(4)
    x = cortex.from_numpy(rng.standard_normal((256, 784)).astype(np.float32))
    y = cortex.from_numpy(rng.integers(0, 10, 256).astype(np.float32))
    model = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10))
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    batch = 64
    steps = 40
    started = time.perf_counter()
    for step in range(steps):
        index = [(step * batch + i) % 256 for i in range(batch)]
        logits = model(x.index_select(index))
        loss = loss_fn(logits, y.index_select(index))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    elapsed = time.perf_counter() - started
    return {
        "op": "train 784-256-10, batch 64",
        "steps": steps,
        "steps_per_second": round(steps / elapsed, 2),
        "samples_per_second": round(steps * batch / elapsed, 1),
        "ms_per_step": round(elapsed / steps * 1000, 2),
    }


def maybe_torch(sizes=(256, 512)) -> list[dict] | None:
    try:
        import torch
    except Exception:
        return None
    rows = []
    for size in sizes:
        a = torch.randn(size, size)
        b = torch.randn(size, size)
        seconds = best_of(lambda: a @ b)
        rows.append(
            {
                "op": f"torch matmul {size}x{size}",
                "ms": round(seconds * 1000, 3),
                "gflops": round(2.0 * size**3 / seconds / 1e9, 2),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    print(f"CORTEX {cortex.__version__} benchmark")
    print(f"CPU       {cpu_name()}")
    print(f"Threads   {cortex.num_threads()} (hardware {cortex.hardware_threads()})")
    print(f"Python    {platform.python_version()} on {platform.platform()}")
    print()

    rows = bench_matmul() + bench_elementwise() + bench_softmax() + bench_conv()
    header = f"{'operation':32s} {'cortex ms':>10s} {'numpy ms':>10s} {'cortex GF/s':>12s} {'numpy GF/s':>11s}"
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['op']:32s} {row['cortex_ms']:>10.3f} "
            f"{(row['numpy_ms'] if row['numpy_ms'] is not None else float('nan')):>10.3f} "
            f"{(row['cortex_gflops'] if row['cortex_gflops'] is not None else float('nan')):>12.2f} "
            f"{(row['numpy_gflops'] if row['numpy_gflops'] is not None else float('nan')):>11.2f}"
        )

    training = bench_training()
    print()
    print(
        f"training: {training['steps_per_second']} steps/s, "
        f"{training['samples_per_second']} samples/s, {training['ms_per_step']} ms/step"
    )

    torch_rows = maybe_torch()
    if torch_rows:
        print()
        for row in torch_rows:
            print(f"{row['op']:32s} {row['ms']:>10.3f} ms  {row['gflops']:>6.2f} GF/s")
    else:
        print("\nPyTorch is not installed here; no torch numbers are reported.")

    payload = {
        "cortex_version": cortex.__version__,
        "cpu": cpu_name(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "threads": cortex.num_threads(),
        "date": time.strftime("%Y-%m-%d"),
        "ops": rows,
        "training": training,
        "torch": torch_rows,
    }
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
