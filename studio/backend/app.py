"""CORTEX Studio backend.

Serves the research interface and streams real training events over SSE.
Run from the repository root:

    python -m uvicorn studio.backend.app:app --port 8000
"""

from __future__ import annotations

import asyncio
import json
import platform
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import cortex
from cortex.utils.serialization import load as load_state
from fastapi import FastAPI, HTTPException, Query, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .presets import PRESETS, merged_config, preset_list
from .runner import STUDIO_DIR, Run

ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIST = ROOT / "studio" / "frontend" / "dist"

app = FastAPI(title="CORTEX Studio", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

RUNS: Dict[str, Run] = {}


class RunRequest(BaseModel):
    preset: str
    overrides: Dict[str, Any] = {}


def _get(run_id: str) -> Run:
    run = RUNS.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"run {run_id} not found")
    return run


@app.get("/api/health")
def health() -> dict:
    stats = cortex.memory_stats()
    return {
        "status": "ok",
        "engine_version": cortex.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "threads": cortex.num_threads(),
        "hardware_threads": cortex.hardware_threads(),
        "tensor_bytes": stats["allocated_bytes"],
        "peak_tensor_bytes": stats["peak_bytes"],
        "live_buffers": stats["live_buffers"],
        "graph_nodes": cortex.graph_node_count(),
    }


@app.get("/api/presets")
def presets() -> dict:
    return {"presets": preset_list()}


@app.get("/api/runs")
def list_runs() -> dict:
    active = [
        {
            "id": run.id,
            "preset": run.config["preset"],
            "status": run.status,
            "step": run.step,
            "loss": run.loss,
            "accuracy": run.accuracy,
        }
        for run in RUNS.values()
    ]
    history = []
    STUDIO_DIR.mkdir(parents=True, exist_ok=True)
    for path in sorted(STUDIO_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:50]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            history.append(
                {
                    "id": data.get("id"),
                    "preset": data.get("preset"),
                    "status": data.get("status"),
                    "steps": data.get("steps"),
                    "loss": data.get("loss"),
                    "accuracy": data.get("accuracy"),
                    "parameters": data.get("parameters"),
                    "duration": data.get("duration"),
                    "finished_at": data.get("finished_at"),
                }
            )
        except (OSError, json.JSONDecodeError):
            continue
    return {"active": active, "history": history}


@app.post("/api/runs")
def create_run(request: RunRequest) -> dict:
    if request.preset not in PRESETS:
        raise HTTPException(status_code=400, detail="unknown preset")
    config = merged_config(request.preset, request.overrides)
    run = Run(config)
    RUNS[run.id] = run
    run.start()
    return run.snapshot()


@app.get("/api/runs/{run_id}")
def run_snapshot(run_id: str) -> dict:
    return _get(run_id).snapshot()


@app.post("/api/runs/{run_id}/stop")
def stop_run(run_id: str) -> dict:
    run = _get(run_id)
    run.stop()
    return {"id": run.id, "status": "stopping"}


@app.get("/api/runs/{run_id}/tensors")
def run_tensors(run_id: str) -> dict:
    run = _get(run_id)
    return {"step": run.step, "tensors": run.tensor_table()}


@app.get("/api/runs/{run_id}/activations")
def run_activations(run_id: str) -> dict:
    run = _get(run_id)
    if run.task is None:
        return {"activations": []}
    return {"activations": run.task.activations()}


@app.get("/api/runs/{run_id}/graph")
def run_graph(run_id: str) -> dict:
    return _get(run_id).graph


@app.get("/api/runs/{run_id}/model")
def run_model(run_id: str) -> FileResponse:
    run = _get(run_id)
    path = STUDIO_DIR / f"{run.id}.cortex"
    if not path.exists():
        raise HTTPException(status_code=404, detail="model is written when the run stops")
    return FileResponse(path, filename=f"cortex-{run.id}.cortex")


@app.post("/api/models/inspect")
async def inspect_model(file: UploadFile = File(...)) -> dict:
    data = await file.read()
    if len(data) > 64 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="file too large")
    tmp = STUDIO_DIR / f"upload-{int(time.time() * 1000)}.cortex"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    try:
        tmp.write_bytes(data)
        state, metadata = load_state(tmp)
        tensors = []
        total = 0
        for name, tensor in state.items():
            values = tensor.to_numpy()
            total += values.size
            tensors.append(
                {
                    "name": name,
                    "shape": list(values.shape),
                    "elements": int(values.size),
                    "mean": round(float(values.mean()), 6),
                    "std": round(float(values.std()), 6),
                }
            )
        return {"metadata": metadata, "tensors": tensors, "total_elements": total}
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    finally:
        tmp.unlink(missing_ok=True)


@app.get("/api/runs/{run_id}/events")
async def run_events(run_id: str) -> StreamingResponse:
    run = _get(run_id)

    async def stream():
        channel = run.subscribe()
        try:
            yield f"data: {json.dumps({'type': 'snapshot', 'run': run.snapshot()})}\n\n"
            while True:
                try:
                    event = channel.get_nowait()
                except Exception:
                    if run.status in {"complete", "failed", "stopped"} and channel.empty():
                        yield f"data: {json.dumps({'type': 'end', 'status': run.status})}\n\n"
                        break
                    await asyncio.sleep(0.05)
                    yield ": keep-alive\n\n"
                    continue
                yield f"data: {json.dumps(event)}\n\n"
                if event.get("type") == "status" and event.get("status") in {"complete", "failed", "stopped"}:
                    break
        finally:
            run.unsubscribe(channel)

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.get("/api/benchmarks")
def benchmarks(size: int = Query(256, ge=32, le=1024)) -> dict:
    """Measure the native kernels against NumPy on the same machine, now."""
    rng = np.random.default_rng(0)
    results = []

    def measure(fn, repeats=5):
        best = float("inf")
        for _ in range(repeats):
            started = time.perf_counter()
            fn()
            best = min(best, time.perf_counter() - started)
        return best * 1000.0

    a_np = rng.standard_normal((size, size)).astype(np.float32)
    b_np = rng.standard_normal((size, size)).astype(np.float32)
    a = cortex.from_numpy(a_np)
    b = cortex.from_numpy(b_np)
    flops = 2.0 * size**3
    cortex_ms = measure(lambda: cortex.matmul(a, b))
    numpy_ms = measure(lambda: a_np @ b_np)
    results.append(
        {
            "op": f"matmul {size}x{size}",
            "cortex_ms": round(cortex_ms, 2),
            "numpy_ms": round(numpy_ms, 2),
            "cortex_gflops": round(flops / (cortex_ms / 1000) / 1e9, 2),
            "numpy_gflops": round(flops / (numpy_ms / 1000) / 1e9, 2),
        }
    )

    big = rng.standard_normal((size, size)).astype(np.float32)
    big_t = cortex.from_numpy(big)
    relu_ms = measure(lambda: cortex.relu(big_t))
    numpy_relu_ms = measure(lambda: np.maximum(big, 0))
    results.append(
        {
            "op": f"relu {size}x{size}",
            "cortex_ms": round(relu_ms, 2),
            "numpy_ms": round(numpy_relu_ms, 2),
            "cortex_gflops": round(big.size / (relu_ms / 1000) / 1e9, 2),
            "numpy_gflops": round(big.size / (numpy_relu_ms / 1000) / 1e9, 2),
        }
    )

    softmax_ms = measure(lambda: cortex.softmax(big_t, -1))
    def numpy_softmax():
        shifted = big - big.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        return exp / exp.sum(axis=1, keepdims=True)
    numpy_softmax_ms = measure(numpy_softmax)
    results.append(
        {
            "op": f"softmax {size}x{size}",
            "cortex_ms": round(softmax_ms, 2),
            "numpy_ms": round(numpy_softmax_ms, 2),
            "cortex_gflops": None,
            "numpy_gflops": None,
        }
    )

    torch_version = None
    try:
        import torch  # noqa: F401

        torch_version = torch.__version__
    except Exception:
        torch_version = None

    return {
        "size": size,
        "threads": cortex.num_threads(),
        "results": results,
        "torch_available": torch_version,
        "note": "best of 5 runs; timings include Python dispatch for both sides",
    }


@app.get("/api/history/{run_id}")
def history_detail(run_id: str) -> dict:
    path = STUDIO_DIR / f"{run_id}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="no such run")
    return json.loads(path.read_text(encoding="utf-8"))


if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(FRONTEND_DIST / "index.html")

    @app.get("/{path:path}")
    def spa(path: str):
        candidate = FRONTEND_DIST / path
        if candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")
else:  # pragma: no cover - only before the frontend is built
    @app.get("/")
    def index_missing() -> JSONResponse:
        return JSONResponse(
            {"detail": "Frontend not built. Run `npm install && npm run build` in studio/frontend."},
            status_code=503,
        )
