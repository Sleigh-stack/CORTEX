import { useCallback, useEffect, useRef, useState } from "react";
import { api, streamEvents } from "./api";
import { ActivationPanel } from "./components/ActivationPanel";
import { BenchPanel } from "./components/BenchPanel";
import { ConfigPanel } from "./components/ConfigPanel";
import { GraphPanel } from "./components/GraphPanel";
import { HistoryPanel } from "./components/HistoryPanel";
import { StatusBar } from "./components/StatusBar";
import { TensorPanel } from "./components/TensorPanel";
import { TrainingPanel } from "./components/TrainingPanel";
import type { Metric, Preset, Snapshot } from "./types";

const TABS = ["training", "graph", "tensors", "activations", "benchmarks", "history"] as const;
type Tab = (typeof TABS)[number];

const RUNNING = new Set(["queued", "preparing", "training"]);

export function App() {
  const [health, setHealth] = useState<{
    engine_version: string;
    threads: number;
    hardware_threads: number;
    graph_nodes: number;
  } | null>(null);
  const [presets, setPresets] = useState<Preset[]>([]);
  const [selected, setSelected] = useState("digits-mlp");
  const [values, setValues] = useState<Record<string, number | string>>({});
  const [run, setRun] = useState<Snapshot | null>(null);
  const [metrics, setMetrics] = useState<Metric[]>([]);
  const [tab, setTab] = useState<Tab>("training");
  const [error, setError] = useState<string | null>(null);
  const [refreshKey, setRefreshKey] = useState(0);
  const sourceRef = useRef<EventSource | null>(null);

  useEffect(() => {
    api.health().then(setHealth).catch(() => setHealth(null));
    api
      .presets()
      .then((data) => {
        setPresets(data.presets);
        const first = data.presets.find((p) => p.id === "digits-mlp") ?? data.presets[0];
        if (first) {
          setSelected(first.id);
          setValues({ ...first.defaults, seed: 7 });
        }
      })
      .catch((err: Error) => setError(err.message));
    return () => {
      sourceRef.current?.close();
    };
  }, []);

  const choosePreset = useCallback(
    (preset: Preset) => {
      setSelected(preset.id);
      setValues({ ...preset.defaults, seed: 7 });
    },
    [],
  );

  const start = useCallback(async () => {
    if (!selected) return;
    setError(null);
    try {
      const snapshot = await api.startRun(selected, values);
      setRun(snapshot);
      setMetrics(snapshot.history);
      sourceRef.current?.close();
      const runId = snapshot.id;
      sourceRef.current = streamEvents(runId, (event) => {
        const type = event.type as string;
        if (type === "step") {
          const metric: Metric = {
            step: Number(event.step),
            loss: Number(event.loss),
            accuracy: event.accuracy === null ? null : Number(event.accuracy),
            grad_norm: Number(event.grad_norm),
            lr: Number(event.lr),
            elapsed: Number(event.elapsed),
            cpu_percent: event.cpu_percent as number | undefined,
            rss_mb: event.rss_mb as number | undefined,
            tensor_bytes: event.tensor_bytes as number | undefined,
          };
          setMetrics((previous) => [...previous.slice(-799), metric]);
          setRun((previous) =>
            previous
              ? {
                  ...previous,
                  step: metric.step,
                  loss: metric.loss,
                  accuracy: metric.accuracy ?? previous.accuracy,
                  grad_norm: metric.grad_norm,
                  telemetry: {
                    ...previous.telemetry,
                    cpu_percent: metric.cpu_percent ?? previous.telemetry.cpu_percent,
                    rss_mb: metric.rss_mb ?? previous.telemetry.rss_mb,
                    tensor_bytes: metric.tensor_bytes ?? previous.telemetry.tensor_bytes,
                  },
                }
              : previous,
          );
        } else if (type === "status") {
          const status = String(event.status);
          setRun((previous) => (previous ? { ...previous, status } : previous));
          if (!RUNNING.has(status)) {
            setRefreshKey((key) => key + 1);
            api.snapshot(runId).then((fresh) => {
              setRun(fresh);
              setMetrics(fresh.history);
            }).catch(() => undefined);
          }
        } else if (type === "error") {
          setError(String(event.message));
        }
      });
    } catch (err) {
      setError((err as Error).message);
    }
  }, [selected, values]);

  const stop = useCallback(() => {
    if (!run) return;
    api.stop(run.id).catch((err: Error) => setError(err.message));
  }, [run]);

  const openHistory = useCallback((id: string) => {
    api
      .snapshot(id)
      .then((snapshot) => {
        setRun(snapshot);
        setMetrics(snapshot.history);
        setTab("training");
      })
      .catch(() => undefined);
  }, []);

  const running = run !== null && RUNNING.has(run.status);

  return (
    <div className="app">
      <StatusBar health={health} run={run} />
      <div className="body">
        <ConfigPanel
          presets={presets}
          selected={selected}
          onSelect={choosePreset}
          values={values}
          onChange={(key, value) => setValues((previous) => ({ ...previous, [key]: value }))}
          onStart={start}
          onStop={stop}
          running={running}
          error={error}
        />
        <main className="main">
          <div className="runbar">
            <div className="ident">
              <strong>{run ? run.id : "NO RUN"}</strong>
              <div style={{ marginTop: 3 }}>
                {run ? `${run.config.preset} · ${run.dataset || "preparing"}` : "engine idle"}
              </div>
            </div>
            <div className="stat">
              <span className="k">step</span>
              <span className="v">{run ? run.step : 0}</span>
            </div>
            <div className="stat">
              <span className="k">loss</span>
              <span className="v">{run?.loss !== null && run?.loss !== undefined ? run.loss.toFixed(4) : "—"}</span>
            </div>
            <div className="stat">
              <span className="k">accuracy</span>
              <span className="v">{run?.accuracy !== null && run?.accuracy !== undefined ? `${(run.accuracy * 100).toFixed(1)}%` : "—"}</span>
            </div>
            <div className="stat">
              <span className="k">parameters</span>
              <span className="v small">{run ? run.parameters.toLocaleString() : "—"}</span>
            </div>
            <div className="spacer" />
            <div className="stat">
              <span className="k">status</span>
              <span className="v small">{run?.status ?? "idle"}</span>
            </div>
          </div>

          <div className="tabs">
            {TABS.map((name) => (
              <button key={name} className={`tab ${tab === name ? "active" : ""}`} onClick={() => setTab(name)}>
                {name}
              </button>
            ))}
          </div>

          <div className="content">
            {tab === "training" ? <TrainingPanel run={run} metrics={metrics} /> : null}
            {tab === "graph" ? <GraphPanel run={run} /> : null}
            {tab === "tensors" ? <TensorPanel runId={run?.id ?? null} active={running} step={run?.step ?? 0} /> : null}
            {tab === "activations" ? <ActivationPanel runId={run?.id ?? null} active={running} preset={run?.config.preset ? String(run.config.preset) : null} /> : null}
            {tab === "benchmarks" ? <BenchPanel /> : null}
            {tab === "history" ? <HistoryPanel onOpen={openHistory} refreshKey={refreshKey} /> : null}
          </div>
        </main>
      </div>
    </div>
  );
}
