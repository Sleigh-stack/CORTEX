import type { Metric, Snapshot } from "../types";
import { formatNumber } from "../utils/format";
import { LineChart } from "./LineChart";

type Props = { run: Snapshot | null; metrics: Metric[] };

function rate(metrics: Metric[]): string {
  if (metrics.length < 2) return "—";
  const first = metrics[0];
  const last = metrics[metrics.length - 1];
  const dt = last.elapsed - first.elapsed;
  if (dt <= 0) return "—";
  return (((last.step - first.step) / dt)).toFixed(1);
}

export function TrainingPanel({ run, metrics }: Props) {
  const lossSeries = [
    {
      name: "loss",
      color: "#8f7bff",
      points: metrics.map((m) => ({ x: m.step, y: m.loss })),
    },
  ];
  const accuracyPoints = metrics
    .filter((m) => m.accuracy !== null)
    .map((m) => ({ x: m.step, y: m.accuracy as number }));
  const gradSeries = [
    {
      name: "gradient",
      color: "#4fd6e8",
      points: metrics.map((m) => ({ x: m.step, y: m.grad_norm })),
    },
  ];
  const progress = run && run.steps > 0 ? Math.min(1, run.step / run.steps) : 0;

  return (
    <div className="grid two">
      <div className="grid" style={{ gap: 18 }}>
        <div className="panel">
          <div className="panel-head">
            <span className="title">Training loss</span>
            <span className="hint">step / cross-entropy</span>
          </div>
          <div className="panel-body">
            <LineChart
              series={lossSeries}
              height={250}
              logY
              yLabel="loss (log)"
              xLabel="optimizer step"
              yFormat={(v) => (v >= 0.01 ? v.toFixed(2) : v.toExponential(1))}
            />
          </div>
        </div>

        <div className="grid" style={{ gridTemplateColumns: "1fr 1fr", gap: 18 }}>
          <div className="panel">
            <div className="panel-head">
              <span className="title">Evaluation accuracy</span>
              <span className="hint">held-out batch</span>
            </div>
            <div className="panel-body">
              <LineChart
                series={[{ name: "accuracy", color: "#5fbf8f", points: accuracyPoints }]}
                height={180}
                yDomain={[0, 1]}
                yFormat={(v) => v.toFixed(2)}
              />
            </div>
          </div>
          <div className="panel">
            <div className="panel-head">
              <span className="title">Gradient magnitude</span>
              <span className="hint">sum |grad|</span>
            </div>
            <div className="panel-body">
              <LineChart
                series={gradSeries}
                height={180}
                logY
                yFormat={(v) => (v >= 1 ? v.toFixed(0) : v.toExponential(1))}
              />
            </div>
          </div>
        </div>

        <div className="panel">
          <div className="panel-head">
            <span className="title">Architecture</span>
            <span className="hint">{run ? `${run.parameters.toLocaleString()} parameters` : "no run"}</span>
          </div>
          <div className="panel-body flush">
            {run && run.architecture.length > 0 ? (
              <table className="data">
                <thead>
                  <tr>
                    <th>block</th>
                    <th>operation</th>
                    <th>detail</th>
                  </tr>
                </thead>
                <tbody>
                  {run.architecture.map((row) => (
                    <tr key={row.name}>
                      <td className="name">{row.name}</td>
                      <td>{row.op}</td>
                      <td>{row.detail}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : (
              <div className="empty">Start a run to build the graph.</div>
            )}
          </div>
        </div>

        {run && run.sample ? (
          <div className="panel">
            <div className="panel-head">
              <span className="title">Generated sample</span>
              <span className="hint">after the run stopped</span>
            </div>
            <div className="panel-body">
              <div className="sample-text">{run.sample}</div>
            </div>
          </div>
        ) : null}
      </div>

      <div className="grid" style={{ gap: 18, alignContent: "start" }}>
        <div className="panel">
          <div className="panel-head">
            <span className="title">Current state</span>
            <span className="hint">{run ? `${run.step} / ${run.steps}` : "—"}</span>
          </div>
          <div className="readouts">
            <div className="readout">
              <div className="k">loss</div>
              <div className="v">{formatNumber(run?.loss)}</div>
              <div className="sub">mean over batch</div>
            </div>
            <div className="readout">
              <div className="k">accuracy</div>
              <div className="v">{run?.accuracy === null || run?.accuracy === undefined ? "—" : `${(run.accuracy * 100).toFixed(1)}%`}</div>
              <div className="sub">held-out batch</div>
            </div>
            <div className="readout">
              <div className="k">steps / s</div>
              <div className="v">{rate(metrics)}</div>
              <div className="sub">measured wall time</div>
            </div>
            <div className="readout">
              <div className="k">grad norm</div>
              <div className="v">{formatNumber(run?.grad_norm, 1)}</div>
              <div className="sub">sum of absolute values</div>
            </div>
          </div>
          <div className="panel-body">
            <div className="legend" style={{ justifyContent: "space-between" }}>
              <span>progress</span>
              <span className="mono">{(progress * 100).toFixed(1)}%</span>
            </div>
            <div className="bar">
              <span style={{ width: `${progress * 100}%` }} />
            </div>
          </div>
        </div>

        <div className="panel">
          <div className="panel-head">
            <span className="title">Machine</span>
            <span className="hint">real telemetry</span>
          </div>
          <div className="panel-body">
            <dl className="kv">
              <dt>cpu</dt>
              <dd>{run?.telemetry.cpu_percent !== undefined ? `${run.telemetry.cpu_percent.toFixed(1)}%` : "—"}</dd>
              <dt>process rss</dt>
              <dd>{run?.telemetry.rss_mb !== undefined ? `${run.telemetry.rss_mb.toFixed(0)} MB` : "—"}</dd>
              <dt>tensor memory</dt>
              <dd>{run?.telemetry.tensor_bytes !== undefined ? `${(run.telemetry.tensor_bytes / 1e6).toFixed(2)} MB` : "—"}</dd>
              <dt>peak tensors</dt>
              <dd>{run?.telemetry.peak_tensor_bytes !== undefined ? `${(run.telemetry.peak_tensor_bytes / 1e6).toFixed(2)} MB` : "—"}</dd>
              <dt>engine threads</dt>
              <dd>{run?.telemetry.engine_threads ?? "—"} of {run?.telemetry.hardware_threads ?? "—"}</dd>
              <dt>dataset</dt>
              <dd>{run?.dataset || "—"}</dd>
            </dl>
          </div>
        </div>

        <div className="panel">
          <div className="panel-head">
            <span className="title">Run</span>
            <span className="hint">{run?.status ?? "idle"}</span>
          </div>
          <div className="panel-body">
            <dl className="kv">
              <dt>id</dt>
              <dd>{run?.id ?? "—"}</dd>
              <dt>task</dt>
              <dd>{String(run?.config.preset ?? "—")}</dd>
              <dt>lr</dt>
              <dd>{String(run?.config.lr ?? "—")}</dd>
              <dt>optimizer</dt>
              <dd>{String(run?.config.optimizer ?? "—")}</dd>
              <dt>batch</dt>
              <dd>{String(run?.config.batch ?? "—")}</dd>
              <dt>seed</dt>
              <dd>{String(run?.config.seed ?? "—")}</dd>
            </dl>
            {run?.export_ready ? (
              <a className="btn ghost" style={{ display: "block", textAlign: "center", marginTop: 12, textDecoration: "none", paddingTop: 8 }} href={`/api/runs/${run.id}/model`}>
                export .cortex
              </a>
            ) : null}
          </div>
        </div>
      </div>
    </div>
  );
}
