import { useEffect, useMemo, useState } from "react";
import { api } from "../api";
import type { TensorRow } from "../types";
import { formatNumber, formatShape } from "../utils/format";
import { Histogram } from "./Histogram";

type Props = { runId: string | null; active: boolean; step: number };

export function TensorPanel({ runId, active, step }: Props) {
  const [rows, setRows] = useState<TensorRow[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!runId) return;
    let cancelled = false;
    const load = () => {
      api
        .tensors(runId)
        .then((data) => {
          if (cancelled) return;
          setRows(data.tensors);
          setError(null);
          setSelected((previous) => previous ?? data.tensors[0]?.name ?? null);
        })
        .catch((err: Error) => {
          if (!cancelled) setError(err.message);
        });
    };
    load();
    if (!active) return;
    const timer = window.setInterval(load, 2500);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [runId, active, step]);

  const current = useMemo(() => rows.find((row) => row.name === selected) ?? rows[0], [rows, selected]);

  if (!runId) {
    return <div className="empty">No run selected. Start a run to inspect its parameters.</div>;
  }

  return (
    <div className="grid two">
      <div className="panel">
        <div className="panel-head">
          <span className="title">Tensors</span>
          <span className="hint">{rows.length} entries</span>
        </div>
        <div className="panel-body flush" style={{ maxHeight: 620, overflowY: "auto" }}>
          {error ? <div className="error">{error}</div> : null}
          <table className="data">
            <thead>
              <tr>
                <th>name</th>
                <th>shape</th>
                <th className="right">mean</th>
                <th className="right">std</th>
                <th className="right">grad</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr
                  key={row.name}
                  className={current?.name === row.name ? "selected" : ""}
                  onClick={() => setSelected(row.name)}
                >
                  <td className="name">{row.name}</td>
                  <td>{formatShape(row.shape)}</td>
                  <td className="right">{formatNumber(row.mean, 4)}</td>
                  <td className="right">{formatNumber(row.std, 4)}</td>
                  <td className="right">{row.grad_norm === null ? "—" : formatNumber(row.grad_norm, 2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {rows.length === 0 ? <div className="empty">Waiting for parameters…</div> : null}
        </div>
      </div>

      <div className="grid" style={{ gap: 18, alignContent: "start" }}>
        {current ? (
          <>
            <div className="panel">
              <div className="panel-head">
                <span className="title">{current.name}</span>
                <span className="hint">{formatShape(current.shape)}</span>
              </div>
              <div className="panel-body">
                <Histogram values={current.histogram} color="#8f7bff" label="weight distribution" />
                <dl className="kv" style={{ marginTop: 14 }}>
                  <dt>elements</dt>
                  <dd>{current.elements.toLocaleString()}</dd>
                  <dt>range</dt>
                  <dd>{formatNumber(current.min, 4)} … {formatNumber(current.max, 4)}</dd>
                  <dt>mean</dt>
                  <dd>{formatNumber(current.mean, 5)}</dd>
                  <dt>std</dt>
                  <dd>{formatNumber(current.std, 5)}</dd>
                  <dt>gradient norm</dt>
                  <dd>{current.grad_norm === null ? "no gradient recorded" : formatNumber(current.grad_norm, 5)}</dd>
                </dl>
              </div>
            </div>
            <div className="panel">
              <div className="panel-head">
                <span className="title">Gradient distribution</span>
                <span className="hint">last backward pass</span>
              </div>
              <div className="panel-body">
                {current.grad_histogram ? (
                  <>
                    <Histogram values={current.grad_histogram} color="#4fd6e8" />
                    <div className="mono dim" style={{ fontSize: 10, marginTop: 8 }}>
                      Captured from the last backward pass for this parameter.
                    </div>
                  </>
                ) : (
                  <div className="empty" style={{ padding: 16 }}>No gradient has been recorded for this tensor yet.</div>
                )}
              </div>
            </div>
          </>
        ) : null}
      </div>
    </div>
  );
}
