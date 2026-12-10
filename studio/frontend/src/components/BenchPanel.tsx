import { useEffect, useState } from "react";
import { api } from "../api";
import type { BenchmarkRow } from "../types";

type Payload = {
  results: BenchmarkRow[];
  size: number;
  threads: number;
  torch_available: string | null;
  note: string;
};

export function BenchPanel() {
  const [data, setData] = useState<Payload | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const run = () => {
    setBusy(true);
    api
      .benchmarks(320)
      .then((payload) => {
        setData(payload);
        setError(null);
      })
      .catch((err: Error) => setError(err.message))
      .finally(() => setBusy(false));
  };

  useEffect(() => {
    run();
  }, []);

  return (
    <div className="grid" style={{ gap: 18 }}>
      <div className="panel">
        <div className="panel-head">
          <span className="title">CORTEX vs NumPy</span>
          <span className="hint">measured on this machine</span>
        </div>
        <div className="panel-body">
          <div className="legend" style={{ marginBottom: 12 }}>
            <span><span className="swatch" style={{ background: "#8f7bff" }} />cortex (native)</span>
            <span><span className="swatch" style={{ background: "#4fd6e8" }} />numpy</span>
            <span>{data ? `${data.threads} engine threads` : ""}</span>
            <button className="btn ghost" style={{ width: 140, padding: "4px 8px" }} onClick={run} disabled={busy}>
              {busy ? "measuring…" : "re-run"}
            </button>
          </div>
          {error ? <div className="error">{error}</div> : null}
          {data ? (
            <table className="data">
              <thead>
                <tr>
                  <th>operation</th>
                  <th className="right">cortex ms</th>
                  <th className="right">numpy ms</th>
                  <th className="right">cortex GFLOP/s</th>
                  <th className="right">numpy GFLOP/s</th>
                  <th>ratio</th>
                </tr>
              </thead>
              <tbody>
                {data.results.map((row) => {
                  const ratio = row.numpy_ms / row.cortex_ms;
                  return (
                    <tr key={row.op}>
                      <td className="name">{row.op}</td>
                      <td className="right">{row.cortex_ms.toFixed(2)}</td>
                      <td className="right">{row.numpy_ms.toFixed(2)}</td>
                      <td className="right">{row.cortex_gflops?.toFixed(1) ?? "—"}</td>
                      <td className="right">{row.numpy_gflops?.toFixed(1) ?? "—"}</td>
                      <td>
                        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                          <div className="bar" style={{ flex: 1, marginTop: 0 }}>
                            <span style={{ width: `${Math.min(100, (ratio / 2) * 100)}%`, background: ratio >= 1 ? "#5fbf8f" : "#e2604f" }} />
                          </div>
                          <span className="mono">×{ratio.toFixed(2)}</span>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          ) : null}
          <div className="mono dim" style={{ fontSize: 10, marginTop: 12, lineHeight: 1.7 }}>
            {data?.note ?? "Best of five runs."} PyTorch is{" "}
            {data?.torch_available ? `available (${data.torch_available})` : "not installed in this environment, so it is not shown"}. No timing is estimated.
          </div>
        </div>
      </div>
    </div>
  );
}
