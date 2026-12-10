import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import type { Activation } from "../types";
import { formatShape } from "../utils/format";
import { Histogram } from "./Histogram";

type Props = { runId: string | null; active: boolean; preset: string | null };

function Heatmap({ image }: { image: number[][] }) {
  const ref = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas || image.length === 0) return;
    const rows = image.length;
    const cols = image[0].length;
    canvas.width = cols;
    canvas.height = rows;
    const context = canvas.getContext("2d");
    if (!context) return;
    const flat = image.flat();
    const min = Math.min(...flat);
    const max = Math.max(...flat);
    const span = max - min || 1;
    const data = context.createImageData(cols, rows);
    for (let i = 0; i < flat.length; i += 1) {
      const t = (flat[i] - min) / span;
      const offset = i * 4;
      data.data[offset] = Math.round(14 + t * 140);
      data.data[offset + 1] = Math.round(16 + t * 110);
      data.data[offset + 2] = Math.round(22 + t * 220);
      data.data[offset + 3] = 255;
    }
    context.putImageData(data, 0, 0);
  }, [image]);
  return <canvas ref={ref} />;
}

export function ActivationPanel({ runId, active, preset }: Props) {
  const [items, setItems] = useState<Activation[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setItems([]);
    if (!runId) return;
    let cancelled = false;
    const load = () => {
      api
        .activations(runId)
        .then((data) => {
          if (!cancelled) {
            setItems(data.activations);
            setError(null);
          }
        })
        .catch((err: Error) => {
          if (!cancelled) setError(err.message);
        });
    };
    load();
    if (!active) return;
    const timer = window.setInterval(load, 6000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [runId, active]);

  if (!runId) {
    return <div className="empty">Activation maps appear once a model is training.<br />They are captured from a real forward pass.</div>;
  }

  return (
    <div className="grid" style={{ gap: 18 }}>
      <div className="panel">
        <div className="panel-head">
          <span className="title">Activation map</span>
          <span className="hint">{preset ?? ""} · captured forward pass</span>
        </div>
        <div className="panel-body">
          {error ? <div className="error">{error}</div> : null}
          {items.length === 0 ? (
            <div className="empty">The task does not expose intermediate tensors yet, or it is still preparing data.</div>
          ) : (
            <div className="activation-grid">
              {items.map((item) => (
                <div className="panel" key={item.name}>
                  <div className="panel-head">
                    <span className="title">{item.name}</span>
                    <span className="hint">{formatShape(item.shape)}</span>
                  </div>
                  <div className="panel-body">
                    {item.image ? <Heatmap image={item.image} /> : null}
                    {item.sample ? (
                      <div className="mono dim" style={{ fontSize: 10, maxHeight: 90, overflow: "auto" }}>
                        {item.sample.map((row) => row.slice(0, 6).map((v) => v.toFixed(2)).join("  ")).join("\n")}
                      </div>
                    ) : null}
                    <Histogram values={item.histogram} color="#4fd6e8" label="value distribution" height={90} />
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
