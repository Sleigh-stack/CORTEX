import type { Snapshot } from "../types";
import { formatBytes, formatCount } from "../utils/format";

type Props = {
  health: {
    engine_version: string;
    threads: number;
    hardware_threads: number;
    graph_nodes: number;
  } | null;
  run: Snapshot | null;
};

const activeStatuses = new Set(["queued", "preparing", "training"]);

export function StatusBar({ health, run }: Props) {
  const active = run !== null && activeStatuses.has(run.status);
  const status = run ? run.status : "idle";
  return (
    <header className="statusbar">
      <div className="brand">
        <div className="brand-mark">
          CORTEX<span>/</span>STUDIO
        </div>
        <div className="brand-sub">research environment</div>
      </div>
      <div className="status-strip">
        <div className="status-item">
          <span className={`dot ${active ? "busy" : "idle"}`} />
          {status}
        </div>
        <div className="status-item">
          engine <b>v{health?.engine_version ?? "—"}</b>
        </div>
        <div className="status-item">
          threads <b>{health?.threads ?? "—"}</b>/{health?.hardware_threads ?? "—"}
        </div>
        <div className="status-item">
          graph nodes <b>{formatCount(health?.graph_nodes)}</b>
        </div>
        <div className="status-item">
          tensors <b>{formatBytes(run?.telemetry.tensor_bytes)}</b>
        </div>
        <div className="status-item">
          rss <b>{run?.telemetry.rss_mb ? `${run.telemetry.rss_mb.toFixed(0)} MB` : "—"}</b>
        </div>
      </div>
    </header>
  );
}
