import { useEffect, useState } from "react";
import { api } from "../api";
import type { HistoryEntry } from "../types";
import { formatNumber } from "../utils/format";

type Props = { onOpen: (id: string) => void; refreshKey: number };

export function HistoryPanel({ onOpen, refreshKey }: Props) {
  const [entries, setEntries] = useState<HistoryEntry[]>([]);

  useEffect(() => {
    api
      .runs()
      .then((data) => setEntries(data.history))
      .catch(() => setEntries([]));
  }, [refreshKey]);

  if (entries.length === 0) {
    return <div className="empty">No finished runs recorded yet.<br />Completed runs are stored in runs/studio/.</div>;
  }

  return (
    <div className="panel">
      <div className="panel-head">
        <span className="title">Experiment history</span>
        <span className="hint">{entries.length} recorded runs</span>
      </div>
      <div className="panel-body flush">
        <table className="data">
          <thead>
            <tr>
              <th>run</th>
              <th>task</th>
              <th>status</th>
              <th className="right">steps</th>
              <th className="right">final loss</th>
              <th className="right">accuracy</th>
              <th className="right">params</th>
              <th className="right">seconds</th>
            </tr>
          </thead>
          <tbody>
            {entries.map((entry) => (
              <tr key={entry.id} onClick={() => onOpen(entry.id)}>
                <td className="name">{entry.id}</td>
                <td>{entry.preset}</td>
                <td>{entry.status}</td>
                <td className="right">{entry.steps}</td>
                <td className="right">{formatNumber(entry.loss)}</td>
                <td className="right">{entry.accuracy === null ? "—" : `${(entry.accuracy * 100).toFixed(1)}%`}</td>
                <td className="right">{entry.parameters.toLocaleString()}</td>
                <td className="right">{entry.duration.toFixed(1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
