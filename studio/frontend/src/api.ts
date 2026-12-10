import type {
  Activation,
  BenchmarkRow,
  HistoryEntry,
  Preset,
  Snapshot,
  TensorRow,
} from "./types";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init);
  if (!response.ok) {
    const text = await response.text();
    throw new Error(`${response.status} ${text.slice(0, 200)}`);
  }
  return (await response.json()) as T;
}

export const api = {
  health: () =>
    request<{
      engine_version: string;
      python: string;
      threads: number;
      hardware_threads: number;
      graph_nodes: number;
      platform: string;
    }>("/api/health"),

  presets: () => request<{ presets: Preset[] }>("/api/presets"),

  startRun: (preset: string, overrides: Record<string, number | string>) =>
    request<Snapshot>("/api/runs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ preset, overrides }),
    }),

  snapshot: (id: string) => request<Snapshot>(`/api/runs/${id}`),

  stop: (id: string) => request<{ status: string }>(`/api/runs/${id}/stop`, { method: "POST" }),

  tensors: (id: string) => request<{ step: number; tensors: TensorRow[] }>(`/api/runs/${id}/tensors`),

  activations: (id: string) =>
    request<{ activations: Activation[] }>(`/api/runs/${id}/activations`),

  runs: () =>
    request<{ active: Snapshot[]; history: HistoryEntry[] }>("/api/runs"),

  benchmarks: (size = 256) =>
    request<{
      size: number;
      threads: number;
      results: BenchmarkRow[];
      torch_available: string | null;
      note: string;
    }>(`/api/benchmarks?size=${size}`),

  inspectModel: async (file: File) => {
    const body = new FormData();
    body.append("file", file);
    return request<{ metadata: Record<string, unknown>; tensors: TensorRow[]; total_elements: number }>(
      "/api/models/inspect",
      { method: "POST", body },
    );
  },
};

export function streamEvents(id: string, onEvent: (event: Record<string, unknown>) => void): EventSource {
  const source = new EventSource(`/api/runs/${id}/events`);
  source.onmessage = (message) => {
    try {
      onEvent(JSON.parse(message.data));
    } catch {
      /* ignore malformed frames */
    }
  };
  source.onerror = () => {
    source.close();
  };
  return source;
}
