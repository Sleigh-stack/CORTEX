export type Preset = {
  id: string;
  name: string;
  description: string;
  dataset: string;
  defaults: Record<string, number | string>;
  limits: Record<string, number[]>;
};

export type Metric = {
  step: number;
  loss: number;
  accuracy: number | null;
  grad_norm: number;
  lr: number;
  elapsed: number;
  cpu_percent?: number;
  rss_mb?: number;
  tensor_bytes?: number;
};

export type GraphNode = { id: number; op: string; shape: number[]; leaf: boolean };
export type GraphEdge = { from: number; to: number };

export type ArchitectureRow = { name: string; op: string; detail: string };

export type Snapshot = {
  id: string;
  config: Record<string, number | string>;
  status: string;
  error: string | null;
  step: number;
  steps: number;
  loss: number | null;
  accuracy: number | null;
  grad_norm: number | null;
  history: Metric[];
  telemetry: {
    cpu_percent?: number;
    rss_mb?: number;
    tensor_bytes?: number;
    peak_tensor_bytes?: number;
    live_buffers?: number;
    engine_threads?: number;
    hardware_threads?: number;
  };
  graph: { nodes: GraphNode[]; edges: GraphEdge[] };
  architecture: ArchitectureRow[];
  parameters: number;
  sample: string;
  dataset: string;
  export_ready: boolean;
};

export type TensorRow = {
  name: string;
  shape: number[];
  elements: number;
  mean: number;
  std: number;
  min: number;
  max: number;
  grad_norm: number | null;
  histogram: number[];
  grad_histogram: number[] | null;
};

export type Activation = {
  name: string;
  shape: number[];
  image?: number[][];
  sample?: number[][];
  histogram: number[];
  mean?: number;
  std?: number;
};

export type BenchmarkRow = {
  op: string;
  cortex_ms: number;
  numpy_ms: number;
  cortex_gflops: number | null;
  numpy_gflops: number | null;
};

export type HistoryEntry = {
  id: string;
  preset: string;
  status: string;
  steps: number;
  loss: number | null;
  accuracy: number | null;
  parameters: number;
  duration: number;
  finished_at: number;
};
