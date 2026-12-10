import { useMemo } from "react";
import type { Snapshot } from "../types";
import { formatShape, shortOp } from "../utils/format";

type Props = { run: Snapshot | null };

const NODE_W = 150;
const NODE_H = 34;
const COL_GAP = 46;
const ROW_GAP = 14;

export function GraphPanel({ run }: Props) {
  const layout = useMemo(() => {
    if (!run || run.graph.nodes.length === 0) return null;
    const { nodes, edges } = run.graph;
    // Edges point from an input to the operation that consumes it. Walking
    // them backwards from the output gives the depth of each producer.
    const producers = new Map<number, number[]>();
    for (const edge of edges) {
      if (!producers.has(edge.to)) producers.set(edge.to, []);
      producers.get(edge.to)!.push(edge.from);
    }
    const root = nodes[0].id;
    const depth = new Map<number, number>([[root, 0]]);
    const order: number[] = [root];
    for (let index = 0; index < order.length; index += 1) {
      const id = order[index];
      for (const parent of producers.get(id) ?? []) {
        const next = (depth.get(id) ?? 0) + 1;
        if ((depth.get(parent) ?? -1) < next) {
          depth.set(parent, next);
          order.push(parent);
        }
      }
    }
    for (const node of nodes) if (!depth.has(node.id)) depth.set(node.id, 0);

    const columns = new Map<number, number[]>();
    for (const node of nodes) {
      const d = depth.get(node.id) ?? 0;
      if (!columns.has(d)) columns.set(d, []);
      columns.get(d)!.push(node.id);
    }
    const depthCount = Math.max(...Array.from(columns.keys())) + 1;
    const widest = Math.max(...Array.from(columns.values()).map((ids) => ids.length));
    const width = 40 + depthCount * NODE_W + (depthCount - 1) * COL_GAP + 40;
    const height = Math.max(300, 60 + widest * (NODE_H + ROW_GAP));
    const positions = new Map<number, { x: number; y: number }>();
    for (const [d, ids] of columns) {
      const columnHeight = ids.length * (NODE_H + ROW_GAP) - ROW_GAP;
      const top = (height - columnHeight) / 2;
      ids.forEach((id, index) => {
        positions.set(id, {
          x: 40 + (depthCount - 1 - d) * (NODE_W + COL_GAP) + NODE_W / 2,
          y: top + index * (NODE_H + ROW_GAP) + NODE_H / 2,
        });
      });
    }
    return { nodes, edges, positions, width, height };
  }, [run]);

  if (!layout) {
    return (
      <div className="empty">
        Start a run to capture the live autograd graph.
        <br />
        The graph is read from the engine's recorded gradient functions.
      </div>
    );
  }

  return (
    <div className="panel">
      <div className="panel-head">
        <span className="title">Computational graph</span>
        <span className="hint">
          {layout.nodes.length} nodes / {layout.edges.length} edges
        </span>
      </div>
      <div className="panel-body">
        <div className="legend" style={{ marginBottom: 12 }}>
          <span><span className="swatch" style={{ background: "#8f7bff" }} />output</span>
          <span><span className="swatch" style={{ background: "#1b1f27", border: "1px solid #2a3140" }} />operation</span>
          <span><span className="swatch" style={{ background: "#10141b", border: "1px solid #2a3140" }} />parameter</span>
          <span>right to left: forward order</span>
        </div>
        <div style={{ overflowX: "auto", overflowY: "hidden", border: "1px solid var(--line-soft)", background: "#080a0d" }}>
        <div className="graph-scroll">
        <svg
          width={layout.width}
          height={layout.height}
          viewBox={`0 0 ${layout.width} ${layout.height}`}
          style={{ display: "block" }}
        >
          {layout.edges.map((edge, index) => {
            const from = layout.positions.get(edge.from);
            const to = layout.positions.get(edge.to);
            if (!from || !to) return null;
            const startX = from.x + NODE_W / 2;
            const endX = to.x - NODE_W / 2;
            return (
              <path
                key={index}
                className="graph-edge"
                d={`M${startX},${from.y} C${(startX + endX) / 2},${from.y} ${(startX + endX) / 2},${to.y} ${endX},${to.y}`}
              />
            );
          })}
          {layout.nodes.map((node, index) => {
            const position = layout.positions.get(node.id);
            if (!position) return null;
            const isOutput = index === 0;
            const label = shortOp(node.op);
            const shape = formatShape(node.shape);
            return (
              <g
                key={node.id}
                className={`graph-node ${node.leaf ? "leaf" : ""} ${isOutput ? "output" : ""}`}
                transform={`translate(${position.x - NODE_W / 2},${position.y - NODE_H / 2})`}
              >
                <rect width={NODE_W} height={NODE_H} />
                <text x={9} y={14} fill={isOutput ? "#cfc6ff" : "#9aa2ae"}>
                  {label.length > 20 ? `${label.slice(0, 19)}…` : label}
                </text>
                <text x={9} y={26} fill="#5b6270">
                  {shape.length > 22 ? `${shape.slice(0, 21)}…` : shape}
                </text>
              </g>
            );
          })}
        </svg>
        </div>
        </div>
        <div className="mono dim" style={{ fontSize: 10, marginTop: 10 }}>
          Captured from the last measured forward pass. Nodes are the engine's gradient functions; edges show how
          gradients flow backwards.
        </div>
      </div>
    </div>
  );
}
