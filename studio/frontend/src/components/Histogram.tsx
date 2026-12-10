import * as d3 from "d3";
import { useEffect, useRef } from "react";

type Props = {
  values: number[];
  height?: number;
  color?: string;
  label?: string;
};

export function Histogram({ values, height = 110, color = "#8f7bff", label }: Props) {
  const ref = useRef<SVGSVGElement | null>(null);

  useEffect(() => {
    const svg = d3.select(ref.current);
    svg.selectAll("*").remove();
    if (values.length === 0) return;
    const width = 360;
    const margin = { top: 10, right: 8, bottom: 8, left: 8 };
    const innerW = width - margin.left - margin.right;
    const innerH = height - margin.top - margin.bottom;
    const max = d3.max(values) ?? 1;
    const x = d3.scaleBand().domain(values.map((_, i) => String(i))).range([0, innerW]).paddingInner(0.14);
    const y = d3.scaleLinear().domain([0, max === 0 ? 1 : max]).range([innerH, 0]);

    const g = svg.append("g").attr("transform", `translate(${margin.left},${margin.top})`);
    g.selectAll("rect")
      .data(values)
      .join("rect")
      .attr("x", (_, i) => x(String(i)) ?? 0)
      .attr("y", (d) => y(d))
      .attr("width", x.bandwidth())
      .attr("height", (d) => innerH - y(d))
      .attr("fill", color)
      .attr("opacity", 0.72);

    if (label) {
      g.append("text")
        .attr("x", 0)
        .attr("y", -2)
        .attr("font-family", "var(--mono)")
        .attr("font-size", 9)
        .attr("letter-spacing", "0.12em")
        .attr("fill", "#5b6270")
        .text(label.toUpperCase());
    }
  }, [values, height, color, label]);

  return <svg ref={ref} viewBox={`0 0 360 ${height}`} className="chart" preserveAspectRatio="xMidYMid meet" />;
}
