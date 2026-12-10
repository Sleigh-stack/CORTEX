import * as d3 from "d3";
import { useEffect, useRef } from "react";

export type Point = { x: number; y: number };

type Props = {
  series: { name: string; color: string; points: Point[] }[];
  height?: number;
  yFormat?: (value: number) => string;
  yLabel?: string;
  xLabel?: string;
  logY?: boolean;
  yDomain?: [number, number];
};

export function LineChart({
  series,
  height = 240,
  yFormat = (v) => v.toFixed(2),
  yLabel,
  xLabel,
  logY = false,
  yDomain,
}: Props) {
  const ref = useRef<SVGSVGElement | null>(null);

  useEffect(() => {
    const svg = d3.select(ref.current);
    svg.selectAll("*").remove();
    const width = 820;
    const margin = { top: 14, right: 16, bottom: 26, left: 48 };
    const innerW = width - margin.left - margin.right;
    const innerH = height - margin.top - margin.bottom;
    const all = series.flatMap((s) => s.points);
    if (all.length === 0) {
      svg
        .append("text")
        .attr("x", width / 2)
        .attr("y", height / 2)
        .attr("text-anchor", "middle")
        .attr("font-family", "var(--mono)")
        .attr("font-size", 11)
        .attr("fill", "#5b6270")
        .text("no measurements yet");
      return;
    }

    const g = svg.append("g").attr("transform", `translate(${margin.left},${margin.top})`);
    const xExtent = d3.extent(all, (d) => d.x) as [number, number];
    const x = d3
      .scaleLinear()
      .domain(xExtent[0] === xExtent[1] ? [xExtent[0], xExtent[0] + 1] : xExtent)
      .range([0, innerW]);

    const values = all.map((d) => d.y).filter((v) => Number.isFinite(v));
    let yScale: d3.ScaleContinuousNumeric<number, number>;
    if (logY) {
      const positive = values.filter((v) => v > 0);
      const lo = positive.length ? Math.max(1e-6, d3.min(positive) as number) : 1e-6;
      const hi = positive.length ? d3.max(positive) as number : 1;
      yScale = d3
        .scaleLog()
        .domain([lo / 1.2, hi * 1.2])
        .range([innerH, 0])
        .nice();
    } else {
      const domain = yDomain ?? [d3.min(values) as number, d3.max(values) as number];
      const lo = domain[0] === domain[1] ? domain[0] - 0.5 : domain[0];
      const hi = domain[0] === domain[1] ? domain[1] + 0.5 : domain[1];
      yScale = d3.scaleLinear().domain([lo, hi]).range([innerH, 0]).nice();
    }

    // grid
    g.append("g")
      .attr("class", "grid")
      .call(
        d3
          .axisLeft(yScale)
          .ticks(5)
          .tickSize(-innerW)
          .tickFormat(() => ""),
      )
      .selectAll("line")
      .attr("class", "gridline");

    g.append("g")
      .attr("class", "axis")
      .attr("transform", `translate(0,${innerH})`)
      .call(d3.axisBottom(x).ticks(6).tickSizeOuter(0));

    g.append("g")
      .attr("class", "axis")
      .call(d3.axisLeft(yScale).ticks(5).tickFormat((v) => yFormat(Number(v))))
      .call((sel) => sel.selectAll(".tick line").remove());

    const line = d3
      .line<Point>()
      .x((d) => x(d.x))
      .y((d) => yScale(d.y))
      .curve(d3.curveLinear);

    for (const s of series) {
      if (s.points.length === 0) continue;
      g.append("path")
        .attr("d", line(s.points) ?? "")
        .attr("fill", "none")
        .attr("stroke", s.color)
        .attr("stroke-width", 1.4)
        .attr("stroke-linejoin", "round");
      const last = s.points[s.points.length - 1];
      g.append("circle")
        .attr("cx", x(last.x))
        .attr("cy", yScale(last.y))
        .attr("r", 2.2)
        .attr("fill", s.color);
    }

    if (yLabel) {
      g.append("text")
        .attr("x", 0)
        .attr("y", -4)
        .attr("font-family", "var(--mono)")
        .attr("font-size", 9)
        .attr("letter-spacing", "0.14em")
        .attr("fill", "#5b6270")
        .text(yLabel.toUpperCase());
    }
    if (xLabel) {
      g.append("text")
        .attr("x", innerW)
        .attr("y", innerH + 20)
        .attr("text-anchor", "end")
        .attr("font-family", "var(--mono)")
        .attr("font-size", 9)
        .attr("letter-spacing", "0.14em")
        .attr("fill", "#5b6270")
        .text(xLabel.toUpperCase());
    }
  }, [series, height, yFormat, yLabel, xLabel, logY, yDomain]);

  return <svg ref={ref} viewBox={`0 0 820 ${height}`} className="chart" preserveAspectRatio="xMidYMid meet" />;
}
