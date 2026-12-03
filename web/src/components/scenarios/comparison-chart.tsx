"use client";

import { Bar, BarChart, Rectangle, ReferenceLine, ResponsiveContainer, XAxis, YAxis, type BarShapeProps } from "recharts";
import type { Feature } from "../../lib/contracts/constants";
import { axisLimit, formatSigned } from "../../lib/explain/attribution";
import { FEATURE_LABELS } from "../../lib/features";
import { NEGATIVE_FILL, POSITIVE_FILL } from "../explain/attribution-chart";

export type ChartView = "paired" | "difference";

export interface ComparisonChartRow {
  feature: Feature;
  original: number;
  modified: number;
  delta: number;
}

// Series differ by lightness, outline and position (original above), not by a good/bad hue.
const SERIES = { original: "#cbd5e1", modified: "#334155" } as const;

const bar = (series: "original" | "modified" | "delta") =>
  function SeriesBar(props: BarShapeProps) {
    const row = props.payload as ComparisonChartRow;
    const value = row[series];
    const fill = series === "delta" ? (value < 0 ? NEGATIVE_FILL : POSITIVE_FILL) : SERIES[series];
    return (
      <Rectangle
        {...props}
        fill={fill}
        stroke={series === "delta" ? undefined : "#0f172a"}
        data-feature={row.feature}
        data-series={series}
        data-sign={Math.sign(value)}
      />
    );
  };

const SHAPES = { original: bar("original"), modified: bar("modified"), delta: bar("delta") };

export function ComparisonChart({ rows, view }: { rows: ComparisonChartRow[]; view: ChartView }) {
  const paired = view === "paired";
  const series = paired ? (["original", "modified"] as const) : (["delta"] as const);
  // One symmetric axis for every bar drawn; paired view uses both returned sets together.
  const limit = axisLimit(rows.flatMap((row) => series.map((key) => row[key])));
  const byFeature = new Map(rows.map((row) => [row.feature, row]));
  const height = paired ? 430 : 330;
  const lines = (row: ComparisonChartRow) =>
    paired
      ? [`orig ${formatSigned(row.original)}`, `mod ${formatSigned(row.modified)}`]
      : [formatSigned(row.delta)];
  const title = paired ? "original and modified attributions" : "attribution differences, modified minus original";

  const tick = ({ x, y, payload }: { x: number | string; y: number | string; payload: { value: Feature } }) => (
    <text x={x} y={y} textAnchor="end" fontSize={12} fill="#0f172a">
      <tspan x={x} dy={paired ? "-0.9em" : "-0.2em"}>{FEATURE_LABELS[payload.value]}</tspan>
      {lines(byFeature.get(payload.value)!).map((line) => (
        <tspan key={line} x={x} dy="1.25em" fontFamily="monospace">{line}</tspan>
      ))}
    </text>
  );

  return (
    <figure>
      <div
        role="img"
        aria-label={`Horizontal bar chart of ${title}, in logit units. ${rows
          .map((row) => `${FEATURE_LABELS[row.feature]} ${lines(row).join(" ")}`)
          .join(", ")}. The same values are in the table below.`}
        data-testid="comparison-chart"
        data-view={view}
        data-limit={limit}
      >
        <ResponsiveContainer width="100%" height={height} initialDimension={{ width: 320, height }}>
          <BarChart data={rows} layout="vertical" accessibilityLayer={false} barGap={2} margin={{ top: 4, right: 20, bottom: 24, left: 0 }}>
            <XAxis
              type="number"
              domain={[-limit, limit]}
              ticks={[-limit, 0, limit]}
              tick={{ fontSize: 12, fill: "#0f172a" }}
              label={{
                value: paired ? "Attribution (logit units)" : "Difference (logit units)",
                position: "bottom",
                fontSize: 12,
                fill: "#0f172a",
              }}
            />
            <YAxis type="category" dataKey="feature" width={150} tick={tick} tickLine={false} axisLine={false} interval={0} />
            <ReferenceLine x={0} stroke="#0f172a" strokeWidth={2} />
            {series.map((key) => (
              <Bar key={key} dataKey={key} shape={SHAPES[key]} isAnimationActive={false} barSize={paired ? 18 : 22} />
            ))}
          </BarChart>
        </ResponsiveContainer>
      </div>
      <figcaption className="text-xs text-slate-700">
        {paired
          ? "Upper light bar: original. Lower dark bar: modified. Right of zero is positive, left is negative."
          : "Modified minus original attribution. Right of zero is positive, left is negative."}{" "}
        A zero value has no bar. The axis is symmetric around zero.
      </figcaption>
    </figure>
  );
}
