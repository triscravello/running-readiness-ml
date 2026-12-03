"use client";

import { Bar, BarChart, Rectangle, ReferenceLine, ResponsiveContainer, XAxis, YAxis, type BarShapeProps } from "recharts";
import type { Feature } from "../../lib/contracts/constants";
import { axisLimit, formatSigned } from "../../lib/explain/attribution";
import { FEATURE_LABELS } from "../../lib/features";

// Blue and amber-brown: distinguishable without a good/bad meaning. Side and sign also carry it.
export const POSITIVE_FILL = "#1d4ed8";
export const NEGATIVE_FILL = "#b45309";
const HEIGHT = 330;

export interface ChartRow {
  feature: Feature;
  attribution: number;
}

function AttributionBar(props: BarShapeProps) {
  const value = (props.payload as ChartRow).attribution;
  const fill = value > 0 ? POSITIVE_FILL : value < 0 ? NEGATIVE_FILL : "#0f172a";
  return <Rectangle {...props} fill={fill} data-feature={(props.payload as ChartRow).feature} data-sign={Math.sign(value)} />;
}

export function AttributionChart({ rows }: { rows: ChartRow[] }) {
  const limit = axisLimit(rows.map((row) => row.attribution));
  const values = new Map(rows.map((row) => [row.feature, row.attribution]));
  const description = `Horizontal bar chart of signed attributions in logit units. ${rows
    .map((row) => `${FEATURE_LABELS[row.feature]} ${formatSigned(row.attribution)}`)
    .join(", ")}. The same values are in the table below.`;

  // The two-line tick keeps every name and value visible, including zero, without hover.
  const tick = ({ x, y, payload }: { x: number | string; y: number | string; payload: { value: Feature } }) => (
    <text x={x} y={y} textAnchor="end" fontSize={12} fill="#0f172a">
      <tspan x={x} dy="-0.2em">{FEATURE_LABELS[payload.value]}</tspan>
      <tspan x={x} dy="1.25em" fontFamily="monospace">{formatSigned(values.get(payload.value)!)}</tspan>
    </text>
  );

  return (
    <figure>
      <div role="img" aria-label={description} data-testid="attribution-chart" data-limit={limit}>
        <ResponsiveContainer width="100%" height={HEIGHT} initialDimension={{ width: 320, height: HEIGHT }}>
          <BarChart data={rows} layout="vertical" accessibilityLayer={false} margin={{ top: 4, right: 20, bottom: 24, left: 0 }}>
            <XAxis
              type="number"
              domain={[-limit, limit]}
              ticks={[-limit, 0, limit]}
              tick={{ fontSize: 12, fill: "#0f172a" }}
              label={{ value: "Attribution (logit units)", position: "bottom", fontSize: 12, fill: "#0f172a" }}
            />
            <YAxis type="category" dataKey="feature" width={150} tick={tick} tickLine={false} axisLine={false} interval={0} />
            <ReferenceLine x={0} stroke="#0f172a" strokeWidth={2} />
            {/* No animation, which also satisfies reduced-motion preferences. */}
            <Bar dataKey="attribution" shape={AttributionBar} isAnimationActive={false} barSize={22} />
          </BarChart>
        </ResponsiveContainer>
      </div>
      <figcaption className="text-xs text-slate-700">
        Right of zero: positive. Left of zero: negative. The axis is symmetric around zero.
      </figcaption>
    </figure>
  );
}
