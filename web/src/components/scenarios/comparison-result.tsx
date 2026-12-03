"use client";

import { Fragment, useState } from "react";
import { FEATURES } from "../../lib/contracts/constants";
import type { ComparisonResponse } from "../../lib/contracts/responses";
import { orderByRanking, type ComparisonOrder } from "../../lib/compare/ordering";
import { formatSigned } from "../../lib/explain/attribution";
import { FEATURE_LABELS } from "../../lib/features";
import { formatPair } from "../../lib/predict/format";
import { BaselineSection } from "../explain/explanation-result";
import { CLASS_NAMES } from "../predict/prediction-result";
import { ComparisonChart, type ChartView } from "./comparison-chart";

const card = "min-w-0 space-y-3 rounded-lg border border-slate-200 bg-white p-3 sm:p-4";
const select = "mt-1 block w-full rounded border border-slate-500 bg-white px-3 py-2 text-base";
const table = "w-full table-fixed border-collapse text-left text-xs sm:text-sm";
const cell = "px-1 py-2 align-top break-words sm:px-2";
const number = `${cell} font-mono break-all`;

/** Lets long identifiers wrap at underscores without changing their text. */
const Code = ({ children }: { children: string }) =>
  children.split("_").map((part, index) => (
    <Fragment key={index}>
      {index > 0 && <>_<wbr /></>}
      {part}
    </Fragment>
  ));

const inputDelta = (value: number) => (value === 0 ? "0" : `${value > 0 ? "+" : ""}${Number(value.toPrecision(12))}`);
const exact = (value: number) => (value === 0 ? "0" : value.toExponential(3));

interface TableProps {
  caption: string;
  head: string[];
  rows: [React.ReactNode, ...React.ReactNode[]][];
  /** For identifier cells, which wrap only at their own break points. */
  words?: boolean;
}

function Table({ caption, head, rows, words }: TableProps) {
  return (
    <table className={table}>
      <caption className="sr-only">{caption}</caption>
      <thead>
        <tr className="border-b border-slate-400">
          {head.map((title, index) => (
            <th key={title} scope="col" className={`${cell} ${index === 0 ? (words ? "w-[28%] max-[359px]:w-[23%]" : "w-[31%]") : ""}`}>{title}</th>
          ))}
        </tr>
      </thead>
      <tbody>
        {rows.map(([name, ...values], index) => (
          <tr key={index} className="border-b border-slate-200">
            <th scope="row" className={`${cell} font-medium ${words ? "max-[359px]:text-[0.625rem]" : ""}`}>{name}</th>
            {values.map((value, column) => (
              <td key={column} className={words ? "px-0.5 py-2 align-top font-mono max-[359px]:text-[0.625rem] sm:px-2" : number}>{value}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export function ComparisonResult({ data }: { data: ComparisonResponse }) {
  const [view, setView] = useState<ChartView>("paired");
  const [order, setOrder] = useState<ComparisonOrder>("canonical");
  const { shared, original, modified, differences, features, ranking, interpretation_policy: policy } = data;
  const limit = policy.materiality_threshold_logit;

  const [originalProbability, originalThreshold] = formatPair(original.prediction.probability, shared.threshold);
  const [modifiedProbability, modifiedThreshold] = formatPair(modified.prediction.probability, shared.threshold);
  const threshold = originalThreshold.length >= modifiedThreshold.length ? originalThreshold : modifiedThreshold;

  // Ranked order is offered for differences only: the response ranks differences, not attributions.
  const rows = orderByRanking(features, ranking, view === "difference" ? order : "canonical");
  const rank = (feature: (typeof features)[number]["feature"]) => {
    const index = ranking.indexOf(feature);
    return index < 0 ? "Unranked" : `Rank ${index + 1}`;
  };
  const name = (feature: (typeof features)[number]["feature"]) => (
    <>
      {FEATURE_LABELS[feature]}
      <span className="block font-normal text-slate-700">{rank(feature)}</span>
    </>
  );

  return (
    <div className="space-y-4">
      <section aria-labelledby="summary-heading" className={`${card} border-t-4 border-t-lime-500`}>
        <p className="inline-block rounded bg-amber-100 px-2 py-0.5 text-xs font-semibold uppercase text-amber-950">
          Synthetic fixture, not live inference
        </p>
        <h3 id="summary-heading" className="font-semibold">Summary</h3>
        <Table
          caption="Model outputs by scenario"
          head={["Output", "Original", "Modified", "Modified − original"]}
          rows={[
            ["Positive-class probability", originalProbability, modifiedProbability, formatSigned(differences.probability)],
            ["Output logit", formatSigned(original.prediction.logit), formatSigned(modified.prediction.logit), formatSigned(differences.logit)],
            ["Class", String(original.prediction.decision), String(modified.prediction.decision), "—"],
            ["Decision margin (logit)", formatSigned(original.prediction.decision_margin), formatSigned(modified.prediction.decision_margin), "—"],
          ]}
        />
        <ul className="space-y-1 text-sm break-words">
          <li>Original: {CLASS_NAMES[original.prediction.decision]}</li>
          <li>Modified: {CLASS_NAMES[modified.prediction.decision]}</li>
          <li>Class transition: <span className="font-mono">{differences.decision.transition}</span></li>
          <li>Returned decision threshold: <span className="font-mono">{threshold}</span></li>
          <li>
            Changed inputs:{" "}
            {differences.changed_features.map((feature) => FEATURE_LABELS[feature]).join(", ") || "none"}
          </li>
        </ul>
        <p className="text-sm text-slate-700">
          Probability and overall logit differences are plain signed numbers: the policy gives them no materiality label.
          Neither class establishes health or readiness, and neither is a training instruction.
        </p>
      </section>

      <section aria-labelledby="inputs-heading" className={card}>
        <h3 id="inputs-heading" className="font-semibold">Input changes</h3>
        <p className="text-sm text-slate-700">Raw input values and returned differences. These are not attributions.</p>
        <Table
          caption="Input values by feature"
          head={["Feature", "Original", "Modified", "Input differ\u00adence"]}
          rows={features.map((row) => [
            FEATURE_LABELS[row.feature],
            row.input.original,
            row.input.modified,
            inputDelta(row.input.delta),
          ])}
        />
      </section>

      <section aria-labelledby="attribution-heading" className={card}>
        <h3 id="attribution-heading" className="font-semibold">Attributions</h3>
        <p className="text-sm text-slate-700">
          Signed contributions in logit units relative to the baseline. A change describes a difference in model behaviour,
          not a causal effect or a change in recovery probability.
        </p>
        <div className="grid gap-3 sm:grid-cols-2">
          <div>
            <label htmlFor="view" className="text-sm font-medium">Chart view</label>
            <select id="view" value={view} onChange={(e) => setView(e.target.value as ChartView)} className={select}>
              <option value="paired">Original and modified</option>
              <option value="difference">Attribution differences</option>
            </select>
          </div>
          {view === "difference" && (
            <div>
              <label htmlFor="order" className="text-sm font-medium">Display order</label>
              <select id="order" value={order} onChange={(e) => setOrder(e.target.value as ComparisonOrder)} className={select}>
                <option value="canonical">Canonical feature order</option>
                <option value="ranked">Returned ranking</option>
              </select>
            </div>
          )}
        </div>
        <p className="text-sm text-slate-700">
          {ranking.length === 0
            ? "No features are ranked: the response reports no non-negligible attribution difference."
            : `${ranking.length} of ${FEATURES.length} features are ranked by the response. Unranked features follow in canonical order.`}
        </p>
        <ComparisonChart
          view={view}
          rows={rows.map((row) => ({ feature: row.feature, ...row.attribution }))}
        />
        <Table
          caption="Attributions by feature"
          head={["Feature", "Original", "Modified", "Differ\u00adence"]}
          rows={rows.map((row) => [
            name(row.feature),
            formatSigned(row.attribution.original),
            formatSigned(row.attribution.modified),
            formatSigned(row.attribution.delta),
          ])}
        />
        <h4 className="text-sm font-semibold">Returned direction labels</h4>
        <p className="text-sm text-slate-700">
          Policy <span className="font-mono break-all">{policy.version}</span> applies only to original attributions,
          modified attributions and attribution differences, in logit units: above +{limit} is toward_class_1, below
          −{limit} is toward_class_0, otherwise negligible (exactly +{limit} and −{limit} are negligible). Labels describe
          model attribution behaviour, not physiological significance or advice.
        </p>
        <Table
          caption="Direction labels by feature"
          words
          head={["Feature", "Original", "Modified", "Differ\u00adence"]}
          rows={rows.map((row) => [
            FEATURE_LABELS[row.feature],
            <Code key="o">{row.original_direction}</Code>,
            <Code key="m">{row.modified_direction}</Code>,
            <Code key="d">{row.delta_direction}</Code>,
          ])}
        />
      </section>

      <BaselineSection baseline={shared.baseline} />

      <section aria-labelledby="completeness-heading" className={card}>
        <h3 id="completeness-heading" className="font-semibold">Numerical diagnostics</h3>
        <p className="text-sm text-slate-700">
          Per scenario, the documented tolerance is: absolute residual &le; {shared.completeness_tolerance.absolute} +{" "}
          {shared.completeness_tolerance.relative} × absolute logit difference from the baseline.
        </p>
        <Table
          caption="Completeness by scenario"
          head={["Diagnostic", "Original", "Modified"]}
          rows={[
            ["Logit minus baseline", original.completeness.target_difference, modified.completeness.target_difference],
            ["Attribution sum", original.completeness.attribution_sum, modified.completeness.attribution_sum],
            ["Residual", exact(original.completeness.residual), exact(modified.completeness.residual)],
            ["Allowed residual", original.completeness.allowed_residual, modified.completeness.allowed_residual],
          ]}
        />
        <Table
          caption="Completeness of the difference"
          head={["Difference diagnostic", "Value"]}
          rows={[
            ["Logit difference", data.completeness_of_difference.logit_difference],
            ["Sum of attribution differences", data.completeness_of_difference.attribution_delta_sum],
            ["Residual", exact(data.completeness_of_difference.residual)],
            ["Residual bound", data.completeness_of_difference.residual_bound],
          ]}
        />
        <p className="text-sm text-slate-700">
          The response has no pass or fail field. These numerical properties do not establish accuracy, generalization,
          causal validity or medical usefulness.
        </p>
      </section>

      <section aria-labelledby="method-heading" className={card}>
        <h3 id="method-heading" className="font-semibold">Method and synthetic metadata</h3>
        <ul className="text-sm break-words">
          <li>Schema: {data.schema_version}</li>
          <li>Method: {shared.method.name}, {shared.method.integration}, {shared.method.n_steps} steps</li>
          <li>Library field: {shared.method.library} {shared.method.library_version} (nothing ran)</li>
          <li>Units: {shared.units}</li>
          <li>Approach: {shared.selected_approach}</li>
          <li>Model notice: {shared.model.model_notice}</li>
        </ul>
        <h4 className="text-sm font-semibold">Interpretation notices</h4>
        <ul className="list-disc space-y-1 pl-5 text-sm text-slate-700">
          {data.notices.map((notice) => (
            <li key={notice}>{notice}</li>
          ))}
        </ul>
      </section>
    </div>
  );
}
