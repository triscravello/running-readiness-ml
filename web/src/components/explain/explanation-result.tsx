"use client";

import { useState } from "react";
import { FEATURES, type Feature } from "../../lib/contracts/constants";
import type { ExplanationResponse } from "../../lib/contracts/responses";
import { directionText, formatSigned, orderRows, type DisplayOrder } from "../../lib/explain/attribution";
import { FEATURE_LABELS } from "../../lib/features";
import { formatPair } from "../../lib/predict/format";
import { CLASS_NAMES } from "../predict/prediction-result";
import { AttributionChart } from "./attribution-chart";

const card = "space-y-3 rounded-lg border border-slate-200 bg-white p-3 sm:p-4";
const select = "mt-1 block w-full rounded border border-slate-500 bg-white px-3 py-2 text-base";
const cell = "px-1 py-2 align-top sm:px-2";
const exact = (value: number) => (value === 0 ? "0" : value.toExponential(3));

export function Numbers({ items }: { items: [string, string][] }) {
  return (
    <dl className="grid grid-cols-2 gap-3 text-sm">
      {items.map(([term, value]) => (
        <div key={term}>
          <dt className="text-slate-700">{term}</dt>
          <dd className="font-mono break-all">{value}</dd>
        </div>
      ))}
    </dl>
  );
}

export function BaselineSection({ baseline }: { baseline: ExplanationResponse["baseline"] }) {
  return (
    <section aria-labelledby="baseline-heading" className={card}>
      <h3 id="baseline-heading" className="font-semibold">Baseline {baseline.id}</h3>
      <p className="text-sm text-slate-700">
        The baseline is a zero vector in standardized feature space, which corresponds to the development-feature means
        in raw space. It is not a raw all-zero input, and it is not an ideal or healthy runner. Its fractional prior
        injury value is a reference mean, not a fractional injury state.
      </p>
      <p className="text-sm font-semibold">
        The numbers below are synthetic fixture values, not verified historical training statistics.
      </p>
      <table className="w-full table-fixed border-collapse text-left text-xs sm:text-sm">
        <caption className="sr-only">Baseline values by feature</caption>
        <thead>
          <tr className="border-b border-slate-400">
            <th scope="col" className={`${cell} w-1/2`}>Feature</th>
            <th scope="col" className={cell}>Raw value</th>
            <th scope="col" className={cell}>Standard&shy;ized</th>
          </tr>
        </thead>
        <tbody>
          {FEATURES.map((feature) => (
            <tr key={feature} className="border-b border-slate-200">
              <th scope="row" className={`${cell} font-medium`}>{FEATURE_LABELS[feature]}</th>
              <td className={`${cell} font-mono break-all`}>{baseline.raw_values[feature]}</td>
              <td className={`${cell} font-mono`}>{baseline.standardized_values[feature]}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <Numbers items={[["Baseline logit", formatSigned(baseline.logit)], ["Baseline probability", String(baseline.probability)]]} />
      <p className="text-xs break-words text-slate-700">{baseline.prior_injury_note}</p>
    </section>
  );
}

export function ExplanationResult({ data }: { data: ExplanationResponse }) {
  const [order, setOrder] = useState<DisplayOrder>("canonical");
  const [detail, setDetail] = useState<Feature>(FEATURES[0]);
  const { prediction, baseline, completeness, method, model } = data;
  const [probability, threshold] = formatPair(prediction.probability, prediction.threshold);
  const rows = orderRows(data.attributions, order);
  const selected = data.attributions.find((row) => row.feature === detail)!;

  return (
    <div className="space-y-4">
      <section aria-labelledby="summary-heading" className={`${card} border-t-4 border-t-lime-500`}>
        <p className="inline-block rounded bg-amber-100 px-2 py-0.5 text-xs font-semibold uppercase text-amber-950">
          Synthetic fixture, not live inference
        </p>
        <h3 id="summary-heading" className="font-semibold">Summary</h3>
        <p className="text-lg font-bold break-words">{CLASS_NAMES[prediction.decision]}</p>
        <p className="text-sm text-slate-700">
          A classifier output only. Neither class establishes health or readiness, and neither is a training instruction.
        </p>
        <Numbers
          items={[
            ["Positive-class probability", probability],
            ["Decision threshold", threshold],
            ["Output logit", formatSigned(prediction.logit)],
            ["Baseline logit", formatSigned(baseline.logit)],
          ]}
        />
      </section>

      <section aria-labelledby="attribution-heading" className={card}>
        <h3 id="attribution-heading" className="font-semibold">Signed attributions</h3>
        <p className="text-sm text-slate-700">
          A positive attribution contributes toward the positive-class logit relative to the baseline; a negative one
          contributes away from it. Attributions are in logit units, not probabilities, and magnitude is not causal
          importance.
        </p>
        <div>
          <label htmlFor="order" className="text-sm font-medium">Display order</label>
          <select id="order" value={order} onChange={(e) => setOrder(e.target.value as DisplayOrder)} className={select}>
            <option value="canonical">Canonical feature order</option>
            <option value="magnitude">Largest magnitude first</option>
          </select>
          {order === "magnitude" && (
            <p className="mt-1 text-xs text-slate-700">
              Sorted here for display. The response contains no ranking. Ties keep canonical order.
            </p>
          )}
        </div>
        <AttributionChart rows={rows} />

        <table className="w-full table-fixed border-collapse text-left text-xs sm:text-sm">
          <caption className="sr-only">Attribution by feature</caption>
          <thead>
            <tr className="border-b border-slate-400">
              <th scope="col" className={`${cell} w-[34%] max-[359px]:w-[28%]`}>Feature</th>
              <th scope="col" className={cell}>Sub&shy;mitted value</th>
              <th scope="col" className={cell}>Stan&shy;dard&shy;ized value</th>
              <th scope="col" className={cell}>Attribu&shy;tion (logit)</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.feature} className="border-b border-slate-200">
                <th scope="row" className={`${cell} font-medium`}>{FEATURE_LABELS[row.feature]}</th>
                <td className={`${cell} font-mono break-all max-[359px]:px-0.5 max-[359px]:text-[0.625rem]`}>{row.value}</td>
                <td className={`${cell} font-mono break-all`}>{formatSigned(row.standardized_value)}</td>
                <td className={`${cell} font-mono break-all`}>{formatSigned(row.attribution)}</td>
              </tr>
            ))}
          </tbody>
        </table>

        <div>
          <label htmlFor="detail" className="text-sm font-medium">Feature detail</label>
          <select id="detail" value={detail} onChange={(e) => setDetail(e.target.value as Feature)} className={select}>
            {FEATURES.map((feature) => (
              <option key={feature} value={feature}>{FEATURE_LABELS[feature]}</option>
            ))}
          </select>
          <p role="status" aria-label="Selected feature" className="mt-2 text-sm break-words">
            {FEATURE_LABELS[selected.feature]}: submitted {selected.value}, standardized{" "}
            {formatSigned(selected.standardized_value)}, attribution {formatSigned(selected.attribution)} logit.{" "}
            {directionText(selected.attribution)}.
          </p>
        </div>
      </section>

      <BaselineSection baseline={baseline} />

      <section aria-labelledby="completeness-heading" className={card}>
        <h3 id="completeness-heading" className="font-semibold">Numerical completeness</h3>
        <p className="text-sm text-slate-700">
          The attributions should sum to approximately the output logit minus the baseline logit. The documented tolerance
          is: absolute residual &le; {completeness.tolerance.absolute} + {completeness.tolerance.relative} × absolute logit
          difference.
        </p>
        <Numbers
          items={[
            ["Output logit", String(prediction.logit)],
            ["Baseline logit", String(baseline.logit)],
            ["Logit difference", String(completeness.target_difference)],
            ["Attribution sum", String(completeness.attribution_sum)],
            ["Residual", exact(completeness.residual)],
            ["Allowed residual", String(completeness.allowed_residual)],
          ]}
        />
        <p className="text-sm text-slate-700">
          These are the values in the response, which has no pass or fail field. Completeness is a numerical property of
          the calculation. It does not establish accuracy, generalization, causal validity or medical usefulness.
        </p>
      </section>

      <section aria-labelledby="method-heading" className={card}>
        <h3 id="method-heading" className="font-semibold">Method and synthetic metadata</h3>
        <ul className="text-sm break-words">
          <li>Method: {method.name}, {method.integration}, {method.n_steps} steps, target {method.target}</li>
          <li>Library field: {method.library} {method.library_version} (nothing ran)</li>
          <li>Units: {data.units}</li>
          <li>Approach: {model.selected_approach}</li>
          <li>Evidence scope: {model.evidence_scope}</li>
          <li>Model notice: {model.model_notice}</li>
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
