"use client";

import { COMPARISON_PRESETS, type ComparisonPresetId } from "../../fixtures/presets";
import { FixtureClient } from "../../lib/client/fixture-client";
import type { DashboardClient } from "../../lib/client/types";
import { EXPLANATION_RANGES, PREDICTION_BOUNDS, SCENARIOS, type Feature } from "../../lib/contracts/constants";
import { hasRepeatedEntries } from "../../lib/compare/ordering";
import { explanationViolations } from "../../lib/contracts/request";
import { FEATURE_LABELS, FEATURE_UNITS } from "../../lib/features";
import { parseForm } from "../../lib/predict/form";
import { FeatureFields } from "../inputs/feature-fields";
import { FailureMessage, describeFailure } from "../predict/failure-message";
import { ComparisonResult } from "./comparison-result";
import { useComparisonForm, type Scenario } from "./use-comparison-form";

const PAIR_LABELS: Record<ComparisonPresetId, string> = {
  small_change: "Small change: class 0 to class 0, small change",
  decision_change: "Decision change: class 0 to class 1",
  identical: "Identical: near the threshold twice",
};
const NAMES: Record<Scenario, "Original" | "Modified"> = { original: "Original", modified: "Modified" };
const defaultClient = new FixtureClient();
const secondary = "rounded border border-slate-500 bg-white px-4 py-2 font-semibold";

const hint = (feature: Feature) => {
  if (feature === "prior_injury") return "Integer indicator: 0 or 1.";
  const [min, max] = PREDICTION_BOUNDS[feature];
  const [low, high] = EXPLANATION_RANGES[feature];
  const unit = FEATURE_UNITS[feature];
  return `Explanation domain: ${low} to ${high}${unit ? ` ${unit}` : ""}. Prediction accepts ${min} to ${max}.`;
};

export function ComparisonWorkflow({ client = defaultClient }: { client?: Pick<DashboardClient, "compare"> }) {
  const { sides, state, edit, choosePreset, choosePair, copy, swap, reset, submit, register } = useComparisonForm(client);

  const pair = (Object.keys(COMPARISON_PRESETS) as ComparisonPresetId[]).find(
    (id) => COMPARISON_PRESETS[id][0] === sides.original.preset && COMPARISON_PRESETS[id][1] === sides.modified.preset,
  );

  const malformedRanking =
    state.phase === "done" && state.result.kind === "success" && hasRepeatedEntries(state.result.data.ranking);

  let announcement: string;
  switch (state.phase) {
    case "pending":
      announcement = "Looking up the fixture.";
      break;
    case "invalid":
      announcement = `Not submitted: ${state.scenarios.map((s) => `${s} input is invalid`).join(" and ")}.`;
      break;
    case "ineligible": {
      const outside = SCENARIOS.filter((s) => state.violations.some((v) => v.scenario === s));
      announcement = `Not submitted: ${outside.join(" and ")} input is outside the explanation domain.`;
      break;
    }
    case "done":
      announcement = malformedRanking
        ? "Comparison not shown: the response ranking is malformed."
        : state.result.kind === "success"
          ? `Fixture comparison shown. Class transition: ${state.result.data.differences.decision.transition}.`
          : `${describeFailure(state.result).title}.`;
      break;
    default:
      announcement = state.edited
        ? "Inputs changed. The previous result was cleared."
        : "No comparison yet. Choose a supported pair or enter hypothetical values.";
  }

  return (
    <div className="space-y-8">
      <form onSubmit={submit} noValidate autoComplete="off" className="space-y-4" aria-label="Comparison inputs">
        <div className="max-w-xl">
          <label htmlFor="pair" className="font-medium">Supported fixture pair</label>
          <select
            id="pair"
            value={pair ?? ""}
            onChange={(event) => choosePair(event.target.value as ComparisonPresetId | "")}
            className="mt-1 block w-full rounded border border-slate-500 bg-white px-3 py-2 text-base"
          >
            <option value="">Custom or unsupported combination</option>
            {(Object.keys(PAIR_LABELS) as ComparisonPresetId[]).map((id) => (
              <option key={id} value={id}>{PAIR_LABELS[id]}</option>
            ))}
          </select>
          <p className="mt-1 text-sm text-slate-700">Order matters: a reversed pair has no fixture.</p>
        </div>

        <div className="grid gap-4 md:grid-cols-2">
          {SCENARIOS.map((scenario) => {
            const side = sides[scenario];
            const parsed = parseForm(side.values);
            const outside = parsed.ok ? explanationViolations(parsed.request) : [];
            return (
              <fieldset key={scenario} className="min-w-0 space-y-4 rounded-lg border border-slate-300 p-3 sm:p-4">
                <legend className="px-1 text-lg font-semibold">{NAMES[scenario]} scenario</legend>
                <FeatureFields
                  scope={NAMES[scenario]}
                  values={side.values}
                  preset={side.preset}
                  errors={side.errors}
                  hint={hint}
                  onEdit={(feature, text) => edit(scenario, feature, text)}
                  onPreset={(id) => choosePreset(scenario, id)}
                  register={register(scenario)}
                />
                {outside.length > 0 && (
                  <p className="rounded border border-slate-400 bg-slate-100 p-3 text-sm">
                    <strong>{NAMES[scenario]} is outside the explanation domain:</strong>{" "}
                    {outside.map((v) => `${FEATURE_LABELS[v.feature]} (${v.min} to ${v.max})`).join("; ")}. These are
                    limits of the explanation method, not recommended values.
                  </p>
                )}
              </fieldset>
            );
          })}
        </div>

        <p className="text-sm text-slate-700">Enter hypothetical values only. Nothing you enter is saved or sent anywhere.</p>
        <div className="flex flex-wrap gap-3">
          <button
            type="submit"
            disabled={state.phase === "pending"}
            className="rounded bg-slate-900 px-4 py-2 font-semibold text-white disabled:opacity-60"
          >
            Compare fixtures
          </button>
          <button type="button" onClick={copy} className={secondary}>Copy original to modified</button>
          <button type="button" onClick={swap} className={secondary}>Swap scenarios</button>
          <button type="button" onClick={reset} className={secondary}>Reset</button>
        </div>
      </form>

      <section aria-labelledby="result-heading" className="min-w-0 space-y-3">
        <h2 id="result-heading" className="text-xl font-semibold">Result</h2>
        <p role="status" aria-label="Request status" className="text-sm text-slate-700">{announcement}</p>
        {malformedRanking && (
          <div className="rounded-lg border-2 border-slate-400 bg-white p-4">
            <h3 className="font-semibold">Malformed ranking</h3>
            <p className="mt-1 text-sm text-slate-700">
              The response ranks a feature more than once. Nothing is shown, and the ranking is not corrected.
            </p>
          </div>
        )}
        {state.phase === "done" &&
          !malformedRanking &&
          (state.result.kind === "success" ? (
            <ComparisonResult data={state.result.data} />
          ) : (
            <FailureMessage failure={state.result} />
          ))}
      </section>
    </div>
  );
}
