"use client";

import { FixtureClient } from "../../lib/client/fixture-client";
import type { DashboardClient } from "../../lib/client/types";
import { EXPLANATION_RANGES, PREDICTION_BOUNDS, type Feature } from "../../lib/contracts/constants";
import { explanationViolations, type EligibilityViolation } from "../../lib/contracts/request";
import type { ExplanationResponse } from "../../lib/contracts/responses";
import { FEATURE_LABELS, FEATURE_UNITS } from "../../lib/features";
import { parseForm } from "../../lib/predict/form";
import { FeatureFields } from "../inputs/feature-fields";
import { useFeatureForm } from "../inputs/use-feature-form";
import { FailureMessage, describeFailure } from "../predict/failure-message";
import { CLASS_NAMES } from "../predict/prediction-result";
import { ExplanationResult } from "./explanation-result";

const defaultClient = new FixtureClient();

const hint = (feature: Feature) => {
  if (feature === "prior_injury") return "Integer indicator: 0 or 1.";
  const [min, max] = PREDICTION_BOUNDS[feature];
  const [low, high] = EXPLANATION_RANGES[feature];
  const unit = FEATURE_UNITS[feature];
  return `Explanation domain: ${low} to ${high}${unit ? ` ${unit}` : ""}. Prediction accepts ${min} to ${max}.`;
};

const list = (violations: EligibilityViolation[]) =>
  violations.map((v) => `${FEATURE_LABELS[v.feature]} (${v.min} to ${v.max})`).join("; ");

export function ExplanationWorkflow({ client = defaultClient }: { client?: Pick<DashboardClient, "explain"> }) {
  const { values, preset, errors, state, edit, choosePreset, reset, submit, register } =
    useFeatureForm<ExplanationResponse>({
      call: (request, options) => client.explain(request, options),
      eligibility: explanationViolations,
    });

  const parsed = parseForm(values);
  const outside = parsed.ok ? explanationViolations(parsed.request) : [];
  const errorCount = Object.values(errors).filter(Boolean).length;

  let announcement: string;
  switch (state.phase) {
    case "pending":
      announcement = "Looking up the fixture.";
      break;
    case "invalid":
      announcement = `${errorCount} ${errorCount === 1 ? "field needs" : "fields need"} attention.`;
      break;
    case "ineligible":
      announcement = "Not submitted: the input is valid for prediction but outside the explanation domain.";
      break;
    case "done":
      announcement =
        state.result.kind === "success"
          ? `Fixture explanation: ${CLASS_NAMES[state.result.data.prediction.decision]}.`
          : `${describeFailure(state.result).title}.`;
      break;
    default:
      announcement = state.edited
        ? "Inputs changed. The previous result was cleared."
        : "No explanation yet. Choose a preset or enter hypothetical values.";
  }

  return (
    <div className="grid gap-8 lg:grid-cols-[2fr_3fr]">
      <form onSubmit={submit} noValidate autoComplete="off" className="space-y-4 self-start" aria-label="Explanation inputs">
        <FeatureFields
          values={values}
          preset={preset}
          errors={errors}
          hint={hint}
          onEdit={edit}
          onPreset={choosePreset}
          register={register}
        />

        {outside.length > 0 && (
          <div className="rounded border border-slate-400 bg-slate-100 p-3 text-sm">
            <p className="font-semibold">Outside the explanation domain</p>
            <p>
              {list(outside)}. The input is valid for prediction, but an explanation cannot be requested for it. These
              ranges are limits of the explanation method, not recommended values.
            </p>
          </div>
        )}

        <p className="text-sm text-slate-700">Enter hypothetical values only. Nothing you enter is saved or sent anywhere.</p>

        <div className="flex flex-wrap gap-3">
          <button
            type="submit"
            disabled={state.phase === "pending"}
            className="rounded bg-slate-900 px-4 py-2 font-semibold text-white disabled:opacity-60"
          >
            Get fixture explanation
          </button>
          <button type="button" onClick={reset} className="rounded border border-slate-500 bg-white px-4 py-2 font-semibold">
            Reset
          </button>
        </div>
      </form>

      <section aria-labelledby="result-heading" className="min-w-0 space-y-3">
        <h2 id="result-heading" className="text-xl font-semibold">Result</h2>
        <p role="status" aria-label="Request status" className="text-sm text-slate-700">{announcement}</p>
        {state.phase === "done" &&
          (state.result.kind === "success" ? (
            <ExplanationResult data={state.result.data} />
          ) : (
            <FailureMessage failure={state.result} />
          ))}
      </section>
    </div>
  );
}
