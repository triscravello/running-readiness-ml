"use client";

import { useEffect, useRef, useState, type FormEvent } from "react";
import { PRESET_INPUTS, type PresetId } from "../../fixtures/presets";
import { FixtureClient } from "../../lib/client/fixture-client";
import type { ClientResult, DashboardClient } from "../../lib/client/types";
import { EXPLANATION_RANGES, FEATURES, PREDICTION_BOUNDS, type Feature } from "../../lib/contracts/constants";
import { explanationViolations, type PredictionRequest } from "../../lib/contracts/request";
import type { PredictionResponse } from "../../lib/contracts/responses";
import { FEATURE_LABELS } from "../../lib/features";
import { EMPTY_FORM, formFrom, parseForm, type FieldErrors, type FormValues } from "../../lib/predict/form";
import { FailureMessage, describeFailure } from "./failure-message";
import { CLASS_NAMES, PredictionResult } from "./prediction-result";

const PRESET_LABELS: Record<PresetId, string> = {
  class0: "Class 0 example",
  class0_small_change: "Class 0, small change",
  class1: "Class 1 example",
  near_threshold: "Near the threshold",
  outside_eligibility: "Outside the explanation domain",
};

const UNITS: Partial<Record<Feature, string>> = { weekly_km_to_date: "km", sleep_hours_last_night: "hours" };

type State =
  | { phase: "idle"; edited: boolean }
  | { phase: "invalid" }
  | { phase: "pending" }
  | { phase: "done"; result: ClientResult<PredictionResponse>; submitted: Readonly<PredictionRequest> };

const defaultClient = new FixtureClient();

const control = "mt-1 block w-full rounded border bg-white px-3 py-2 text-base";

export function PredictionWorkflow({ client = defaultClient }: { client?: Pick<DashboardClient, "predict"> }) {
  const [values, setValues] = useState<FormValues>(EMPTY_FORM);
  const [preset, setPreset] = useState<PresetId | "">("");
  const [errors, setErrors] = useState<FieldErrors>({});
  const [state, setState] = useState<State>({ phase: "idle", edited: false });
  // The request that currently owns the result area. Any change to the form releases it.
  const owner = useRef<AbortController | null>(null);
  const fields = useRef<Partial<Record<Feature, HTMLElement | null>>>({});

  useEffect(() => () => owner.current?.abort(), []);

  const release = () => {
    owner.current?.abort();
    owner.current = null;
  };

  const invalidate = () => {
    release();
    setState((current) => ({
      phase: "idle",
      edited: current.phase === "done" || current.phase === "pending" || (current.phase === "idle" && current.edited),
    }));
  };

  const edit = (feature: Feature, text: string) => {
    invalidate();
    setPreset("");
    setValues((current) => ({ ...current, [feature]: text }));
    setErrors((current) => ({ ...current, [feature]: undefined }));
  };

  const choosePreset = (id: PresetId | "") => {
    setPreset(id);
    if (id === "") return;
    invalidate();
    setValues(formFrom(PRESET_INPUTS[id]));
    setErrors({});
  };

  const reset = () => {
    release();
    setValues(EMPTY_FORM);
    setPreset("");
    setErrors({});
    setState({ phase: "idle", edited: false });
  };

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (owner.current) return; // a submission is already pending

    const parsed = parseForm(values);
    if (!parsed.ok) {
      setErrors(parsed.errors);
      setState({ phase: "invalid" });
      const first = FEATURES.find((feature) => parsed.errors[feature]);
      if (first) fields.current[first]?.focus();
      return;
    }

    const request = new AbortController();
    owner.current = request;
    const submitted = Object.freeze({ ...parsed.request });
    setErrors({});
    setState({ phase: "pending" });

    let result: ClientResult<PredictionResponse>;
    try {
      result = await client.predict(submitted, { signal: request.signal });
    } catch {
      result = { source: "fixture", kind: "transport_failure" };
    }
    if (owner.current !== request) return; // superseded by an edit, reset or newer submission
    owner.current = null;
    setState({ phase: "done", result, submitted });
  };

  const parsed = parseForm(values);
  const outside = parsed.ok ? explanationViolations(parsed.request) : [];
  const errorCount = Object.values(errors).filter(Boolean).length;

  const announcement =
    state.phase === "pending"
      ? "Looking up the fixture."
      : state.phase === "invalid"
        ? `${errorCount} ${errorCount === 1 ? "field needs" : "fields need"} attention.`
        : state.phase === "done"
          ? state.result.kind === "success"
            ? `Fixture result: ${CLASS_NAMES[state.result.data.decision]}.`
            : `${describeFailure(state.result).title}.`
          : state.edited
            ? "Inputs changed. The previous result was cleared."
            : "No result yet. Choose a preset or enter hypothetical values.";

  return (
    <div className="grid gap-8 lg:grid-cols-2">
      <form onSubmit={submit} noValidate autoComplete="off" className="space-y-4" aria-label="Prediction inputs">
        {/* Controls deliberately have no `name`, so a native submit can never put values in a URL. */}
        <div>
          <label htmlFor="preset" className="font-medium">Synthetic preset</label>
          <select
            id="preset"
            value={preset}
            onChange={(event) => choosePreset(event.target.value as PresetId | "")}
            className={`${control} border-slate-400`}
          >
            <option value="">Custom values</option>
            {(Object.keys(PRESET_INPUTS) as PresetId[]).map((id) => (
              <option key={id} value={id}>{PRESET_LABELS[id]}</option>
            ))}
          </select>
        </div>

        {FEATURES.map((feature) => {
          const error = errors[feature];
          const [min, max] = PREDICTION_BOUNDS[feature];
          const [low, high] = EXPLANATION_RANGES[feature];
          const unit = UNITS[feature];
          const shared = {
            id: feature,
            value: values[feature],
            "aria-invalid": error ? true : undefined,
            "aria-describedby": error ? `${feature}-hint ${feature}-error` : `${feature}-hint`,
            "aria-required": true,
            ref: (element: HTMLElement | null) => {
              fields.current[feature] = element;
            },
            className: `${control} ${error ? "border-2 border-red-700" : "border-slate-400"}`,
          };
          return (
            <div key={feature}>
              <label htmlFor={feature} className="font-medium">
                {FEATURE_LABELS[feature]}
              </label>
              {feature === "prior_injury" ? (
                <select {...shared} onChange={(event) => edit(feature, event.target.value)}>
                  <option value="">Choose 0 or 1</option>
                  <option value="0">0</option>
                  <option value="1">1</option>
                </select>
              ) : (
                // type="text" keeps invalid text visible to validation; number inputs report it as blank.
                <input {...shared} type="text" inputMode="decimal" onChange={(event) => edit(feature, event.target.value)} />
              )}
              <p id={`${feature}-hint`} className="mt-1 text-sm text-slate-700">
                {feature === "prior_injury"
                  ? "Integer indicator: 0 or 1."
                  : `Accepted: ${min} to ${max}${unit ? ` ${unit}` : ""}. Explanation domain: ${low} to ${high}.`}
              </p>
              {error && (
                <p id={`${feature}-error`} className="mt-1 text-sm font-semibold text-red-800">
                  Error: {error}
                </p>
              )}
            </div>
          );
        })}

        {outside.length > 0 && (
          <div className="rounded border border-slate-400 bg-slate-100 p-3 text-sm">
            <p className="font-semibold">Outside the explanation domain</p>
            <p>
              {outside.map((v) => `${FEATURE_LABELS[v.feature]} (${v.min} to ${v.max})`).join("; ")}. You can still request a
              prediction.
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
            Get fixture prediction
          </button>
          <button type="button" onClick={reset} className="rounded border border-slate-500 bg-white px-4 py-2 font-semibold">
            Reset
          </button>
        </div>
      </form>

      <section aria-labelledby="result-heading" className="space-y-3">
        <h2 id="result-heading" className="text-xl font-semibold">Result</h2>
        <p role="status" className="text-sm text-slate-700">{announcement}</p>
        {state.phase === "done" &&
          (state.result.kind === "success" ? (
            <PredictionResult data={state.result.data} submitted={state.submitted} />
          ) : (
            <FailureMessage failure={state.result} />
          ))}
      </section>
    </div>
  );
}
