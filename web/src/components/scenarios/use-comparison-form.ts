import { useEffect, useRef, useState, type FormEvent } from "react";
import { COMPARISON_PRESETS, PRESET_INPUTS, type ComparisonPresetId, type PresetId } from "../../fixtures/presets";
import type { ClientResult, DashboardClient } from "../../lib/client/types";
import { FEATURES, SCENARIOS, type Feature } from "../../lib/contracts/constants";
import { explanationViolations, type ComparisonRequest, type EligibilityViolation } from "../../lib/contracts/request";
import type { ComparisonResponse } from "../../lib/contracts/responses";
import { EMPTY_FORM, formFrom, parseForm, type FieldErrors, type FormValues } from "../../lib/predict/form";

export type Scenario = (typeof SCENARIOS)[number];

interface Side {
  values: FormValues;
  preset: PresetId | "";
  errors: FieldErrors;
}

export type ComparisonState =
  | { phase: "idle"; edited: boolean }
  | { phase: "invalid"; scenarios: Scenario[] }
  | { phase: "ineligible"; violations: (EligibilityViolation & { scenario: Scenario })[] }
  | { phase: "pending" }
  | { phase: "done"; result: ClientResult<ComparisonResponse>; submitted: ComparisonRequest };

const empty: Side = { values: EMPTY_FORM, preset: "", errors: {} };
const fromPreset = (id: PresetId): Side => ({ values: formFrom(PRESET_INPUTS[id]), preset: id, errors: {} });

/** Two scenarios with one request owner, so a result always belongs to both current inputs. */
export function useComparisonForm(client: Pick<DashboardClient, "compare">) {
  const [sides, setSides] = useState<Record<Scenario, Side>>({ original: empty, modified: empty });
  const [state, setState] = useState<ComparisonState>({ phase: "idle", edited: false });
  const owner = useRef<AbortController | null>(null);
  const fields = useRef<Record<string, HTMLElement | null>>({});

  useEffect(() => () => owner.current?.abort(), []);

  const release = () => {
    owner.current?.abort();
    owner.current = null;
  };

  /** Every input change goes through here: it releases the pending request and clears the result. */
  const change = (next: (current: Record<Scenario, Side>) => Record<Scenario, Side>) => {
    release();
    setState((current) => ({
      phase: "idle",
      edited: current.phase === "done" || current.phase === "pending" || (current.phase === "idle" && current.edited),
    }));
    setSides(next);
  };

  const edit = (scenario: Scenario, feature: Feature, text: string) =>
    change((current) => {
      const side = current[scenario];
      return {
        ...current,
        [scenario]: {
          values: { ...side.values, [feature]: text },
          preset: "",
          errors: { ...side.errors, [feature]: undefined },
        },
      };
    });

  const choosePreset = (scenario: Scenario, id: PresetId | "") => {
    if (id === "") setSides((current) => ({ ...current, [scenario]: { ...current[scenario], preset: "" } }));
    else change((current) => ({ ...current, [scenario]: fromPreset(id) }));
  };

  const choosePair = (id: ComparisonPresetId | "") => {
    if (id === "") return;
    const [original, modified] = COMPARISON_PRESETS[id];
    change(() => ({ original: fromPreset(original), modified: fromPreset(modified) }));
  };

  const copy = () => change((current) => ({ ...current, modified: { ...current.original, errors: {} } }));
  const swap = () =>
    change((current) => ({
      original: { ...current.modified, errors: {} },
      modified: { ...current.original, errors: {} },
    }));

  const reset = () => {
    release();
    setSides({ original: empty, modified: empty });
    setState({ phase: "idle", edited: false });
  };

  const focus = (scenario: Scenario, feature: Feature) => fields.current[`${scenario}.${feature}`]?.focus();

  // Focus order: invalid fields first (original, then modified, canonical feature order), then
  // ineligible fields in the same order. Eligibility is only checked once both sides are valid.
  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (owner.current) return; // a submission is already pending

    const original = parseForm(sides.original.values);
    const modified = parseForm(sides.modified.values);
    const errors = { original: original.ok ? {} : original.errors, modified: modified.ok ? {} : modified.errors };
    setSides((current) => ({
      original: { ...current.original, errors: errors.original },
      modified: { ...current.modified, errors: errors.modified },
    }));

    if (!original.ok || !modified.ok) {
      const invalid = SCENARIOS.filter((scenario) => Object.keys(errors[scenario]).length > 0);
      setState({ phase: "invalid", scenarios: invalid });
      focus(invalid[0], FEATURES.find((feature) => errors[invalid[0]][feature])!);
      return;
    }

    const submitted: ComparisonRequest = Object.freeze({
      original: Object.freeze({ ...original.request }),
      modified: Object.freeze({ ...modified.request }),
    });
    const violations = SCENARIOS.flatMap((scenario) =>
      explanationViolations(submitted[scenario]).map((violation) => ({ scenario, ...violation })),
    );
    if (violations.length > 0) {
      setState({ phase: "ineligible", violations });
      focus(violations[0].scenario, violations[0].feature);
      return;
    }

    const request = new AbortController();
    owner.current = request;
    setState({ phase: "pending" });

    let result: ClientResult<ComparisonResponse>;
    try {
      result = await client.compare(submitted, { signal: request.signal });
    } catch {
      result = { source: "fixture", kind: "transport_failure" };
    }
    if (owner.current !== request) return; // superseded
    owner.current = null;
    setState({ phase: "done", result, submitted });
  };

  const register = (scenario: Scenario) => (feature: Feature) => (element: HTMLElement | null) => {
    fields.current[`${scenario}.${feature}`] = element;
  };

  return { sides, state, edit, choosePreset, choosePair, copy, swap, reset, submit, register };
}
