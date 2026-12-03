"use client";

import { useEffect, useRef, useState, type FormEvent } from "react";
import { PRESET_INPUTS, type PresetId } from "../../fixtures/presets";
import type { CallOptions, ClientResult } from "../../lib/client/types";
import { FEATURES, type Feature } from "../../lib/contracts/constants";
import type { EligibilityViolation, PredictionRequest } from "../../lib/contracts/request";
import { EMPTY_FORM, formFrom, parseForm, type FieldErrors, type FormValues } from "../../lib/predict/form";

export type FormState<T> =
  | { phase: "idle"; edited: boolean }
  | { phase: "invalid" }
  | { phase: "ineligible"; violations: EligibilityViolation[] }
  | { phase: "pending" }
  | { phase: "done"; result: ClientResult<T>; submitted: Readonly<PredictionRequest> };

interface Options<T> {
  call: (request: PredictionRequest, options: CallOptions) => Promise<ClientResult<T>>;
  /** Extra requirement beyond a valid request. Violations block the call. */
  eligibility?: (request: PredictionRequest) => EligibilityViolation[];
}

/** Five-feature form state with request ownership, shared by prediction and explanation. */
export function useFeatureForm<T>({ call, eligibility }: Options<T>) {
  const [values, setValues] = useState<FormValues>(EMPTY_FORM);
  const [preset, setPreset] = useState<PresetId | "">("");
  const [errors, setErrors] = useState<FieldErrors>({});
  const [state, setState] = useState<FormState<T>>({ phase: "idle", edited: false });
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

    setErrors({});
    const violations = eligibility?.(parsed.request) ?? [];
    if (violations.length > 0) {
      setState({ phase: "ineligible", violations });
      fields.current[violations[0].feature]?.focus();
      return;
    }

    const request = new AbortController();
    owner.current = request;
    const submitted = Object.freeze({ ...parsed.request });
    setState({ phase: "pending" });

    let result: ClientResult<T>;
    try {
      result = await call(submitted, { signal: request.signal });
    } catch {
      result = { source: "fixture", kind: "transport_failure" };
    }
    if (owner.current !== request) return; // superseded by an edit, reset or newer submission
    owner.current = null;
    setState({ phase: "done", result, submitted });
  };

  const register = (feature: Feature) => (element: HTMLElement | null) => {
    fields.current[feature] = element;
  };

  return { values, preset, errors, state, edit, choosePreset, reset, submit, register };
}
