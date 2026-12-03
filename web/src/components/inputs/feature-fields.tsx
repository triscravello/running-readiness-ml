import type { PresetId } from "../../fixtures/presets";
import { PRESET_INPUTS } from "../../fixtures/presets";
import { FEATURES, type Feature } from "../../lib/contracts/constants";
import { FEATURE_LABELS } from "../../lib/features";
import type { FieldErrors, FormValues } from "../../lib/predict/form";

const PRESET_LABELS: Record<PresetId, string> = {
  class0: "Class 0 example",
  class0_small_change: "Class 0, small change",
  class1: "Class 1 example",
  near_threshold: "Near the threshold",
  outside_eligibility: "Outside the explanation domain",
};

const control = "mt-1 block w-full rounded border bg-white px-3 py-2 text-base";

interface Props {
  values: FormValues;
  preset: PresetId | "";
  errors: FieldErrors;
  hint: (feature: Feature) => string;
  onEdit: (feature: Feature, text: string) => void;
  onPreset: (id: PresetId | "") => void;
  register: (feature: Feature) => (element: HTMLElement | null) => void;
}

/** Controls deliberately have no `name`, so a native submit can never put values in a URL. */
export function FeatureFields({ values, preset, errors, hint, onEdit, onPreset, register }: Props) {
  return (
    <>
      <div>
        <label htmlFor="preset" className="font-medium">Synthetic preset</label>
        <select
          id="preset"
          value={preset}
          onChange={(event) => onPreset(event.target.value as PresetId | "")}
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
        const shared = {
          id: feature,
          value: values[feature],
          "aria-invalid": error ? true : undefined,
          "aria-describedby": error ? `${feature}-hint ${feature}-error` : `${feature}-hint`,
          "aria-required": true,
          ref: register(feature),
          className: `${control} ${error ? "border-2 border-red-700" : "border-slate-400"}`,
        };
        return (
          <div key={feature}>
            <label htmlFor={feature} className="font-medium">
              {FEATURE_LABELS[feature]}
            </label>
            {feature === "prior_injury" ? (
              <select {...shared} onChange={(event) => onEdit(feature, event.target.value)}>
                <option value="">Choose 0 or 1</option>
                <option value="0">0</option>
                <option value="1">1</option>
              </select>
            ) : (
              // type="text" keeps invalid text visible to validation; number inputs report it as blank.
              <input {...shared} type="text" inputMode="decimal" onChange={(event) => onEdit(feature, event.target.value)} />
            )}
            <p id={`${feature}-hint`} className="mt-1 text-sm text-slate-700">{hint(feature)}</p>
            {error && (
              <p id={`${feature}-error`} className="mt-1 text-sm font-semibold text-red-800">
                Error: {error}
              </p>
            )}
          </div>
        );
      })}
    </>
  );
}
