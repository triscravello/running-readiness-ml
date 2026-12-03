import { FEATURES } from "../lib/contracts/constants";
import type { ComparisonRequest, PredictionRequest } from "../lib/contracts/request";
import responses from "./responses.json";

// Hand-chosen synthetic inputs. Not athlete data, dataset rows or model output.
// responses.json holds static numbers derived once from hand-chosen logits and attributions.

export const PRESET_INPUTS = {
  class0: { weekly_km_to_date: 28, sleep_hours_last_night: 7.5, resting_hr_morning: 49, soreness_score_evening: 2, prior_injury: 0 },
  class0_small_change: { weekly_km_to_date: 29, sleep_hours_last_night: 7.5, resting_hr_morning: 49, soreness_score_evening: 2, prior_injury: 0 },
  class1: { weekly_km_to_date: 42, sleep_hours_last_night: 5.8, resting_hr_morning: 56, soreness_score_evening: 8, prior_injury: 1 },
  near_threshold: { weekly_km_to_date: 33, sleep_hours_last_night: 6.9, resting_hr_morning: 51, soreness_score_evening: 4.5, prior_injury: 0 },
  outside_eligibility: { weekly_km_to_date: 60, sleep_hours_last_night: 7, resting_hr_morning: 62, soreness_score_evening: 3, prior_injury: 0 },
} satisfies Record<string, PredictionRequest>;

export type PresetId = keyof typeof PRESET_INPUTS;

export const COMPARISON_PRESETS = {
  small_change: ["class0", "class0_small_change"],
  decision_change: ["class0", "class1"],
  identical: ["near_threshold", "near_threshold"],
} as const satisfies Record<string, readonly [PresetId, PresetId]>;

export type ComparisonPresetId = keyof typeof COMPARISON_PRESETS;

export const HEALTH_FIXTURE = {
  status: "synthetic_fixture",
  integrity_status: "synthetic_fixture",
  device: "none",
  selected_approach: "synthetic_fixture",
  evidence_scope: "synthetic_fixture",
  model_notice: "SYNTHETIC FIXTURE: no service or model is running.",
  inherited_v1_preprocessing_limitation: "SYNTHETIC FIXTURE: placeholder text.",
};

const key = (request: PredictionRequest) => JSON.stringify(FEATURES.map((feature) => request[feature]));

function presetFor(request: PredictionRequest): PresetId | undefined {
  return (Object.keys(PRESET_INPUTS) as PresetId[]).find((id) => key(PRESET_INPUTS[id]) === key(request));
}

// Each lookup returns a fresh copy so callers cannot alter later results.
function lookup<T>(table: Record<string, T>, id: string | undefined): T | undefined {
  return id !== undefined && Object.hasOwn(table, id) ? structuredClone(table[id]) : undefined;
}

export const findPrediction = (request: PredictionRequest) =>
  lookup<unknown>(responses.predictions, presetFor(request));

export const findExplanation = (request: PredictionRequest) =>
  lookup<unknown>(responses.explanations, presetFor(request));

export function findComparison({ original, modified }: ComparisonRequest) {
  const pair = [presetFor(original), presetFor(modified)];
  const id = (Object.keys(COMPARISON_PRESETS) as ComparisonPresetId[]).find((candidate) =>
    COMPARISON_PRESETS[candidate].every((preset, index) => preset === pair[index]),
  );
  return lookup<unknown>(responses.comparisons, id);
}
