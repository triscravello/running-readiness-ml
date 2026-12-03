// Transcribed from the Python sources, which stay authoritative. Not verified against a live service.
// src/level8_schemas.py, src/level8_explain.py, src/level7_service.py, src/level8_compare.py

export const FEATURES = [
  "weekly_km_to_date",
  "sleep_hours_last_night",
  "resting_hr_morning",
  "soreness_score_evening",
  "prior_injury",
] as const;

export type Feature = (typeof FEATURES)[number];

export type Range = readonly [min: number, max: number];

/** level7_service.PredictionRequest bounds (inclusive). */
export const PREDICTION_BOUNDS: Record<Feature, Range> = {
  weekly_km_to_date: [0, 200],
  sleep_hours_last_night: [0, 14],
  resting_hr_morning: [30, 220],
  soreness_score_evening: [0, 10],
  prior_injury: [0, 1],
};

/** level8_explain.EXPLANATION_RANGES (inclusive). Narrower than the prediction bounds. */
export const EXPLANATION_RANGES: Record<Feature, Range> = {
  weekly_km_to_date: [20, 45],
  sleep_hours_last_night: [5.5, 8],
  resting_hr_morning: [45, 57],
  soreness_score_evening: [0, 10],
  prior_injury: [0, 1],
};

export const EXPLANATION_SCHEMA_VERSION = "explanation.v1";
export const COMPARISON_SCHEMA_VERSION = "comparison.v1";
export const COMPARISON_POLICY_VERSION = "comparison-interpretation.v1";
export const MATERIALITY_THRESHOLD_LOGIT = 0.02;
export const ATTRIBUTION_UNITS = "logit units (log-odds contribution relative to baseline B0)";
export const PRIOR_INJURY_NOTE =
  "prior_injury is fractional in B0 (training mean); it is not a valid request value.";
export const CAPTUM_VERSION = "0.9.0";

export const DIRECTIONS = ["toward_class_1", "toward_class_0", "negligible"] as const;
export const TRANSITIONS = ["unchanged_0", "unchanged_1", "0_to_1", "1_to_0"] as const;
export const SCENARIOS = ["original", "modified"] as const;
export const APPLIES_TO = ["original_attribution", "modified_attribution", "attribution_difference"] as const;
export const RANKING_RULE = "material_attribution_differences_by_descending_magnitude_then_feature_order";

export const INTERPRETATION_NOTICES = [
  "The positive class represents needs_recovery_next_day, the dataset's target; it is not a general readiness score.",
  "Attributions describe how this model's output behaves relative to the baseline; they are not causal effects and do not show what would happen if a person changed a behaviour.",
  "The reference is a development-mean baseline (every feature at its training mean). It is not a healthy-runner reference.",
  "The baseline contains a fractional prior_injury value (about 0.167); it is not an actual runner observation, and that value is not a valid request input.",
  "The model was developed on synthetic data and is a development-only artifact.",
  "The inherited preprocessing limitation remains: the historical v1 process used development-wide mean imputation before splitting, and the full inherited history is not claimed to be leakage-free.",
  "Explanation eligibility is a check against development ranges. It does not establish clinical validity or that an input is statistically in-distribution.",
  "Numerical completeness (the attributions sum to the logit difference within tolerance) does not establish real-world predictive validity.",
  "This output is not medical advice.",
] as const;

export const COMPARISON_NOTICES = [
  ...INTERPRETATION_NOTICES,
  "All comparison differences are the modified scenario minus the original scenario.",
  "Comparing hypothetical inputs describes this model only; it does not predict what would happen if a person changed them.",
  "Changing one input can change the attributions of other features, including features whose inputs did not change.",
  "The probability is not a validated measure of individual certainty, and a change in the model's decision has no demonstrated real-world meaning.",
] as const;
