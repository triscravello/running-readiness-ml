import { z } from "zod";
import {
  APPLIES_TO,
  COMPARISON_NOTICES,
  COMPARISON_POLICY_VERSION,
  COMPARISON_SCHEMA_VERSION,
  DIRECTIONS,
  EXPLANATION_SCHEMA_VERSION,
  FEATURES,
  INTERPRETATION_NOTICES,
  MATERIALITY_THRESHOLD_LOGIT,
  RANKING_RULE,
  TRANSITIONS,
} from "./constants";

// Strict objects mirror extra="forbid". These check shape, literals and order.
// They do not recompute decisions, rankings or directions: those belong to the server.

const num = z.number();
const probability = z.number().min(0).max(1);
const decision = z.union([z.literal(0), z.literal(1)]);
const feature = z.enum(FEATURES);
const direction = z.enum(DIRECTIONS);

const perFeature = <T extends z.ZodType>(value: T) =>
  z.strictObject({
    weekly_km_to_date: value,
    sleep_hours_last_night: value,
    resting_hr_morning: value,
    soreness_score_evening: value,
    prior_injury: value,
  });

const fixedList = (expected: readonly string[]) =>
  z
    .array(z.string())
    .refine(
      (items) => items.length === expected.length && items.every((item, i) => item === expected[i]),
      "does not match the fixed list",
    );

const canonical = <T extends z.ZodType<{ feature: string }>>(row: T) =>
  z
    .array(row)
    .length(FEATURES.length)
    .refine(
      (rows) => rows.every((r, i) => (r as { feature: string }).feature === FEATURES[i]),
      "rows must be in canonical feature order",
    );

export const healthResponseSchema = z.strictObject({
  status: z.string(),
  integrity_status: z.string(),
  device: z.string(),
  selected_approach: z.string(),
  evidence_scope: z.string(),
  model_notice: z.string(),
  inherited_v1_preprocessing_limitation: z.string(),
});

export const predictionResponseSchema = z.strictObject({
  probability,
  decision,
  threshold: probability,
  device: z.string(),
  selected_approach: z.string(),
});

const modelInfo = z.strictObject({
  selected_approach: z.string(),
  handoff_version: z.string(),
  development_only: z.literal(true),
  integrity_status: z.literal("passed"),
  artifact_sha256: z
    .record(z.string(), z.string().regex(/^[0-9a-f]{64}$/))
    .refine((hashes) => Object.keys(hashes).length > 0, "at least one digest is required"),
  evidence_scope: z.string(),
  model_notice: z.string(),
  inherited_v1_preprocessing_limitation: z.string(),
});

const methodInfo = z.strictObject({
  name: z.literal("integrated_gradients"),
  library: z.literal("captum"),
  library_version: z.string(),
  integration: z.literal("riemann_middle"),
  n_steps: z.literal(800),
  target: z.literal("pre_sigmoid_logit"),
  one_input_per_call: z.literal(true),
});

const baselineInfo = z.strictObject({
  id: z.literal("B0"),
  kind: z.literal("standardized_zero_vector"),
  reference: z.literal("development_mean"),
  raw_values: perFeature(num),
  standardized_values: perFeature(num),
  logit: num,
  probability,
  prior_injury_note: z.string(),
});

const tolerance = z.strictObject({ absolute: num, relative: num });

const eligibility = z.strictObject({
  status: z.literal("within_development_ranges"),
  ranges: perFeature(z.tuple([num, num])),
});

const completenessNumbers = {
  target_difference: num,
  attribution_sum: num,
  residual: num,
  allowed_residual: num,
};

const scenarioPredictionNumbers = {
  probability,
  decision,
  logit: num,
  decision_margin: num,
};

export const explanationResponseSchema = z.strictObject({
  schema_version: z.literal(EXPLANATION_SCHEMA_VERSION),
  model: modelInfo,
  prediction: z.strictObject({
    ...scenarioPredictionNumbers,
    threshold: probability,
    device: z.string(),
    selected_approach: z.string(),
  }),
  method: methodInfo,
  baseline: baselineInfo,
  units: z.string(),
  attributions: canonical(
    z.strictObject({ feature, value: num, standardized_value: num, attribution: num }),
  ),
  completeness: z.strictObject({ ...completenessNumbers, tolerance }),
  eligibility,
  notices: fixedList(INTERPRETATION_NOTICES),
});

const scenarioResult = z.strictObject({
  prediction: z.strictObject(scenarioPredictionNumbers),
  completeness: z.strictObject(completenessNumbers),
});

const values = z.strictObject({ original: num, modified: num, delta: num });

export const comparisonResponseSchema = z.strictObject({
  schema_version: z.literal(COMPARISON_SCHEMA_VERSION),
  shared: z.strictObject({
    model: modelInfo,
    method: methodInfo,
    baseline: baselineInfo,
    units: z.string(),
    threshold: probability,
    device: z.string(),
    selected_approach: z.string(),
    eligibility,
    completeness_tolerance: tolerance,
  }),
  original: scenarioResult,
  modified: scenarioResult,
  differences: z.strictObject({
    direction: z.literal("modified_minus_original"),
    probability: num,
    logit: num,
    decision: z.strictObject({
      original: decision,
      modified: decision,
      changed: z.boolean(),
      transition: z.enum(TRANSITIONS),
    }),
    changed_features: z.array(feature),
  }),
  features: canonical(
    z.strictObject({
      feature,
      input: z.strictObject({ original: num, modified: num, delta: num, changed: z.boolean() }),
      standardized: z.strictObject({ original: num, modified: num }),
      attribution: values,
      original_direction: direction,
      modified_direction: direction,
      delta_direction: direction,
    }),
  ),
  ranking: z.array(feature),
  completeness_of_difference: z.strictObject({
    logit_difference: num,
    attribution_delta_sum: num,
    residual: num,
    residual_bound: num,
  }),
  interpretation_policy: z.strictObject({
    version: z.literal(COMPARISON_POLICY_VERSION),
    materiality_threshold_logit: z.literal(MATERIALITY_THRESHOLD_LOGIT),
    threshold_is_negligible: z.literal(true),
    applies_to: fixedList(APPLIES_TO),
    ranking: z.literal(RANKING_RULE),
  }),
  notices: fixedList(COMPARISON_NOTICES),
});

export type HealthResponse = z.infer<typeof healthResponseSchema>;
export type PredictionResponse = z.infer<typeof predictionResponseSchema>;
export type ExplanationResponse = z.infer<typeof explanationResponseSchema>;
export type ComparisonResponse = z.infer<typeof comparisonResponseSchema>;
