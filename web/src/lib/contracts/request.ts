import { z } from "zod";
import { EXPLANATION_RANGES, FEATURES, PREDICTION_BOUNDS, type Feature, type Range } from "./constants";

// z.number() rejects strings, booleans, NaN and Infinity; nothing is coerced.
const bounded = (feature: Feature) =>
  z.number().min(PREDICTION_BOUNDS[feature][0]).max(PREDICTION_BOUNDS[feature][1]);

export const predictionRequestSchema = z.strictObject({
  weekly_km_to_date: bounded("weekly_km_to_date"),
  sleep_hours_last_night: bounded("sleep_hours_last_night"),
  resting_hr_morning: bounded("resting_hr_morning"),
  soreness_score_evening: bounded("soreness_score_evening"),
  // JavaScript has no int/float distinction; JSON.stringify writes 1, never 1.0.
  prior_injury: z.union([z.literal(0), z.literal(1)]),
});

export const comparisonRequestSchema = z.strictObject({
  original: predictionRequestSchema,
  modified: predictionRequestSchema,
});

export type PredictionRequest = z.infer<typeof predictionRequestSchema>;
export type ComparisonRequest = z.infer<typeof comparisonRequestSchema>;

export interface EligibilityViolation {
  feature: Feature;
  min: number;
  max: number;
}

/** Explanation eligibility, separate from request validity. Takes an already valid request. */
export function explanationViolations(request: PredictionRequest): EligibilityViolation[] {
  return FEATURES.flatMap((feature) => {
    const [min, max]: Range = EXPLANATION_RANGES[feature];
    return request[feature] >= min && request[feature] <= max ? [] : [{ feature, min, max }];
  });
}
