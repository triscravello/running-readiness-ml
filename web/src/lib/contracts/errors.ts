import { z } from "zod";
import { FEATURES, SCENARIOS } from "./constants";

// src/level7_service.py (validation handler) and src/level8_service.py.

const feature = z.enum(FEATURES);

/** 422 from /predict and /v1/explanations. `loc` may contain client text: render as text only. */
export const fieldValidationErrorSchema = z.strictObject({
  detail: z.array(
    z.strictObject({
      type: z.string(),
      loc: z.array(z.union([z.string(), z.number()])),
      msg: z.string(),
    }),
  ),
});

export const EXPLANATION_ERROR_STATUS = {
  outside_explanation_domain: 422,
  explanation_overloaded: 503,
  explanation_unavailable: 503,
  explanation_numerical_check_failed: 503,
  explanation_deadline_exceeded: 504,
} as const;

export const COMPARISON_REQUEST_ERROR_STATUS = {
  unsupported_media_type: 415,
  comparison_request_too_large: 413,
  malformed_comparison_json: 422,
  duplicate_json_key: 422,
  invalid_comparison_request: 422,
} as const;

export const COMPARISON_ERROR_STATUS = {
  ...EXPLANATION_ERROR_STATUS,
  ...COMPARISON_REQUEST_ERROR_STATUS,
} as const;

export type ExplanationErrorCode = keyof typeof EXPLANATION_ERROR_STATUS;
export type ComparisonErrorCode = keyof typeof COMPARISON_ERROR_STATUS;
export type ComparisonRequestErrorCode = keyof typeof COMPARISON_REQUEST_ERROR_STATUS;

const codes = <T extends Record<string, number>>(table: T) =>
  z.enum(Object.keys(table) as [keyof T & string, ...(keyof T & string)[]]);

export const explanationErrorSchema = z.strictObject({
  error: z.strictObject({
    code: codes(EXPLANATION_ERROR_STATUS),
    message: z.string(),
    violations: z.array(z.strictObject({ feature, min: z.number(), max: z.number() })).optional(),
  }),
});

export const comparisonViolationSchema = z.strictObject({
  scenario: z.enum(SCENARIOS).optional(),
  feature: feature.optional(),
  problem: z.enum(["missing_field", "unknown_field", "invalid_value"]).optional(),
  min: z.number().optional(),
  max: z.number().optional(),
});

export const comparisonErrorSchema = z.strictObject({
  error: z.strictObject({
    code: codes(COMPARISON_ERROR_STATUS),
    message: z.string(),
    violations: z.array(comparisonViolationSchema).optional(),
  }),
});

/** 499 body: no message. */
export const clientDisconnectedSchema = z.strictObject({
  error: z.strictObject({ code: z.literal("client_disconnected") }),
});

export type FieldIssue = z.infer<typeof fieldValidationErrorSchema>["detail"][number];
export type ComparisonViolation = z.infer<typeof comparisonViolationSchema>;
