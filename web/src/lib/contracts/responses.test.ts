import { describe, expect, it } from "vitest";
import { ERROR_FIXTURES } from "../../fixtures/errors";
import responses from "../../fixtures/responses.json";
import { HEALTH_FIXTURE } from "../../fixtures/presets";
import { clientDisconnectedSchema, comparisonErrorSchema, explanationErrorSchema, fieldValidationErrorSchema } from "./errors";
import { comparisonResponseSchema, explanationResponseSchema, healthResponseSchema, predictionResponseSchema } from "./responses";

const explanation = () => structuredClone(responses.explanations.class0);
const comparison = () => structuredClone(responses.comparisons.decision_change);

describe("response schemas", () => {
  it("accept every fixture", () => {
    healthResponseSchema.parse(HEALTH_FIXTURE);
    Object.values(responses.predictions).forEach((body) => predictionResponseSchema.parse(body));
    Object.values(responses.explanations).forEach((body) => explanationResponseSchema.parse(body));
    Object.values(responses.comparisons).forEach((body) => comparisonResponseSchema.parse(body));
  });

  it("reject unknown fields and bad values", () => {
    expect(healthResponseSchema.safeParse({ ...HEALTH_FIXTURE, ready: true }).success).toBe(false);
    const prediction = responses.predictions.class0;
    expect(predictionResponseSchema.safeParse({ ...prediction, source: "fixture" }).success).toBe(false);
    expect(predictionResponseSchema.safeParse({ ...prediction, probability: 1.2 }).success).toBe(false);
    expect(predictionResponseSchema.safeParse({ ...prediction, decision: true }).success).toBe(false);
  });

  it("reject wrong version, order and notices", () => {
    expect(explanationResponseSchema.safeParse({ ...explanation(), schema_version: "explanation.v2" }).success).toBe(false);
    const reordered = explanation();
    reordered.attributions.reverse();
    expect(explanationResponseSchema.safeParse(reordered).success).toBe(false);
    const trimmed = explanation();
    trimmed.notices.pop();
    expect(explanationResponseSchema.safeParse(trimmed).success).toBe(false);
    const flipped = comparison();
    flipped.differences.direction = "original_minus_modified";
    expect(comparisonResponseSchema.safeParse(flipped).success).toBe(false);
    const rows = comparison();
    rows.features.reverse();
    expect(comparisonResponseSchema.safeParse(rows).success).toBe(false);
  });
});

describe("error schemas", () => {
  it("accept each documented family", () => {
    fieldValidationErrorSchema.parse(ERROR_FIXTURES.field_validation.body);
    for (const id of ["outside_domain", "overloaded", "unavailable", "numerical", "deadline"] as const) {
      explanationErrorSchema.parse(ERROR_FIXTURES[id].body);
    }
    for (const id of ["too_large", "media_type", "malformed_json", "duplicate_key", "invalid_comparison"] as const) {
      comparisonErrorSchema.parse(ERROR_FIXTURES[id].body);
    }
    clientDisconnectedSchema.parse(ERROR_FIXTURES.disconnected.body);
  });

  it("reject unknown codes and comparison-only codes on explanations", () => {
    expect(explanationErrorSchema.safeParse({ error: { code: "other", message: "x" } }).success).toBe(false);
    expect(explanationErrorSchema.safeParse(ERROR_FIXTURES.too_large.body).success).toBe(false);
  });
});
