import { describe, expect, it } from "vitest";
import { FEATURES } from "./constants";
import { comparisonRequestSchema, explanationViolations, predictionRequestSchema } from "./request";

const valid = { weekly_km_to_date: 32, sleep_hours_last_night: 7, resting_hr_morning: 50, soreness_score_evening: 4, prior_injury: 0 as const };
const accepts = (value: unknown) => predictionRequestSchema.safeParse(value).success;

describe("prediction request", () => {
  it("keeps the canonical feature order", () => {
    expect(Object.keys(predictionRequestSchema.shape)).toEqual([...FEATURES]);
  });

  it("accepts a valid request and both bounds", () => {
    expect(accepts(valid)).toBe(true);
    expect(accepts({ weekly_km_to_date: 0, sleep_hours_last_night: 0, resting_hr_morning: 30, soreness_score_evening: 0, prior_injury: 0 })).toBe(true);
    expect(accepts({ weekly_km_to_date: 200, sleep_hours_last_night: 14, resting_hr_morning: 220, soreness_score_evening: 10, prior_injury: 1 })).toBe(true);
  });

  it.each(FEATURES)("rejects a missing %s", (feature) => {
    const rest: Record<string, unknown> = { ...valid };
    delete rest[feature];
    expect(accepts(rest)).toBe(false);
  });

  it.each(FEATURES)("rejects non-numbers for %s without coercion", (feature) => {
    for (const bad of ["1", "", true, false, null, NaN, Infinity, -Infinity]) {
      expect(accepts({ ...valid, [feature]: bad })).toBe(false);
    }
  });

  it("rejects extra fields, out-of-bound values and bad prior_injury", () => {
    expect(accepts({ ...valid, needs_recovery_next_day: 1 })).toBe(false);
    expect(accepts({ ...valid, weekly_km_to_date: 200.1 })).toBe(false);
    expect(accepts({ ...valid, resting_hr_morning: 29.9 })).toBe(false);
    for (const prior_injury of [2, -1, 0.5]) expect(accepts({ ...valid, prior_injury })).toBe(false);
  });

  it("validates both sides of a comparison and rejects extras", () => {
    expect(comparisonRequestSchema.safeParse({ original: valid, modified: valid }).success).toBe(true);
    expect(comparisonRequestSchema.safeParse({ original: valid }).success).toBe(false);
    expect(comparisonRequestSchema.safeParse({ original: valid, modified: valid, extra: 1 }).success).toBe(false);
  });
});

describe("explanation eligibility", () => {
  it("is narrower than prediction validity", () => {
    const wide = { ...valid, weekly_km_to_date: 45.2, resting_hr_morning: 58 };
    expect(accepts(wide)).toBe(true);
    expect(explanationViolations(wide)).toEqual([
      { feature: "weekly_km_to_date", min: 20, max: 45 },
      { feature: "resting_hr_morning", min: 45, max: 57 },
    ]);
  });

  it("includes the range ends", () => {
    expect(explanationViolations({ ...valid, weekly_km_to_date: 20, resting_hr_morning: 57 })).toEqual([]);
  });
});
