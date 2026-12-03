// Checks that the hand-authored data agrees with itself. This is not a frontend model.
import { describe, expect, it } from "vitest";
import { EXPLANATION_RANGES, FEATURES, MATERIALITY_THRESHOLD_LOGIT } from "../lib/contracts/constants";
import { explanationViolations } from "../lib/contracts/request";
import { comparisonResponseSchema, explanationResponseSchema } from "../lib/contracts/responses";
import { COMPARISON_PRESETS, PRESET_INPUTS, type ComparisonPresetId, type PresetId } from "./presets";
import responses from "./responses.json";

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
const sum = (values: number[]) => values.reduce((a, b) => a + b, 0);
const direction = (v: number) =>
  v > MATERIALITY_THRESHOLD_LOGIT ? "toward_class_1" : v < -MATERIALITY_THRESHOLD_LOGIT ? "toward_class_0" : "negligible";

const explanations = Object.entries(responses.explanations).map(([id, body]) => [id as PresetId, explanationResponseSchema.parse(body)] as const);
const comparisons = Object.entries(responses.comparisons).map(([id, body]) => [id as ComparisonPresetId, comparisonResponseSchema.parse(body)] as const);

it("covers the intended cases", () => {
  expect(responses.predictions.class0.decision).toBe(0);
  expect(responses.predictions.class1.decision).toBe(1);
  expect(Math.abs(responses.predictions.near_threshold.probability - 0.5)).toBeLessThan(0.005);
  expect(explanationViolations(PRESET_INPUTS.outside_eligibility).length).toBeGreaterThan(0);
});

it.each(Object.entries(responses.predictions))("%s: decision follows the returned threshold", (_id, p) => {
  expect(p.decision).toBe(Number(p.probability >= p.threshold));
});

describe.each(explanations)("explanation %s", (id, e) => {
  it("is internally consistent", () => {
    const { prediction: p, completeness: c } = e;
    expect(p.probability).toBeCloseTo(sigmoid(p.logit), 12);
    expect(p.decision).toBe(Number(p.probability >= p.threshold));
    expect(p.decision_margin).toBeCloseTo(p.logit - Math.log(p.threshold / (1 - p.threshold)), 12);
    expect(c.attribution_sum).toBeCloseTo(sum(e.attributions.map((a) => a.attribution)), 12);
    expect(c.target_difference).toBeCloseTo(p.logit - e.baseline.logit, 12);
    expect(c.residual).toBeCloseTo(c.attribution_sum - c.target_difference, 12);
    expect(c.allowed_residual).toBeCloseTo(c.tolerance.absolute + c.tolerance.relative * Math.abs(c.target_difference), 12);
    expect(Math.abs(c.residual)).toBeLessThanOrEqual(c.allowed_residual);
    expect(e.baseline.probability).toBeCloseTo(sigmoid(e.baseline.logit), 12);
    expect(e.eligibility.ranges).toEqual(EXPLANATION_RANGES);
  });

  it("echoes its preset input and matches its prediction", () => {
    expect(e.attributions.map((a) => a.value)).toEqual(FEATURES.map((f) => PRESET_INPUTS[id][f]));
    const { probability, decision, threshold } = e.prediction;
    expect(responses.predictions[id]).toMatchObject({ probability, decision, threshold });
  });
});

describe.each(comparisons)("comparison %s", (id, c) => {
  const [from, to] = COMPARISON_PRESETS[id].map((preset) => explanations.find(([name]) => name === preset)![1]);

  it("matches its two explanations, as modified minus original", () => {
    expect(c.differences.probability).toBeCloseTo(to.prediction.probability - from.prediction.probability, 12);
    expect(c.differences.logit).toBeCloseTo(to.prediction.logit - from.prediction.logit, 12);
    const pair = [from.prediction.decision, to.prediction.decision];
    expect(c.differences.decision).toEqual({
      original: pair[0],
      modified: pair[1],
      changed: pair[0] !== pair[1],
      transition: pair[0] === pair[1] ? `unchanged_${pair[0]}` : `${pair[0]}_to_${pair[1]}`,
    });
    c.features.forEach((row, i) => {
      expect(row.input.original).toBe(from.attributions[i].value);
      expect(row.input.modified).toBe(to.attributions[i].value);
      expect(row.attribution.original).toBe(from.attributions[i].attribution);
      expect(row.attribution.modified).toBe(to.attributions[i].attribution);
      expect(row.input.delta).toBeCloseTo(row.input.modified - row.input.original, 12);
      expect(row.input.changed).toBe(row.input.modified !== row.input.original);
      expect(row.attribution.delta).toBeCloseTo(row.attribution.modified - row.attribution.original, 12);
    });
    expect(c.differences.changed_features).toEqual(c.features.filter((r) => r.input.changed).map((r) => r.feature));
  });

  it("follows the materiality, ranking and completeness rules", () => {
    for (const row of c.features) {
      expect([row.original_direction, row.modified_direction, row.delta_direction]).toEqual(
        [row.attribution.original, row.attribution.modified, row.attribution.delta].map(direction),
      );
    }
    const ranked = c.features
      .filter((row) => direction(row.attribution.delta) !== "negligible")
      .sort((a, b) => Math.abs(b.attribution.delta) - Math.abs(a.attribution.delta) || FEATURES.indexOf(a.feature) - FEATURES.indexOf(b.feature))
      .map((row) => row.feature);
    expect(c.ranking).toEqual(ranked);
    const d = c.completeness_of_difference;
    expect(d.attribution_delta_sum).toBeCloseTo(sum(c.features.map((r) => r.attribution.delta)), 12);
    expect(d.residual).toBeCloseTo(d.attribution_delta_sum - d.logit_difference, 12);
    expect(Math.abs(d.residual)).toBeLessThanOrEqual(d.residual_bound);
  });
});

it("identical scenarios have zero differences", () => {
  const c = responses.comparisons.identical;
  expect([c.differences.probability, c.differences.logit]).toEqual([0, 0]);
  expect(c.differences.changed_features).toEqual([]);
  expect(c.ranking).toEqual([]);
  expect(c.original).toEqual(c.modified);
});

it("decision-changing comparison changes the decision", () => {
  expect(responses.comparisons.decision_change.differences.decision.transition).toBe("0_to_1");
});
