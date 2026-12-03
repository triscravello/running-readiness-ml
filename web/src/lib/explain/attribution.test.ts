import { describe, expect, it } from "vitest";
import { FEATURES } from "../contracts/constants";
import { axisLimit, directionText, formatSigned, orderRows } from "./attribution";

const rows = [0.1, -0.5, 0, 0.5, -0.1].map((attribution, i) => ({ feature: FEATURES[i], attribution }));
const names = (list: { feature: string }[]) => list.map((row) => row.feature);

describe("orderRows", () => {
  it("keeps the canonical order by default", () => {
    expect(names(orderRows(rows, "canonical"))).toEqual([...FEATURES]);
  });

  it("sorts by absolute magnitude with canonical order breaking ties, without mutating", () => {
    const before = structuredClone(rows);
    expect(names(orderRows(rows, "magnitude"))).toEqual([FEATURES[1], FEATURES[3], FEATURES[0], FEATURES[4], FEATURES[2]]);
    expect(rows).toEqual(before);
  });
});

describe("axisLimit", () => {
  it.each([
    [[0.7, -0.5], 0.7],
    [[-0.45, 0.1], 0.45],
    [[0.083], 0.085],
    [[-2.3], 2.5],
    [[0, 0, 0], 1],
    [[], 1],
  ])("covers %j symmetrically", (values, limit) => expect(axisLimit(values)).toBe(limit));

  it("never clips", () => {
    for (const value of [1e-7, 0.0199999, 0.5000001, 0.999999, 1, 7.77, 1234.5]) {
      expect(axisLimit([-value])).toBeGreaterThanOrEqual(value);
    }
  });
});

describe("formatting", () => {
  it("signs values and never shows a nonzero value as zero", () => {
    expect([0.5, -0.015, 0, -0, 1e-9, -1e-9].map(formatSigned)).toEqual(["+0.5000", "-0.0150", "0.0000", "0.0000", "+1.00e-9", "-1.00e-9"]);
  });

  it("describes direction by sign", () => {
    expect([1, -1, 0].map(directionText)).toEqual(["Toward the positive-class logit", "Away from the positive-class logit", "No contribution"]);
  });
});
