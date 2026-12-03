import { describe, expect, it } from "vitest";
import { PRESET_INPUTS } from "../../fixtures/presets";
import { EMPTY_FORM, formFrom, parseForm, parseNumber } from "./form";
import { formatPair } from "./format";

const valid = formFrom(PRESET_INPUTS.class0);

describe("parseNumber", () => {
  it.each([["7", 7], [" 7.5 ", 7.5], [".5", 0.5], ["5.", 5], ["-0", -0], ["1e1", 10], ["7.123456789012", 7.123456789012]])(
    "accepts %j",
    (text, value) => expect(parseNumber(text)).toEqual({ ok: true, value }),
  );

  it.each(["", "   ", "\t", "abc", "7km", "1,5", "0x10", "Infinity", "-Infinity", "NaN", "1e999", "--1", "."])(
    "rejects %j",
    (text) => expect(parseNumber(text).ok).toBe(false),
  );
});

describe("parseForm", () => {
  it("reports every blank field and never reads blank as zero", () => {
    const parsed = parseForm(EMPTY_FORM);
    expect(parsed.ok).toBe(false);
    if (!parsed.ok) expect(Object.keys(parsed.errors)).toHaveLength(5);
  });

  it("produces the preset request exactly", () => {
    expect(parseForm(valid)).toEqual({ ok: true, request: PRESET_INPUTS.class0 });
  });

  it.each([
    ["weekly_km_to_date", "0", "200", "-0.001", "200.001"],
    ["sleep_hours_last_night", "0", "14", "-0.001", "14.001"],
    ["resting_hr_morning", "30", "220", "29.999", "220.001"],
    ["soreness_score_evening", "0", "10", "-0.001", "10.001"],
  ] as const)("enforces the %s bounds inclusively", (feature, min, max, below, above) => {
    for (const text of [min, max]) expect(parseForm({ ...valid, [feature]: text }).ok).toBe(true);
    for (const text of [below, above]) {
      expect(parseForm({ ...valid, [feature]: text })).toMatchObject({ ok: false, errors: { [feature]: `Enter a value from ${min} to ${max}.` } });
    }
  });

  it("accepts only 0 or 1 for prior_injury", () => {
    for (const text of ["0", "1"]) expect(parseForm({ ...valid, prior_injury: text }).ok).toBe(true);
    for (const text of ["", "2", "-1", "0.5", "1.0", "true"]) {
      expect(parseForm({ ...valid, prior_injury: text })).toMatchObject({ ok: false, errors: { prior_injury: "Choose 0 or 1." } });
    }
  });
});

describe("formatPair", () => {
  it("uses four decimals when that already separates the values", () => {
    expect(formatPair(0.4975, 0.5)).toEqual(["0.4975", "0.5000"]);
    expect(formatPair(0.5, 0.5)).toEqual(["0.5000", "0.5000"]);
  });

  it("adds decimals rather than showing unequal values as equal", () => {
    expect(formatPair(0.49999999, 0.5)).toEqual(["0.49999999", "0.50000000"]);
    const [p, t] = formatPair(0.5 - Number.EPSILON / 4, 0.5);
    expect(p).not.toBe(t);
  });
});
