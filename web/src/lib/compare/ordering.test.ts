import { expect, it } from "vitest";
import { hasRepeatedEntries, orderByRanking } from "./ordering";

const rows = Object.freeze(["a", "b", "c", "d"].map((feature) => ({ feature })));
const names = (list: readonly { feature: string }[]) => list.map((row) => row.feature);

it("keeps the returned rank order, then appends unranked rows canonically", () => {
  expect(names(orderByRanking(rows, ["c", "a"], "ranked"))).toEqual(["c", "a", "b", "d"]);
});

it("leaves canonical order and the input untouched", () => {
  expect(names(orderByRanking(rows, ["d"], "canonical"))).toEqual(["a", "b", "c", "d"]);
  expect(names(orderByRanking(rows, [], "ranked"))).toEqual(["a", "b", "c", "d"]);
  expect(names(rows)).toEqual(["a", "b", "c", "d"]);
});

it("detects a repeated ranking entry", () => {
  expect(hasRepeatedEntries(["a", "b"])).toBe(false);
  expect(hasRepeatedEntries([])).toBe(false);
  expect(hasRepeatedEntries(["a", "b", "a"])).toBe(true);
});
