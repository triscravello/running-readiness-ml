import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ERROR_FIXTURES } from "../../fixtures/errors";
import { PRESET_INPUTS } from "../../fixtures/presets";
import { predictionResponseSchema } from "../contracts/responses";
import { FixtureClient } from "./fixture-client";
import { interpretResponse } from "./interpret";

const network = vi.fn(() => {
  throw new Error("network used");
});
beforeEach(() => {
  vi.stubGlobal("fetch", network);
  vi.stubGlobal("XMLHttpRequest", network);
  vi.stubGlobal("WebSocket", network);
});
afterEach(() => {
  expect(network).not.toHaveBeenCalled();
  vi.unstubAllGlobals();
});

const client = new FixtureClient();
const { class0, class1, near_threshold, outside_eligibility } = PRESET_INPUTS;
const unknownInput = { ...class0, weekly_km_to_date: 30 };

describe("FixtureClient", () => {
  it("returns every operation's success tagged as fixture", async () => {
    for (const result of [
      await client.health(),
      await client.predict(class0),
      await client.explain(class0),
      await client.compare({ original: class0, modified: class1 }),
    ]) {
      expect(result).toMatchObject({ kind: "success", source: "fixture" });
    }
  });

  it("is deterministic and isolates callers from each other", async () => {
    const first = await client.predict(near_threshold);
    const copy = structuredClone(first);
    if (first.kind === "success") first.data.probability = 0;
    expect(await client.predict({ ...near_threshold })).toEqual(copy);
  });

  it("returns no_fixture, without a status, for other valid inputs", async () => {
    const expected = { kind: "no_fixture", source: "fixture" };
    expect(await client.predict(unknownInput)).toEqual(expected);
    expect(await client.explain(unknownInput)).toEqual(expected);
    expect(await client.compare({ original: class1, modified: class0 })).toEqual(expected);
  });

  it("separates prediction from explanation eligibility", async () => {
    expect((await client.predict(outside_eligibility)).kind).toBe("success");
    const explained = await client.explain(outside_eligibility);
    expect(explained.kind).toBe("domain_violation");
    expect(explained).not.toHaveProperty("httpStatus");
    expect(await client.compare({ original: class0, modified: outside_eligibility })).toMatchObject({
      kind: "domain_violation",
      violations: [{ scenario: "modified", feature: "weekly_km_to_date" }, { scenario: "modified", feature: "resting_hr_morning" }],
    });
  });

  it("rejects invalid input locally", async () => {
    const result = await client.predict({ ...class0, prior_injury: 2 as 1 });
    expect(result.kind).toBe("field_validation");
    expect(result).not.toHaveProperty("httpStatus");
  });

  it("reports an aborted call as cancelled", async () => {
    expect(await client.predict(class0, { signal: AbortSignal.abort() })).toEqual({ kind: "cancelled", source: "fixture" });
  });

  it.each([
    ["field_validation", "field_validation", 422],
    ["outside_domain", "domain_violation", 422],
    ["overloaded", "overloaded", 503],
    ["unavailable", "unavailable", 503],
    ["numerical", "numerical_failure", 503],
    ["deadline", "deadline_exceeded", 504],
    ["disconnected", "cancelled", 499],
    ["contract_mismatch", "contract_mismatch", 200],
  ] as const)("maps simulated %s", async (id, kind, httpStatus) => {
    const simulated = new FixtureClient({ simulate: { explain: id } });
    expect(await simulated.explain(class0)).toMatchObject({ kind, httpStatus, source: "fixture" });
  });

  it.each([
    ["too_large", 413, "comparison_request_too_large"],
    ["media_type", 415, "unsupported_media_type"],
    ["malformed_json", 422, "malformed_comparison_json"],
    ["duplicate_key", 422, "duplicate_json_key"],
    ["invalid_comparison", 422, "invalid_comparison_request"],
  ] as const)("maps comparison error %s", async (id, httpStatus, code) => {
    const simulated = new FixtureClient({ simulate: { compare: id } });
    expect(await simulated.compare({ original: class0, modified: class1 })).toMatchObject({ kind: "comparison_request_error", httpStatus, code });
  });

  it("preserves the two Retry-After values", async () => {
    for (const [id, retryAfterSeconds] of [["overloaded", 1], ["unavailable", 5]] as const) {
      const simulated = new FixtureClient({ simulate: { explain: id } });
      expect(await simulated.explain(class0)).toMatchObject({ retryAfterSeconds });
    }
  });

  it("reports a transport failure and never substitutes a success", async () => {
    const simulated = new FixtureClient({ simulate: { predict: "transport_failure" } });
    expect(await simulated.predict(class0)).toEqual({ kind: "transport_failure", source: "fixture" });
  });

  it("treats a status that does not match its code as a contract mismatch", () => {
    const wire = { ...ERROR_FIXTURES.overloaded, status: 504 };
    expect(interpretResponse("explain", predictionResponseSchema, wire).kind).toBe("contract_mismatch");
    expect(interpretResponse("predict", predictionResponseSchema, { status: 500, body: "Internal Server Error" }).kind).toBe("contract_mismatch");
  });
});
