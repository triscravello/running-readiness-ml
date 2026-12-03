// @vitest-environment jsdom
// Chart assertions run in jsdom with stubbed layout APIs; real layout is checked in the browser tests.
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import responses from "../../fixtures/responses.json";
import { PRESET_INPUTS, type PresetId } from "../../fixtures/presets";
import { FixtureClient } from "../../lib/client/fixture-client";
import type { ClientFailure, ClientResult, DashboardClient } from "../../lib/client/types";
import { explanationResponseSchema, type ExplanationResponse } from "../../lib/contracts/responses";
import { ExplanationWorkflow } from "./explanation-workflow";

beforeAll(() => {
  vi.stubGlobal("ResizeObserver", class {
    observe() {}
    unobserve() {}
    disconnect() {}
  });
  // jsdom has no layout. Give only the chart container a size so Recharts draws.
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
    const sized = this.classList.contains("recharts-responsive-container");
    return { x: 0, y: 0, top: 0, left: 0, right: 0, bottom: 0, width: sized ? 400 : 0, height: sized ? 330 : 0, toJSON: () => ({}) };
  });
});
afterEach(cleanup);

type Client = Pick<DashboardClient, "explain">;

const LABELS = ["Weekly km to date", "Sleep hours last night", "Resting HR, morning", "Soreness score, evening", "Prior injury flag"];
const field = (name: string) => screen.getByLabelText(name) as HTMLInputElement;
const type = (element: HTMLElement, value: string) => fireEvent.change(element, { target: { value } });
const choose = (id: PresetId) => type(field("Synthetic preset"), id);
const submit = () => act(async () => void fireEvent.click(screen.getByRole("button", { name: "Get fixture explanation" })));
const reset = () => fireEvent.click(screen.getByRole("button", { name: "Reset" }));
const status = () => screen.getByRole("status", { name: "Request status" }).textContent;
const resultShown = () => screen.queryByRole("heading", { name: "Summary" }) !== null;
const region = (name: string) => within(screen.getByRole("region", { name }));
const tableRows = () =>
  within(screen.getByRole("table", { name: "Attribution by feature" }))
    .getAllByRole("row")
    .slice(1)
    .map((row) => [...row.children].map((cell) => cell.textContent));
/** Feature names on the chart axis, in drawn order. */
const ticks = () =>
  [...screen.getByTestId("attribution-chart").querySelectorAll("tspan:first-child")]
    .map((t) => t.textContent!)
    .filter((text) => LABELS.includes(text));

const data = (change: (draft: ExplanationResponse) => void = () => {}): ExplanationResponse => {
  const draft = explanationResponseSchema.parse(structuredClone(responses.explanations.class0));
  change(draft);
  return draft;
};
const success = (body: ExplanationResponse): ClientResult<ExplanationResponse> => ({ source: "fixture", kind: "success", data: body });
const returning = (result: ClientResult<ExplanationResponse>): Client => ({ explain: async () => result });
const withAttributions = (values: number[]) => data((d) => d.attributions.forEach((row, i) => (row.attribution = values[i])));

const spyClient = () => {
  const fixture = new FixtureClient();
  return { explain: vi.fn<Client["explain"]>((request, options) => fixture.explain(request, options)) };
};

const explain = async (client?: Client, preset: PresetId = "class0") => {
  render(<ExplanationWorkflow client={client} />);
  choose(preset);
  await submit();
};

describe("input and eligibility", () => {
  it("populates a preset and calls the client with exactly that request", async () => {
    const client = spyClient();
    await explain(client, "class1");
    expect(field("Weekly km to date").value).toBe("42");
    expect(client.explain).toHaveBeenCalledWith(PRESET_INPUTS.class1, expect.anything());
    expect(status()).toBe("Fixture explanation: Class 1: needs_recovery_next_day.");
  });

  it("treats blank and malformed input as invalid, not ineligible", async () => {
    const client = spyClient();
    render(<ExplanationWorkflow client={client} />);
    choose("class0");
    type(field("Sleep hours last night"), "  ");
    type(field("Resting HR, morning"), "Infinity");
    await submit();
    expect(client.explain).not.toHaveBeenCalled();
    expect(status()).toBe("2 fields need attention.");
    expect(document.activeElement).toBe(field("Sleep hours last night"));
    expect(field("Sleep hours last night").getAttribute("aria-invalid")).toBe("true");
  });

  it("does not submit valid input outside the explanation domain", async () => {
    const client = spyClient();
    await explain(client, "outside_eligibility");
    expect(client.explain).not.toHaveBeenCalled();
    expect(status()).toBe("Not submitted: the input is valid for prediction but outside the explanation domain.");
    expect(screen.getByText(/Weekly km to date \(20 to 45\); Resting HR, morning \(45 to 57\)/)).toBeDefined();
    expect(document.activeElement).toBe(field("Weekly km to date"));
    expect(field("Weekly km to date").getAttribute("aria-invalid")).toBeNull();
    expect(resultShown()).toBe(false);
  });

  it.each([
    ["Weekly km to date", "20", "45", "19.999", "45.001"],
    ["Sleep hours last night", "5.5", "8", "5.499", "8.001"],
    ["Resting HR, morning", "45", "57", "44.999", "57.001"],
  ])("applies the %s explanation bounds inclusively", async (label, low, high, below, above) => {
    for (const [text, sent] of [[low, true], [high, true], [below, false], [above, false]] as const) {
      const client = spyClient();
      render(<ExplanationWorkflow client={client} />);
      choose("class0");
      type(field(label), text);
      await submit();
      expect(client.explain).toHaveBeenCalledTimes(sent ? 1 : 0);
      cleanup();
    }
  });

  it("reports no fixture for an eligible unmatched input", async () => {
    render(<ExplanationWorkflow />);
    choose("class0");
    type(field("Weekly km to date"), "30");
    await submit();
    expect(screen.getByRole("heading", { name: "No fixture available" })).toBeDefined();
    expect(resultShown()).toBe(false);
    expect(screen.queryByTestId("attribution-chart")).toBeNull();
  });

  it("gives no control a name", async () => {
    await explain();
    expect(document.querySelectorAll("input[name], select[name]")).toHaveLength(0);
  });
});

describe("result", () => {
  it("shows the returned values, fixture source, notices and metadata", async () => {
    await explain();
    const summary = region("Summary");
    for (const text of ["Synthetic fixture, not live inference", "Class 0: not needs_recovery_next_day", "0.2227", "0.5000", "-1.2500", "+0.1000"]) {
      expect(summary.getByText(text)).toBeDefined();
    }
    const method = region("Method and synthetic metadata");
    expect(method.getByText(/SYNTHETIC FIXTURE: hand-authored sample data/)).toBeDefined();
    expect(method.getByText("This output is not medical advice.")).toBeDefined();
  });

  it("uses the returned class and threshold without recomputing them", async () => {
    await explain(returning(success(data((d) => Object.assign(d.prediction, { probability: 0.9, decision: 0, threshold: 0.95 })))));
    expect(region("Summary").getByText("Class 0: not needs_recovery_next_day")).toBeDefined();
    expect(region("Summary").getByText("0.9500")).toBeDefined();
  });

  it("lists attributions in canonical order, matching the chart", async () => {
    await explain();
    expect(tableRows().map((row) => row[0])).toEqual(LABELS);
    expect(ticks()).toEqual(LABELS);
    expect(tableRows()[0]).toEqual(["Weekly km to date", "28", "-0.6667", "-0.1500"]);
    expect(screen.getByRole("img").getAttribute("aria-label")).toContain("Weekly km to date -0.1500");
  });

  it("reorders chart and table by magnitude without changing the response", async () => {
    const body = withAttributions([0.1, -0.5, 0, 0.5, -0.1]);
    const original = structuredClone(body);
    await explain(returning(success(body)));
    type(field("Display order"), "magnitude");
    const expected = [LABELS[1], LABELS[3], LABELS[0], LABELS[4], LABELS[2]];
    expect(tableRows().map((row) => row[0])).toEqual(expected);
    expect(ticks()).toEqual(expected);
    expect(screen.getByText(/The response contains no ranking/)).toBeDefined();
    expect(body).toEqual(original);
    type(field("Display order"), "canonical");
    expect(tableRows().map((row) => row[0])).toEqual(LABELS);
  });

  it("represents positive, negative and zero values and selects feature detail", async () => {
    await explain(returning(success(withAttributions([0.25, -0.25, 0, 0.1, -0.05]))));
    expect(tableRows().map((row) => row[3])).toEqual(["+0.2500", "-0.2500", "0.0000", "+0.1000", "-0.0500"]);
    const chart = screen.getByTestId("attribution-chart");
    expect(chart.getAttribute("data-limit")).toBe("0.25");
    expect(chart.textContent).toContain("Resting HR, morning0.0000");
    expect(chart.querySelector('path[data-sign="1"]')).not.toBeNull();
    expect(chart.querySelector('path[data-sign="-1"]')).not.toBeNull();
    const detail = () => screen.getByRole("status", { name: "Selected feature" }).textContent;
    expect(detail()).toContain("Toward the positive-class logit");
    type(field("Feature detail"), "sleep_hours_last_night");
    expect(detail()).toContain("Away from the positive-class logit");
    type(field("Feature detail"), "resting_hr_morning");
    expect(detail()).toContain("attribution 0.0000 logit. No contribution.");
  });

  it("keeps a usable axis and all five entries when every attribution is zero", async () => {
    await explain(returning(success(withAttributions([0, 0, 0, 0, 0]))));
    expect(screen.getByTestId("attribution-chart").getAttribute("data-limit")).toBe("1");
    expect(ticks()).toEqual(LABELS);
    expect(tableRows().map((row) => row[3])).toEqual(Array(5).fill("0.0000"));
  });

  it("explains the baseline with the returned values", async () => {
    await explain();
    const baseline = region("Baseline B0");
    expect(baseline.getByText(/zero vector in standardized feature space/)).toBeDefined();
    expect(baseline.getByText(/not a raw all-zero input, and it is not an ideal or healthy runner/)).toBeDefined();
    expect(baseline.getByText(/synthetic fixture values, not verified historical training statistics/)).toBeDefined();
    expect(baseline.getByText("0.167")).toBeDefined();
    expect(baseline.getByText(responses.explanations.class0.baseline.prior_injury_note)).toBeDefined();
  });

  it("shows returned completeness diagnostics without recomputing or declaring a pass", async () => {
    await explain(returning(success(data((d) => Object.assign(d.completeness, { attribution_sum: 123.5, residual: 0.25, allowed_residual: 0.5 })))));
    const completeness = region("Numerical completeness");
    for (const text of ["123.5", "2.500e-1", "0.5"]) expect(completeness.getByText(text)).toBeDefined();
    expect(completeness.getByText(/absolute residual ≤ 0.002 \+ 0.005/)).toBeDefined();
    expect(completeness.queryByText(/\bPASS\b|passed/)).toBeNull();
  });
});

describe("failures", () => {
  // The existing fixture simulator produces each of these.
  it.each([
    ["field_validation", "The request was rejected as invalid", "Status 422"],
    ["outside_domain", "Outside the explanation domain", "Status 422, code outside_explanation_domain"],
    ["overloaded", "Service at capacity", "Status 503, code explanation_overloaded"],
    ["unavailable", "Service unavailable", "Status 503, code explanation_unavailable"],
    ["numerical", "Numerical check failed", "Status 503, code explanation_numerical_check_failed"],
    ["deadline", "Deadline exceeded", "Status 504, code explanation_deadline_exceeded"],
    ["disconnected", "Request cancelled", "Status 499, code client_disconnected"],
    ["transport_failure", "No response received", null],
    ["contract_mismatch", "Unexpected response", "Status 200"],
  ] as const)("renders simulated %s", async (id, title, detail) => {
    await explain(new FixtureClient({ simulate: { explain: id } }));
    const heading = screen.getByRole("heading", { name: title });
    const box = heading.parentElement!.textContent!;
    if (detail) expect(box).toContain(detail);
    else expect(box).not.toContain("Status");
    expect(resultShown()).toBe(false);
  });

  it("renders the numerical-failure and domain-violation messages and Retry-After", async () => {
    await explain(new FixtureClient({ simulate: { explain: "numerical" } }));
    expect(screen.getByText("The response reported a failed numerical check. No result is shown.")).toBeDefined();
    cleanup();
    await explain(new FixtureClient({ simulate: { explain: "outside_domain" } }));
    expect(screen.getByText(/ranges\. Weekly km to date \(20 to 45\)/)).toBeDefined();
    cleanup();
    await explain(new FixtureClient({ simulate: { explain: "unavailable" } }));
    expect(screen.getByText(/Retry after 5 s\./)).toBeDefined();
  });

  // Stand-in client: a locally decided outcome with no status or code.
  it("shows no status for a frontend-only cancellation", async () => {
    const failure: ClientFailure = { kind: "cancelled" };
    await explain(returning({ source: "fixture", ...failure }));
    expect(screen.getByRole("heading", { name: "Request cancelled" }).parentElement!.textContent).not.toMatch(/Status|code/);
  });

  it("handles a client that throws", async () => {
    await explain({ explain: async () => Promise.reject(new Error("boom")) });
    expect(screen.getByRole("heading", { name: "No response received" })).toBeDefined();
  });
});

describe("stale results", () => {
  const deferred = () => {
    const pending: ((result: ClientResult<ExplanationResponse>) => void)[] = [];
    const signals: AbortSignal[] = [];
    const call = vi.fn<Client["explain"]>((_request, options) => {
      signals.push(options!.signal!);
      return new Promise((resolve) => pending.push(resolve));
    });
    return { explain: call, signals, resolve: (i: number, body: ExplanationResponse) => act(async () => pending[i](success(body))) };
  };

  it("clears the result on edit, preset change and reset", async () => {
    await explain();
    type(field("Weekly km to date"), "29.5");
    expect(resultShown()).toBe(false);
    expect(status()).toBe("Inputs changed. The previous result was cleared.");
    choose("class0");
    await submit();
    choose("class1");
    expect(resultShown()).toBe(false);
    await submit();
    reset();
    expect(resultShown()).toBe(false);
    expect(field("Weekly km to date").value).toBe("");
    expect(status()).toContain("No explanation yet");
  });

  it("prevents duplicate submission and ignores superseded responses", async () => {
    const client = deferred();
    await explain(client);
    await act(async () => void fireEvent.submit(screen.getByRole("form", { name: "Explanation inputs" })));
    expect(client.explain).toHaveBeenCalledTimes(1);
    choose("class1");
    expect(client.signals[0].aborted).toBe(true);
    await submit();
    await client.resolve(1, data((d) => (d.prediction.decision = 1)));
    await client.resolve(0, data());
    expect(region("Summary").getByText("Class 1: needs_recovery_next_day")).toBeDefined();
  });

  it("ignores a response after reset and aborts on unmount", async () => {
    const client = deferred();
    await explain(client);
    reset();
    await client.resolve(0, data());
    expect(resultShown()).toBe(false);
    choose("class0");
    await submit();
    cleanup();
    expect(client.signals[1].aborted).toBe(true);
  });
});
