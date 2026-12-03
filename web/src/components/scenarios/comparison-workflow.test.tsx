// @vitest-environment jsdom
// "Fixture" cases use the real FixtureClient; "stand-in" cases use hand-altered clients or bodies.
// Chart assertions use stubbed layout APIs; real geometry is checked in the browser tests.
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { ERROR_FIXTURES, type ErrorFixtureId } from "../../fixtures/errors";
import { PRESET_INPUTS, type ComparisonPresetId } from "../../fixtures/presets";
import responses from "../../fixtures/responses.json";
import { FixtureClient } from "../../lib/client/fixture-client";
import type { ClientResult, DashboardClient } from "../../lib/client/types";
import { comparisonResponseSchema, type ComparisonResponse } from "../../lib/contracts/responses";
import { ComparisonWorkflow } from "./comparison-workflow";

beforeAll(() => {
  vi.stubGlobal("ResizeObserver", class {
    observe() {}
    unobserve() {}
    disconnect() {}
  });
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
    const sized = this.classList.contains("recharts-responsive-container");
    return { x: 0, y: 0, top: 0, left: 0, right: 0, bottom: 0, width: sized ? 400 : 0, height: sized ? 430 : 0, toJSON: () => ({}) };
  });
});
afterEach(cleanup);

type Client = Pick<DashboardClient, "compare">;
type Result = ClientResult<ComparisonResponse>;

const LABELS = ["Weekly km to date", "Sleep hours last night", "Resting HR, morning", "Soreness score, evening", "Prior injury flag"];
const field = (name: string) => screen.getByLabelText(name) as HTMLInputElement;
const set = (name: string, value: string) => fireEvent.change(field(name), { target: { value } });
const pair = (id: ComparisonPresetId) => set("Supported fixture pair", id);
const click = (name: string) => act(async () => void fireEvent.click(screen.getByRole("button", { name })));
const compare = () => click("Compare fixtures");
const status = () => screen.getByRole("status", { name: "Request status" }).textContent;
const shown = () => screen.queryByRole("heading", { name: "Summary" }) !== null;
const rows = (caption: string) =>
  within(screen.getByRole("table", { name: caption }))
    .getAllByRole("row")
    .slice(1)
    .map((row) => [...row.children].map((cell) => cell.textContent!));
const featureOrder = (caption: string) => rows(caption).map(([name]) => LABELS.find((label) => name.startsWith(label)));
const chart = () => screen.getByTestId("comparison-chart");
const ticks = () => [...chart().querySelectorAll("tspan:first-child")].map((t) => t.textContent!).filter((t) => LABELS.includes(t));

const spyClient = (options?: ConstructorParameters<typeof FixtureClient>[0]) => {
  const fixture = new FixtureClient(options);
  return {
    compare: vi.fn<Client["compare"]>((request, call) => fixture.compare(request, call)),
    predict: vi.fn(),
    explain: vi.fn(),
  };
};
const body = (id: ComparisonPresetId, change: (draft: ComparisonResponse) => void = () => {}) => {
  const draft = comparisonResponseSchema.parse(structuredClone(responses.comparisons[id]));
  change(draft);
  return draft;
};
const returning = (data: ComparisonResponse): Client => ({ compare: async () => ({ source: "fixture", kind: "success", data }) });
const run = async (id: ComparisonPresetId, client?: Client) => {
  render(<ComparisonWorkflow client={client} />);
  pair(id);
  await compare();
};

describe("inputs", () => {
  it("gives both forms unique IDs and distinct labels", () => {
    const { container } = render(<ComparisonWorkflow />);
    const ids = [...container.querySelectorAll("[id]")].map((element) => element.id);
    expect(new Set(ids).size).toBe(ids.length);
    for (const side of ["Original", "Modified"]) {
      expect(screen.getByRole("group", { name: `${side} scenario` })).toBeDefined();
      for (const label of LABELS) expect(field(`${side} ${label}`)).toBeDefined();
    }
  });

  it("fills both sides from a supported pair and edits them independently (fixture)", () => {
    render(<ComparisonWorkflow />);
    pair("small_change");
    expect([field("Original Weekly km to date").value, field("Modified Weekly km to date").value]).toEqual(["28", "29"]);
    set("Modified Weekly km to date", "31");
    expect(field("Original Weekly km to date").value).toBe("28");
    expect(field("Supported fixture pair").value).toBe("");
  });

  it.each(["Original", "Modified"])("blocks invalid %s input and focuses it", async (side) => {
    const client = spyClient();
    render(<ComparisonWorkflow client={client} />);
    pair("small_change");
    set(`${side} Sleep hours last night`, "   ");
    await compare();
    expect(status()).toBe(`Not submitted: ${side.toLowerCase()} input is invalid.`);
    expect(document.activeElement).toBe(field(`${side} Sleep hours last night`));
    expect(field(`${side} Sleep hours last night`).getAttribute("aria-describedby")).toContain(`${side.toLowerCase()}-sleep`);
    expect(client.compare).not.toHaveBeenCalled();
  });

  it.each(["Original", "Modified"])("blocks ineligible %s input", async (side) => {
    const client = spyClient();
    render(<ComparisonWorkflow client={client} />);
    pair("small_change");
    set(`${side} Weekly km to date`, "60");
    await compare();
    expect(status()).toBe(`Not submitted: ${side.toLowerCase()} input is outside the explanation domain.`);
    expect(document.activeElement).toBe(field(`${side} Weekly km to date`));
    expect(client.compare).not.toHaveBeenCalled();
  });

  it("focuses invalid original fields before modified ones", async () => {
    render(<ComparisonWorkflow />);
    await compare();
    expect(status()).toBe("Not submitted: original input is invalid and modified input is invalid.");
    expect(document.activeElement).toBe(field("Original Weekly km to date"));
  });
});

describe("atomic comparison", () => {
  it("calls compare once with both requests and nothing else (fixture)", async () => {
    const client = spyClient();
    await run("decision_change", client);
    expect(client.compare).toHaveBeenCalledTimes(1);
    expect(client.compare.mock.calls[0][0]).toEqual({ original: PRESET_INPUTS.class0, modified: PRESET_INPUTS.class1 });
    expect(client.predict).not.toHaveBeenCalled();
    expect(client.explain).not.toHaveBeenCalled();
    expect(status()).toBe("Fixture comparison shown. Class transition: 0_to_1.");
    expect(screen.getByText("Synthetic fixture, not live inference")).toBeDefined();
  });

  it("reports an eligible unsupported pair, including after a swap (fixture)", async () => {
    render(<ComparisonWorkflow />);
    pair("small_change");
    await click("Swap scenarios");
    expect(field("Original Weekly km to date").value).toBe("29");
    await compare();
    expect(screen.getByRole("heading", { name: "No fixture available" })).toBeDefined();
    expect(shown()).toBe(false);
  });

  it("copies original to modified and finds no fixture for an unrecorded identical pair (fixture)", async () => {
    render(<ComparisonWorkflow />);
    pair("decision_change");
    await click("Copy original to modified");
    expect(field("Modified Weekly km to date").value).toBe("28");
    await compare();
    expect(screen.getByRole("heading", { name: "No fixture available" })).toBeDefined();
  });

  it.each(["edit original", "edit modified", "preset", "pair", "copy", "swap", "reset"])(
    "clears the result and ignores a late response after: %s",
    async (action) => {
      const resolvers: ((result: Result) => void)[] = [];
      const signals: AbortSignal[] = [];
      const client: Client = {
        compare: vi.fn((_request, call) => {
          signals.push(call!.signal!);
          return new Promise<Result>((resolve) => resolvers.push(resolve));
        }),
      };
      render(<ComparisonWorkflow client={client} />);
      pair("small_change");
      await compare();
      fireEvent.submit(screen.getByRole("form", { name: "Comparison inputs" }));
      expect(client.compare).toHaveBeenCalledTimes(1);

      if (action === "edit original") set("Original Weekly km to date", "30");
      if (action === "edit modified") set("Modified Weekly km to date", "30");
      if (action === "preset") set("Modified Synthetic preset", "class1");
      if (action === "pair") pair("decision_change");
      if (action === "copy") await click("Copy original to modified");
      if (action === "swap") await click("Swap scenarios");
      if (action === "reset") await click("Reset");

      expect(signals[0].aborted).toBe(true);
      await act(async () => resolvers[0]({ source: "fixture", kind: "success", data: body("small_change") }));
      expect(shown()).toBe(false);
    },
  );

  it("aborts on unmount", async () => {
    let signal: AbortSignal | undefined;
    const view = render(
      <ComparisonWorkflow client={{ compare: (_r, call) => ((signal = call!.signal), new Promise<Result>(() => {})) }} />,
    );
    pair("small_change");
    await compare();
    view.unmount();
    expect(signal!.aborted).toBe(true);
  });
});

describe("result", () => {
  it("shows the small change without an overall verdict but with its returned direction (fixture)", async () => {
    await run("small_change");
    const outputs = rows("Model outputs by scenario");
    expect(outputs[0]).toEqual(["Positive-class probability", "0.2227", "0.2279", "+0.0052"]);
    expect(outputs[1][3]).toBe("+0.0300");
    expect(screen.getByRole("table", { name: "Model outputs by scenario" }).textContent).not.toMatch(/toward|negligible|increase|decrease/i);
    expect(rows("Direction labels by feature")[0].slice(1)).toEqual(["toward_class_0", "toward_class_0", "toward_class_1"]);
    expect(rows("Input values by feature")[0].slice(1)).toEqual(["28", "29", "+1"]);
    const text = screen.getByRole("region", { name: "Attributions" }).textContent;
    expect(text).toContain("in logit units: above +0.02 is toward_class_1");
    expect(text).toContain("exactly +0.02 and −0.02 are negligible");
  });

  it("treats returned values and directions as authoritative (stand-in)", async () => {
    const data = body("small_change", (d) => {
      d.shared.threshold = 0.1;
      d.original.prediction.decision = 0; // deliberately inconsistent with the threshold
      d.differences.probability = -0.5;
      d.differences.logit = 9;
      d.differences.decision.transition = "1_to_0";
      d.features[0].delta_direction = "negligible";
    });
    await run("small_change", returning(data));
    const outputs = rows("Model outputs by scenario");
    expect(outputs[0][3]).toBe("-0.5000");
    expect(outputs[1][3]).toBe("+9.0000");
    expect(outputs[2].slice(1, 3)).toEqual(["0", "0"]);
    expect(rows("Direction labels by feature")[0][3]).toBe("negligible");
    expect(status()).toContain("1_to_0");
  });

  it("presents identical inputs with no ranked features and all rows (fixture)", async () => {
    await run("identical");
    expect(screen.getByText(/No features are ranked/)).toBeDefined();
    const table = rows("Attributions by feature");
    expect(table).toHaveLength(5);
    expect(table.every(([name, , , delta]) => name.endsWith("Unranked") && delta === "0.0000")).toBe(true);
    set("Chart view", "difference");
    expect(chart().getAttribute("data-limit")).toBe("1");
    expect(ticks()).toEqual(LABELS);
  });

  it("shares one axis across both series in the paired view (fixture)", async () => {
    await run("decision_change");
    expect(Number(chart().getAttribute("data-limit"))).toBeGreaterThanOrEqual(0.7);
    expect(chart().querySelectorAll('path[data-series="original"]')).toHaveLength(5);
    expect(chart().querySelectorAll('path[data-series="modified"]')).toHaveLength(5);
    expect(ticks()).toEqual(LABELS);
  });

  it("ranks one feature and leaves four unranked for the small change (fixture)", async () => {
    await run("small_change");
    set("Chart view", "difference");
    set("Display order", "ranked");
    const names = rows("Attributions by feature").map(([name]) => name);
    expect(names.map((n) => n.endsWith("Rank 1"))).toEqual([true, false, false, false, false]);
    expect(names.filter((n) => n.endsWith("Unranked"))).toHaveLength(4);
  });

  it("follows the returned ranking in chart and tables without mutating the response (stand-in copy)", async () => {
    const data = body("decision_change");
    const before = structuredClone(data);
    await run("decision_change", returning(data));
    set("Chart view", "difference");
    set("Display order", "ranked");
    const expected = ["Soreness score, evening", "Sleep hours last night", "Resting HR, morning", "Weekly km to date", "Prior injury flag"];
    expect(featureOrder("Attributions by feature")).toEqual(expected);
    expect(featureOrder("Direction labels by feature")).toEqual(expected);
    expect(ticks()).toEqual(expected);
    set("Chart view", "paired");
    expect(featureOrder("Attributions by feature")).toEqual(LABELS);
    expect(data).toEqual(before);
  });

  it("does not re-sort a ranking that differs from magnitude order (stand-in)", async () => {
    await run("decision_change", returning(body("decision_change", (d) => (d.ranking = ["prior_injury", "weekly_km_to_date"]))));
    set("Chart view", "difference");
    set("Display order", "ranked");
    expect(featureOrder("Attributions by feature")).toEqual([LABELS[4], LABELS[0], LABELS[1], LABELS[2], LABELS[3]]);
  });

  it("draws negative differences on their own side (stand-in)", async () => {
    await run("small_change", returning(body("small_change", (d) => (d.features[1].attribution.delta = -0.4))));
    set("Chart view", "difference");
    expect(chart().querySelector('path[data-sign="-1"]')?.getAttribute("data-feature")).toBe("sleep_hours_last_night");
  });

  it("shows shared baseline, both diagnostics and all notices without a PASS claim (fixture)", async () => {
    await run("small_change");
    expect(screen.getByRole("region", { name: "Baseline B0" }).textContent).toContain("not an ideal or healthy runner");
    expect(rows("Completeness by scenario")).toHaveLength(4);
    expect(rows("Completeness of the difference")[3][1]).toBe("0.01735");
    expect(screen.getByRole("region", { name: "Method and synthetic metadata" }).querySelectorAll("li li, ul.list-disc li")).toHaveLength(13);
    expect(document.body.textContent).not.toMatch(/\bPASS\b|passed/);
  });
});

describe("failures", () => {
  const titles: [ErrorFixtureId, string, RegExp][] = [
    ["media_type", "The request was rejected", /Status 415, code unsupported_media_type/],
    ["too_large", "The request was rejected", /Status 413, code comparison_request_too_large/],
    ["malformed_json", "The request was rejected", /Status 422, code malformed_comparison_json/],
    ["duplicate_key", "The request was rejected", /Status 422, code duplicate_json_key/],
    ["invalid_comparison", "The request was rejected", /modified Prior injury flag invalid_value/],
    ["outside_domain", "Outside the explanation domain", /Status 422, code outside_explanation_domain/],
    ["overloaded", "Service at capacity", /Retry after 1 s/],
    ["unavailable", "Service unavailable", /Retry after 5 s/],
    ["numerical", "Numerical check failed", /Status 503/],
    ["deadline", "Deadline exceeded", /Status 504/],
    ["disconnected", "", /Status 499, code client_disconnected/],
    ["transport_failure", "", /./],
    ["contract_mismatch", "", /./],
    ["field_validation", "", /Status 422/], // not a comparison shape: reported as a contract mismatch
  ];

  it.each(titles)("renders %s with no partial result (simulated fixture error)", async (id, title, text) => {
    const client = spyClient({ simulate: { compare: id } });
    await run("small_change", client);
    const heading = screen.getByRole("heading", { level: 3 });
    if (title) expect(heading.textContent).toBe(title);
    expect(heading.parentElement!.textContent).toMatch(text);
    expect(screen.queryByRole("table")).toBeNull();
    expect(client.compare).toHaveBeenCalledTimes(1);
    expect(ERROR_FIXTURES).toHaveProperty(id);
  });

  it("keeps field_validation distinct: the comparison reads that body as a mismatch", async () => {
    const result = await new FixtureClient({ simulate: { compare: "field_validation" } }).compare({
      original: PRESET_INPUTS.class0,
      modified: PRESET_INPUTS.class1,
    });
    expect(result.kind).toBe("contract_mismatch");
  });

  it("reports a thrown client error as a transport failure (stand-in)", async () => {
    await run("small_change", { compare: async () => Promise.reject(new Error("x")) });
    expect(screen.queryByRole("table")).toBeNull();
    expect(status()).not.toContain("shown");
  });
});
