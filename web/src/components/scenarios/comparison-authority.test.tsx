// @vitest-environment jsdom
// STAND-IN CLIENT TESTS. The altered bodies are deliberately implausible so that any recomputation in the
// browser would show. No real backend could be assumed to send them; they say nothing about compatibility.
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeAll, expect, it, vi } from "vitest";
import responses from "../../fixtures/responses.json";
import type { DashboardClient } from "../../lib/client/types";
import { comparisonResponseSchema, type ComparisonResponse } from "../../lib/contracts/responses";
import { ComparisonWorkflow } from "./comparison-workflow";

beforeAll(() => {
  vi.stubGlobal("ResizeObserver", class {
    observe() {}
    unobserve() {}
    disconnect() {}
  });
});
afterEach(cleanup);

const body = (change: (draft: ComparisonResponse) => void = () => {}) => {
  const draft = comparisonResponseSchema.parse(structuredClone(responses.comparisons.small_change));
  change(draft);
  return draft;
};
const returning = (data: ComparisonResponse): Pick<DashboardClient, "compare"> => ({
  compare: async () => ({ source: "fixture", kind: "success", data }),
});
const select = (label: string, value: string) => fireEvent.change(screen.getByLabelText(label), { target: { value } });
const click = (name: string) => act(async () => void fireEvent.click(screen.getByRole("button", { name })));
const run = async (data?: ComparisonResponse) => {
  render(<ComparisonWorkflow client={data && returning(data)} />);
  select("Supported fixture pair", "small_change");
  await click("Compare fixtures");
};
const rows = (caption: string) =>
  within(screen.getByRole("table", { name: caption }))
    .getAllByRole("row")
    .slice(1)
    .map((row) => [...row.children].map((cell) => cell.textContent!));
const status = () => screen.getByRole("status", { name: "Request status" }).textContent;

it("shows each returned direction field in its own column", async () => {
  await run(
    body((d) => {
      d.features[0].original_direction = "toward_class_1";
      d.features[0].modified_direction = "negligible";
      d.features[0].delta_direction = "toward_class_0";
    }),
  );
  expect(rows("Direction labels by feature")[0].slice(1)).toEqual(["toward_class_1", "negligible", "toward_class_0"]);
});

it("shows the returned threshold, probabilities, logits, margins and input differences", async () => {
  await run(
    body((d) => {
      d.shared.threshold = 0.1234;
      d.original.prediction = { probability: 0.9111, decision: 0, logit: -7.5, decision_margin: 4.25 };
      d.modified.prediction = { probability: 0.0222, decision: 1, logit: 6.5, decision_margin: -3.75 };
      d.features[0].input.delta = 123;
    }),
  );
  const outputs = rows("Model outputs by scenario");
  expect(outputs[0].slice(1, 3)).toEqual(["0.9111", "0.0222"]);
  expect(outputs[1].slice(1, 3)).toEqual(["-7.5000", "+6.5000"]);
  expect(outputs[2].slice(1, 3)).toEqual(["0", "1"]);
  expect(outputs[3].slice(1, 3)).toEqual(["+4.2500", "-3.7500"]);
  expect(screen.getByText("Returned decision threshold:", { exact: false }).textContent).toContain("0.1234");
  expect(rows("Input values by feature")[0][3]).toBe("+123");
});

it("shows the returned class transition", async () => {
  await run(body((d) => (d.differences.decision.transition = "1_to_0")));
  expect(status()).toContain("1_to_0");
  expect(screen.getByText("Class transition:", { exact: false, selector: "li" }).textContent).toBe("Class transition: 1_to_0");
});

it("rejects a repeated ranking entry visibly instead of de-duplicating it", async () => {
  await run(body((d) => (d.ranking = ["weekly_km_to_date", "weekly_km_to_date"])));
  expect(screen.getByRole("heading", { name: "Malformed ranking" })).toBeDefined();
  expect(status()).toBe("Comparison not shown: the response ranking is malformed.");
  expect(screen.queryByRole("table")).toBeNull();
});

it("keeps a displayed result when Custom values is selected without changing inputs (fixture)", async () => {
  await run();
  select("Original Synthetic preset", "");
  select("Modified Synthetic preset", "");
  select("Supported fixture pair", "");
  expect(screen.getByRole("heading", { name: "Summary" })).toBeDefined();
  expect((screen.getByLabelText("Original Weekly km to date") as HTMLInputElement).value).toBe("28");
});

it("clears a displayed result when a preset or an edit replaces inputs (fixture)", async () => {
  await run();
  select("Modified Synthetic preset", "class1");
  expect(screen.queryByRole("heading", { name: "Summary" })).toBeNull();
  select("Supported fixture pair", "small_change");
  await click("Compare fixtures");
  select("Original Weekly km to date", "30");
  expect(screen.queryByRole("heading", { name: "Summary" })).toBeNull();
});

it("aborts a pending comparison on unmount and does not submit it twice", async () => {
  const signals: (AbortSignal | undefined)[] = [];
  const view = render(
    <ComparisonWorkflow
      client={{ compare: (_request, options) => (signals.push(options?.signal), new Promise(() => {})) }}
    />,
  );
  select("Supported fixture pair", "small_change");
  await click("Compare fixtures");
  await act(async () => void fireEvent.submit(screen.getByRole("button", { name: "Compare fixtures" }).closest("form")!));
  expect(signals).toHaveLength(1);
  view.unmount();
  expect(signals[0]!.aborted).toBe(true);
});
