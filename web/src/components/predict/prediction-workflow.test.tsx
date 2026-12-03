// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { PRESET_INPUTS, type PresetId } from "../../fixtures/presets";
import { FixtureClient } from "../../lib/client/fixture-client";
import type { ClientResult, DashboardClient } from "../../lib/client/types";
import type { PredictionResponse } from "../../lib/contracts/responses";
import { PredictionWorkflow } from "./prediction-workflow";

afterEach(cleanup);

type Client = Pick<DashboardClient, "predict">;

const field = (name: string) => screen.getByLabelText(name) as HTMLInputElement;
const km = () => field("Weekly km to date");
const type = (element: HTMLElement, value: string) => fireEvent.change(element, { target: { value } });
const choose = (id: PresetId) => type(field("Synthetic preset"), id);
const submit = () => act(async () => void fireEvent.click(screen.getByRole("button", { name: "Get fixture prediction" })));
const reset = () => fireEvent.click(screen.getByRole("button", { name: "Reset" }));
const status = () => screen.getByRole("status").textContent;
const resultShown = () => screen.queryByText("Returned class") !== null;

const spyClient = () => {
  const fixture = new FixtureClient();
  const predict = vi.fn<Client["predict"]>((request, options) => fixture.predict(request, options));
  return { predict };
};

const success = (data: Partial<PredictionResponse>): ClientResult<PredictionResponse> => ({
  source: "fixture",
  kind: "success",
  data: { probability: 0.2, decision: 0, threshold: 0.5, device: "none", selected_approach: "synthetic_fixture", ...data },
});
const returning = (result: ClientResult<PredictionResponse>): Client => ({ predict: async () => result });

/** A client whose responses the test releases by hand. */
const deferredClient = () => {
  const pending: ((result: ClientResult<PredictionResponse>) => void)[] = [];
  const signals: AbortSignal[] = [];
  const predict = vi.fn<Client["predict"]>((_request, options) => {
    signals.push(options!.signal!);
    return new Promise((resolve) => pending.push(resolve));
  });
  return { predict, signals, resolve: (index: number, result: ClientResult<PredictionResponse>) => act(async () => pending[index](result)) };
};

describe("form", () => {
  it("starts empty with no result", () => {
    render(<PredictionWorkflow />);
    expect(km().value).toBe("");
    expect(status()).toContain("No result yet");
    expect(resultShown()).toBe(false);
  });

  it("populates every field from a preset and marks edits as custom", () => {
    render(<PredictionWorkflow />);
    choose("class1");
    expect([km(), field("Sleep hours last night"), field("Resting HR, morning"), field("Soreness score, evening"), field("Prior injury flag")].map((e) => e.value))
      .toEqual(["42", "5.8", "56", "8", "1"]);
    type(km(), "41");
    expect(field("Synthetic preset").value).toBe("");
  });

  it("blocks invalid input, links errors to fields and focuses the first one", async () => {
    const client = spyClient();
    render(<PredictionWorkflow client={client} />);
    choose("class0");
    type(field("Sleep hours last night"), "   ");
    type(field("Resting HR, morning"), "abc");
    await submit();
    expect(client.predict).not.toHaveBeenCalled();
    expect(status()).toBe("2 fields need attention.");
    const sleep = field("Sleep hours last night");
    expect(document.activeElement).toBe(sleep);
    expect(sleep.getAttribute("aria-invalid")).toBe("true");
    const described = sleep.getAttribute("aria-describedby")!.split(" ").map((id) => document.getElementById(id)!.textContent);
    expect(described).toContain("Error: Enter a value.");
    expect(km().getAttribute("aria-invalid")).toBeNull();
  });

  it("gives no control a name, so values cannot be serialized into a URL", () => {
    const { container } = render(<PredictionWorkflow />);
    expect(container.querySelectorAll("[name]")).toHaveLength(0);
  });

  it("reset clears values, errors and results", async () => {
    render(<PredictionWorkflow />);
    choose("class0");
    await submit();
    reset();
    expect(km().value).toBe("");
    expect(field("Synthetic preset").value).toBe("");
    expect(resultShown()).toBe(false);
    expect(status()).toContain("No result yet");
    await submit();
    expect(screen.getAllByText(/^Error:/)).toHaveLength(5);
    reset();
    expect(screen.queryByText(/^Error:/)).toBeNull();
  });
});

describe("results", () => {
  it.each([
    ["class0", "Class 0: not needs_recovery_next_day", "0.2227"],
    ["class1", "Class 1: needs_recovery_next_day", "0.8909"],
    ["near_threshold", "Class 0: not needs_recovery_next_day", "0.4975"],
  ] as const)("renders the %s fixture", async (id, name, probability) => {
    const client = spyClient();
    render(<PredictionWorkflow client={client} />);
    choose(id);
    await submit();
    expect(client.predict).toHaveBeenCalledWith(PRESET_INPUTS[id], expect.anything());
    expect(screen.getByText(name)).toBeDefined();
    expect(screen.getByText(probability)).toBeDefined();
    expect(screen.getByText("0.5000")).toBeDefined();
    expect(screen.getByText("Synthetic fixture, not live inference")).toBeDefined();
    expect(screen.getByRole("img").getAttribute("aria-label")).toContain(`output ${probability}`);
  });

  it("shows the returned class and threshold even if they disagree with the probability", async () => {
    render(<PredictionWorkflow client={returning(success({ probability: 0.9, decision: 0, threshold: 0.95 }))} />);
    choose("class0");
    await submit();
    expect(screen.getByText("Class 0: not needs_recovery_next_day")).toBeDefined();
    expect(screen.getByText("0.9500")).toBeDefined();
    expect(screen.getByTestId("threshold-marker").style.left).toBe("95%");
    cleanup();

    render(<PredictionWorkflow client={returning(success({ probability: 0.1, decision: 1 }))} />);
    choose("class0");
    await submit();
    expect(screen.getByText("Class 1: needs_recovery_next_day")).toBeDefined();
  });

  it("does not round a near-threshold probability up to the threshold", async () => {
    render(<PredictionWorkflow client={returning(success({ probability: 0.49999999 }))} />);
    choose("class0");
    await submit();
    expect(screen.getByText("0.49999999")).toBeDefined();
    expect(screen.getByText("0.50000000")).toBeDefined();
  });

  it("reports no fixture for other valid input without estimating", async () => {
    render(<PredictionWorkflow />);
    choose("class0");
    type(km(), "30");
    await submit();
    expect(screen.getByRole("heading", { name: "No fixture available" })).toBeDefined();
    expect(resultShown()).toBe(false);
    expect(screen.queryByRole("img")).toBeNull();
  });

  it("predicts outside the explanation domain and says so", async () => {
    render(<PredictionWorkflow />);
    choose("outside_eligibility");
    expect(screen.getByText("Outside the explanation domain", { selector: "p" })).toBeDefined();
    await submit();
    expect(screen.getByText("Class 1: needs_recovery_next_day")).toBeDefined();
  });

  it.each([
    ["field_validation", "The request was rejected as invalid"],
    ["transport_failure", "No response received"],
    ["contract_mismatch", "Unexpected response"],
  ] as const)("renders simulated %s without a result", async (id, title) => {
    render(<PredictionWorkflow client={new FixtureClient({ simulate: { predict: id } })} />);
    choose("class0");
    await submit();
    expect(screen.getByRole("heading", { name: title })).toBeDefined();
    expect(resultShown()).toBe(false);
  });

  it.each([
    [{ kind: "overloaded", httpStatus: 503, code: "explanation_overloaded", retryAfterSeconds: 1 }, "Service at capacity"],
    [{ kind: "unavailable", httpStatus: 503, code: "explanation_unavailable", retryAfterSeconds: 5 }, "Service unavailable"],
    [{ kind: "deadline_exceeded", httpStatus: 504, code: "explanation_deadline_exceeded" }, "Deadline exceeded"],
    [{ kind: "cancelled" }, "Request cancelled"],
  ] as const)("renders a typed $kind outcome", async (failure, title) => {
    render(<PredictionWorkflow client={returning({ source: "fixture", ...failure })} />);
    choose("class0");
    await submit();
    expect(screen.getByRole("heading", { name: title })).toBeDefined();
  });

  it("handles a client that throws", async () => {
    render(<PredictionWorkflow client={{ predict: async () => Promise.reject(new Error("boom")) }} />);
    choose("class0");
    await submit();
    expect(screen.getByRole("heading", { name: "No response received" })).toBeDefined();
  });
});

describe("stale results", () => {
  it("clears the result when an input changes", async () => {
    render(<PredictionWorkflow />);
    choose("class0");
    await submit();
    expect(resultShown()).toBe(true);
    type(km(), "29.5");
    expect(resultShown()).toBe(false);
    expect(status()).toBe("Inputs changed. The previous result was cleared.");
  });

  it("clears the result when another preset is chosen", async () => {
    render(<PredictionWorkflow />);
    choose("class0");
    await submit();
    choose("class1");
    expect(resultShown()).toBe(false);
  });

  it("prevents a duplicate submission while pending", async () => {
    const client = deferredClient();
    render(<PredictionWorkflow client={client} />);
    choose("class0");
    await submit();
    const button = screen.getByRole("button", { name: "Get fixture prediction" }) as HTMLButtonElement;
    expect(button.disabled).toBe(true);
    await act(async () => void fireEvent.submit(screen.getByRole("form", { name: "Prediction inputs" })));
    expect(client.predict).toHaveBeenCalledTimes(1);
  });

  it.each([
    ["an edit", () => type(km(), "33")],
    ["a reset", reset],
  ])("ignores a response that arrives after %s", async (_name, interrupt) => {
    const client = deferredClient();
    render(<PredictionWorkflow client={client} />);
    choose("class0");
    await submit();
    act(() => void interrupt());
    expect(client.signals[0].aborted).toBe(true);
    await client.resolve(0, success({}));
    expect(resultShown()).toBe(false);
  });

  it("never lets an older response overwrite a newer submission", async () => {
    const client = deferredClient();
    render(<PredictionWorkflow client={client} />);
    choose("class0");
    await submit();
    choose("class1");
    await submit();
    await client.resolve(1, success({ probability: 0.9, decision: 1 }));
    await client.resolve(0, success({ probability: 0.2, decision: 0 }));
    expect(screen.getByText("Class 1: needs_recovery_next_day")).toBeDefined();
    expect(screen.queryByText("Class 0: not needs_recovery_next_day")).toBeNull();
  });
});
