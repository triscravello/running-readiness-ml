import type { z } from "zod";
import { ERROR_FIXTURES, type ErrorFixtureId } from "../../fixtures/errors";
import { findComparison, findExplanation, findPrediction, HEALTH_FIXTURE } from "../../fixtures/presets";
import type { FieldIssue } from "../contracts/errors";
import {
  comparisonRequestSchema,
  explanationViolations,
  predictionRequestSchema,
  type ComparisonRequest,
  type PredictionRequest,
} from "../contracts/request";
import {
  comparisonResponseSchema,
  explanationResponseSchema,
  healthResponseSchema,
  predictionResponseSchema,
} from "../contracts/responses";
import { interpretResponse } from "./interpret";
import type { CallOptions, ClientFailure, ClientResult, DashboardClient, Operation } from "./types";

export interface FixtureClientOptions {
  /** Explicit developer control: force one documented failure for an operation. */
  simulate?: Partial<Record<Operation, ErrorFixtureId>>;
}

const issuesFrom = (error: z.ZodError): FieldIssue[] =>
  error.issues.map((issue) => ({
    type: issue.code,
    loc: ["body", ...issue.path.map((part) => (typeof part === "number" ? part : String(part)))],
    msg: issue.message,
  }));

const fixture = <T>(outcome: { kind: "success"; data: T } | ClientFailure): ClientResult<T> => ({
  source: "fixture",
  ...outcome,
});

/** In-process lookup of known presets. No network, no randomness, no model arithmetic. */
export class FixtureClient implements DashboardClient {
  constructor(private readonly options: FixtureClientOptions = {}) {}

  async health(call?: CallOptions) {
    return this.respond("health", healthResponseSchema, HEALTH_FIXTURE, call);
  }

  async predict(request: PredictionRequest, call?: CallOptions) {
    const parsed = predictionRequestSchema.safeParse(request);
    if (!parsed.success) return fixture<never>({ kind: "field_validation", issues: issuesFrom(parsed.error) });
    return this.respond("predict", predictionResponseSchema, findPrediction(parsed.data), call);
  }

  async explain(request: PredictionRequest, call?: CallOptions) {
    const parsed = predictionRequestSchema.safeParse(request);
    if (!parsed.success) return fixture<never>({ kind: "field_validation", issues: issuesFrom(parsed.error) });
    const violations = explanationViolations(parsed.data);
    if (violations.length > 0) {
      return fixture<never>({ kind: "domain_violation", code: "outside_explanation_domain", violations });
    }
    return this.respond("explain", explanationResponseSchema, findExplanation(parsed.data), call);
  }

  async compare(request: ComparisonRequest, call?: CallOptions) {
    const parsed = comparisonRequestSchema.safeParse(request);
    if (!parsed.success) return fixture<never>({ kind: "field_validation", issues: issuesFrom(parsed.error) });
    const violations = (["original", "modified"] as const).flatMap((scenario) =>
      explanationViolations(parsed.data[scenario]).map((violation) => ({ scenario, ...violation })),
    );
    if (violations.length > 0) {
      return fixture<never>({ kind: "domain_violation", code: "outside_explanation_domain", violations });
    }
    return this.respond("compare", comparisonResponseSchema, findComparison(parsed.data), call);
  }

  private respond<T>(
    operation: Operation,
    schema: z.ZodType<T>,
    body: unknown,
    call?: CallOptions,
  ): ClientResult<T> {
    if (call?.signal?.aborted) return fixture<T>({ kind: "cancelled" });
    const simulated = this.options.simulate?.[operation];
    if (simulated) {
      const wire = ERROR_FIXTURES[simulated];
      if (wire === null) return fixture<T>({ kind: "transport_failure" });
      return fixture(interpretResponse(operation, schema, wire));
    }
    if (body === undefined) return fixture<T>({ kind: "no_fixture" });
    return fixture(interpretResponse(operation, schema, { status: 200, body }));
  }
}
