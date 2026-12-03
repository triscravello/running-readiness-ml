import type { ComparisonRequestErrorCode, ComparisonViolation, FieldIssue } from "../contracts/errors";
import type { ComparisonRequest, PredictionRequest } from "../contracts/request";
import type {
  ComparisonResponse,
  ExplanationResponse,
  HealthResponse,
  PredictionResponse,
} from "../contracts/responses";

export type Operation = "health" | "predict" | "explain" | "compare";

/** Frontend envelope metadata. Never part of a wire contract. Only fixtures exist today. */
export type ResultSource = "fixture";

/**
 * `httpStatus` is present only when a (fixture) wire response carried one. Outcomes decided in the
 * frontend, such as local validation or a missing fixture, have no status.
 */
export type ClientFailure =
  | { kind: "field_validation"; httpStatus?: 422; issues: FieldIssue[] }
  | { kind: "domain_violation"; httpStatus?: 422; code: "outside_explanation_domain"; violations: ComparisonViolation[] }
  | { kind: "comparison_request_error"; httpStatus: number; code: ComparisonRequestErrorCode; violations?: ComparisonViolation[] }
  | { kind: "overloaded"; httpStatus: 503; code: "explanation_overloaded"; retryAfterSeconds?: number }
  | { kind: "unavailable"; httpStatus: 503; code: "explanation_unavailable"; retryAfterSeconds?: number }
  | { kind: "numerical_failure"; httpStatus: 503; code: "explanation_numerical_check_failed" }
  | { kind: "deadline_exceeded"; httpStatus: 504; code: "explanation_deadline_exceeded" }
  | { kind: "cancelled"; httpStatus?: 499; code?: "client_disconnected" }
  | { kind: "no_fixture" }
  | { kind: "transport_failure" }
  | { kind: "contract_mismatch"; httpStatus?: number };

export type ClientResult<T> = { source: ResultSource } & ({ kind: "success"; data: T } | ClientFailure);

export interface CallOptions {
  signal?: AbortSignal;
}

export interface DashboardClient {
  health(options?: CallOptions): Promise<ClientResult<HealthResponse>>;
  predict(request: PredictionRequest, options?: CallOptions): Promise<ClientResult<PredictionResponse>>;
  explain(request: PredictionRequest, options?: CallOptions): Promise<ClientResult<ExplanationResponse>>;
  compare(request: ComparisonRequest, options?: CallOptions): Promise<ClientResult<ComparisonResponse>>;
}
