import type { z } from "zod";
import {
  COMPARISON_ERROR_STATUS,
  clientDisconnectedSchema,
  comparisonErrorSchema,
  explanationErrorSchema,
  fieldValidationErrorSchema,
  type ComparisonRequestErrorCode,
} from "../contracts/errors";
import type { ClientFailure, Operation } from "./types";

export interface WireResponse {
  status: number;
  headers?: Record<string, string>;
  body: unknown;
}

type Interpreted<T> = { kind: "success"; data: T } | ClientFailure;

function retryAfter(response: WireResponse): number | undefined {
  const value = response.headers?.["retry-after"];
  return value !== undefined && /^\d+$/.test(value) ? Number(value) : undefined;
}

/** Turns one wire response into a typed outcome. Anything unrecognised is a contract mismatch. */
export function interpretResponse<T>(
  operation: Operation,
  schema: z.ZodType<T>,
  response: WireResponse,
): Interpreted<T> {
  const { status, body } = response;
  const mismatch = { kind: "contract_mismatch", httpStatus: status } as const;

  if (status === 200) {
    const parsed = schema.safeParse(body);
    return parsed.success ? { kind: "success", data: parsed.data } : mismatch;
  }
  if (status === 422 && (operation === "predict" || operation === "explain")) {
    const parsed = fieldValidationErrorSchema.safeParse(body);
    if (parsed.success) return { kind: "field_validation", httpStatus: 422, issues: parsed.data.detail };
  }
  if (operation !== "explain" && operation !== "compare") return mismatch;
  if (status === 499) {
    return clientDisconnectedSchema.safeParse(body).success
      ? { kind: "cancelled", httpStatus: 499, code: "client_disconnected" }
      : mismatch;
  }

  const errorSchema = operation === "compare" ? comparisonErrorSchema : explanationErrorSchema;
  const parsed = errorSchema.safeParse(body);
  if (!parsed.success) return mismatch;
  const { code, violations } = parsed.data.error;
  if (COMPARISON_ERROR_STATUS[code] !== status) return mismatch;

  switch (code) {
    case "outside_explanation_domain":
      return { kind: "domain_violation", httpStatus: 422, code, violations: violations ?? [] };
    case "explanation_overloaded":
      return { kind: "overloaded", httpStatus: 503, code, retryAfterSeconds: retryAfter(response) };
    case "explanation_unavailable":
      return { kind: "unavailable", httpStatus: 503, code, retryAfterSeconds: retryAfter(response) };
    case "explanation_numerical_check_failed":
      return { kind: "numerical_failure", httpStatus: 503, code };
    case "explanation_deadline_exceeded":
      return { kind: "deadline_exceeded", httpStatus: 504, code };
    default:
      return {
        kind: "comparison_request_error",
        httpStatus: status,
        code: code satisfies ComparisonRequestErrorCode,
        violations,
      };
  }
}
