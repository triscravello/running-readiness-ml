import type { WireResponse } from "../lib/client/interpret";

const noStore = { "cache-control": "no-store" };

const coded = (status: number, code: string, message: string, extra: Record<string, string> = {}, violations?: unknown[]) => ({
  status,
  headers: { ...noStore, ...extra },
  body: { error: { code, message, ...(violations ? { violations } : {}) } },
});

/** Hand-authored copies of documented error responses. `null` means no response arrived. */
export const ERROR_FIXTURES = {
  field_validation: {
    status: 422,
    body: { detail: [{ type: "missing", loc: ["body", "prior_injury"], msg: "Field required" }] },
  },
  outside_domain: coded(422, "outside_explanation_domain", "The input is outside the explanation-eligibility ranges.", {}, [
    { feature: "weekly_km_to_date", min: 20, max: 45 },
  ]),
  overloaded: coded(503, "explanation_overloaded", "The explanation service is at capacity. Retry shortly.", { "retry-after": "1" }),
  unavailable: coded(503, "explanation_unavailable", "The explanation service is currently unavailable.", { "retry-after": "5" }),
  numerical: coded(503, "explanation_numerical_check_failed", "The explanation did not pass its numerical checks."),
  deadline: coded(504, "explanation_deadline_exceeded", "The explanation was not completed within its deadline."),
  disconnected: { status: 499, body: { error: { code: "client_disconnected" } } },
  too_large: coded(413, "comparison_request_too_large", "The comparison request body is too large."),
  media_type: coded(415, "unsupported_media_type", "The request must be uncompressed application/json in UTF-8."),
  malformed_json: coded(422, "malformed_comparison_json", "The request body is not strict JSON."),
  duplicate_key: coded(422, "duplicate_json_key", "The request body repeats a JSON object key."),
  invalid_comparison: coded(422, "invalid_comparison_request", "The comparison request is not valid.", {}, [
    { scenario: "modified", feature: "prior_injury", problem: "invalid_value" },
  ]),
  contract_mismatch: { status: 200, body: { unexpected: true } },
  transport_failure: null,
} satisfies Record<string, WireResponse | null>;

export type ErrorFixtureId = keyof typeof ERROR_FIXTURES;
