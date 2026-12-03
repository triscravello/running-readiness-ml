import type { ClientFailure } from "../../lib/client/types";
import { FEATURE_LABELS } from "../../lib/features";

const retry = (seconds?: number) => (seconds === undefined ? "" : ` Retry after ${seconds} s.`);

export function describeFailure(failure: ClientFailure): { title: string; body: string } {
  switch (failure.kind) {
    case "no_fixture":
      return {
        title: "No fixture available",
        body: "These inputs are valid, but no synthetic fixture exists for them. Nothing was estimated. Choose a preset to see a sample result.",
      };
    case "field_validation":
      return {
        title: "The request was rejected as invalid",
        body: failure.issues.map((issue) => `${issue.loc.join(".")}: ${issue.msg}`).join("; "),
      };
    case "domain_violation":
      return {
        title: "Outside the explanation domain",
        body: `The inputs are outside the explanation-eligibility ranges. ${failure.violations
          .map((v) => [v.scenario, v.feature && FEATURE_LABELS[v.feature], `(${v.min} to ${v.max})`].filter(Boolean).join(" "))
          .join("; ")}`,
      };
    case "comparison_request_error":
      return {
        title: "The request was rejected",
        body: [
          `Error code: ${failure.code}.`,
          ...(failure.violations ?? []).map((v) => [v.scenario, v.feature && FEATURE_LABELS[v.feature], v.problem].filter(Boolean).join(" ")),
        ].join(" "),
      };
    case "overloaded":
      return { title: "Service at capacity", body: `Simulated overload.${retry(failure.retryAfterSeconds)}` };
    case "unavailable":
      return { title: "Service unavailable", body: `Simulated unavailability.${retry(failure.retryAfterSeconds)}` };
    case "numerical_failure":
      return { title: "Numerical check failed", body: "The response reported a failed numerical check. No result is shown." };
    case "deadline_exceeded":
      return { title: "Deadline exceeded", body: "The request was not completed in time." };
    case "cancelled":
      return { title: "Request cancelled", body: "No result is shown." };
    case "transport_failure":
      return { title: "No response received", body: "The request did not complete. No substitute result is shown." };
    case "contract_mismatch":
      return { title: "Unexpected response", body: "The response did not match the expected contract and was discarded." };
  }
}

export function FailureMessage({ failure }: { failure: ClientFailure }) {
  const { title, body } = describeFailure(failure);
  const status = "httpStatus" in failure ? failure.httpStatus : undefined;
  const code = "code" in failure ? failure.code : undefined;
  return (
    <div className="rounded-lg border-2 border-slate-400 bg-white p-4">
      <h3 className="font-semibold text-slate-900">{title}</h3>
      <p className="mt-1 text-sm break-words text-slate-700">{body}</p>
      {(status !== undefined || code !== undefined) && (
        <p className="mt-2 text-xs break-words text-slate-700">
          {[status !== undefined && `Status ${status}`, code && `code ${code}`].filter(Boolean).join(", ")}. Fixture
          mode: this is not an error from a live service.
        </p>
      )}
    </div>
  );
}
