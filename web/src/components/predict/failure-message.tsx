import type { ClientFailure } from "../../lib/client/types";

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
      return { title: "Outside the explanation domain", body: "The inputs are outside the explanation-eligibility ranges." };
    case "comparison_request_error":
      return { title: "The request was rejected", body: `Error code: ${failure.code}.` };
    case "overloaded":
      return { title: "Service at capacity", body: `Simulated overload.${retry(failure.retryAfterSeconds)}` };
    case "unavailable":
      return { title: "Service unavailable", body: `Simulated unavailability.${retry(failure.retryAfterSeconds)}` };
    case "numerical_failure":
      return { title: "Numerical check failed", body: "No result is shown." };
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
  return (
    <div className="rounded-lg border-2 border-slate-400 bg-white p-4">
      <h3 className="font-semibold text-slate-900">{title}</h3>
      <p className="mt-1 text-sm break-words text-slate-700">{body}</p>
    </div>
  );
}
