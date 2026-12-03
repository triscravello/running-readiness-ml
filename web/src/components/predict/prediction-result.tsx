import { FEATURES } from "../../lib/contracts/constants";
import type { PredictionRequest } from "../../lib/contracts/request";
import type { PredictionResponse } from "../../lib/contracts/responses";
import { FEATURE_LABELS } from "../../lib/features";
import { formatPair } from "../../lib/predict/format";

export const CLASS_NAMES = {
  0: "Class 0: not needs_recovery_next_day",
  1: "Class 1: needs_recovery_next_day",
} as const;

export function PredictionResult({ data, submitted }: { data: PredictionResponse; submitted: PredictionRequest }) {
  const [probability, threshold] = formatPair(data.probability, data.threshold);
  const description = `Positive-class output ${probability} on a scale from 0 to 1. Decision threshold ${threshold}.`;

  return (
    <div className="space-y-4 rounded-lg border border-slate-200 border-t-4 border-t-lime-500 bg-white p-4">
      <p className="inline-block rounded bg-amber-100 px-2 py-0.5 text-xs font-semibold uppercase text-amber-950">
        Synthetic fixture, not live inference
      </p>
      <div>
        <p className="text-sm text-slate-700">Returned class</p>
        <p className="text-xl font-bold break-words text-slate-900">{CLASS_NAMES[data.decision]}</p>
        <p className="mt-1 text-sm text-slate-700">
          A classifier output only. It does not establish readiness or health, and it is not a training instruction.
        </p>
      </div>

      <dl className="grid grid-cols-2 gap-3 text-sm">
        <div>
          <dt className="text-slate-700">Positive-class probability</dt>
          <dd className="font-mono text-lg break-all">{probability}</dd>
        </div>
        <div>
          <dt className="text-slate-700">Decision threshold</dt>
          <dd className="font-mono text-lg break-all">{threshold}</dd>
        </div>
      </dl>

      <div>
        <div role="img" aria-label={description} className="relative h-6 rounded bg-slate-200">
          <div className="h-full rounded-l bg-slate-600" style={{ width: `${data.probability * 100}%` }} />
          <div
            data-testid="threshold-marker"
            className="absolute -top-1 -bottom-1 w-1 -translate-x-1/2 bg-slate-900 ring-2 ring-white"
            style={{ left: `${data.threshold * 100}%` }}
          />
        </div>
        <div aria-hidden="true" className="mt-1 flex justify-between text-xs text-slate-700">
          <span>0</span>
          <span>1</span>
        </div>
        <p className="mt-1 text-xs text-slate-700">Filled bar: probability. Dark vertical line: threshold.</p>
      </div>

      <p className="text-sm text-slate-700">
        This number is a model output for the target needs_recovery_next_day, not a validated individual or medical
        probability.
      </p>

      <div className="grid gap-4 border-t border-slate-200 pt-3 text-sm sm:grid-cols-2">
        <div>
          <h3 className="font-semibold">Submitted inputs</h3>
          <ul>
            {FEATURES.map((feature) => (
              <li key={feature}>
                {FEATURE_LABELS[feature]}: {submitted[feature]}
              </li>
            ))}
          </ul>
        </div>
        <div>
          <h3 className="font-semibold">Synthetic model metadata</h3>
          <ul className="break-words">
            <li>Approach: {data.selected_approach}</li>
            <li>Device field: {data.device} (placeholder; nothing ran)</li>
          </ul>
        </div>
      </div>
    </div>
  );
}
