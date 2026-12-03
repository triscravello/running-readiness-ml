import type { Metadata } from "next";
import { GoverningNotice } from "../../components/governing-notice";
import { PredictionWorkflow } from "../../components/predict/prediction-workflow";

export const metadata: Metadata = { title: "Predict · Running Readiness" };

export default function PredictPage() {
  return (
    <div className="space-y-6">
      <h1 className="text-3xl font-bold tracking-tight">Prediction</h1>
      <p className="max-w-2xl text-slate-700">
        Look up a synthetic sample output for five inputs. The positive class is needs_recovery_next_day. Only the
        predefined presets have results.
      </p>
      <GoverningNotice />
      <PredictionWorkflow />
    </div>
  );
}
