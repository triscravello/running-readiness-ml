import type { Metadata } from "next";
import { ExplanationWorkflow } from "../../components/explain/explanation-workflow";
import { GoverningNotice } from "../../components/governing-notice";

export const metadata: Metadata = { title: "Explain · Running Readiness" };

export default function ExplainPage() {
  return (
    <div className="space-y-6">
      <h1 className="text-3xl font-bold tracking-tight">Explanation</h1>
      <p className="max-w-2xl text-slate-700">
        Inspect sample Integrated Gradients attributions for the target needs_recovery_next_day. Only predefined presets
        inside the explanation domain have results.
      </p>
      <GoverningNotice />
      <ExplanationWorkflow />
    </div>
  );
}
