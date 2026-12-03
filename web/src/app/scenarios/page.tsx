import type { Metadata } from "next";
import { GoverningNotice } from "../../components/governing-notice";
import { ComparisonWorkflow } from "../../components/scenarios/comparison-workflow";

export const metadata: Metadata = { title: "Scenarios · Running Readiness" };

export default function ScenariosPage() {
  return (
    <div className="space-y-6">
      <h1 className="text-3xl font-bold tracking-tight">Scenario comparison</h1>
      <p className="max-w-2xl text-slate-700">
        Compare sample model outputs for two hypothetical inputs. Every difference is modified minus original. Only
        predefined fixture pairs have results.
      </p>
      <GoverningNotice />
      <ComparisonWorkflow />
    </div>
  );
}
