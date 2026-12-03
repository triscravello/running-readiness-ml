import Link from "next/link";
import { EXPLANATION_RANGES, FEATURES, PREDICTION_BOUNDS, type Feature } from "../lib/contracts/constants";
import { FEATURE_LABELS } from "../lib/features";
import { GoverningNotice } from "./governing-notice";

const CAPABILITIES = [
  {
    title: "Prediction",
    link: { href: "/predict", label: "Open the prediction workflow" },
    body: "A two-class output with a probability and the returned decision threshold. Class 1 is needs_recovery_next_day.",
  },
  {
    title: "Explanation",
    link: { href: "/explain", label: "Open the explanation workflow" },
    body: "Integrated Gradients attributions showing how the model's logit differs from a development-mean baseline.",
  },
  {
    title: "Scenario comparison",
    link: { href: "/scenarios", label: "Open the scenario comparison" },
    body: "Differences between two hypothetical inputs, always modified minus original.",
  },
];

const LIMITATIONS = [
  "The model was developed on synthetic data. Generalization, medical validity and coaching validity are not established.",
  "Class 0 does not show that a runner is ready or healthy.",
  "Attributions describe model behaviour. They are not causes.",
  "The baseline is not an ideal or healthy runner.",
  "The historical v1 preprocessing used development-wide mean imputation before splitting, and holdout independence is not restored.",
  "Full operational acceptance of the backend is FAIL and its packaged operation is not verified. Nothing here is production ready.",
];

const range = (feature: Feature, [min, max]: readonly [number, number]) =>
  feature === "prior_injury" ? `${min} or ${max}` : `${min} to ${max}`;

export function Overview() {
  return (
    <div className="space-y-10">
      <section aria-labelledby="purpose" className="space-y-4">
        <h1 id="purpose" className="text-3xl font-bold tracking-tight text-slate-900 sm:text-4xl">
          Explore sample model outputs for five inputs
        </h1>
        <p className="max-w-2xl text-slate-700">
          An educational dashboard about model behaviour. The values shown are hand-authored samples, no model runs here, and
          nothing describes the state of any person.
        </p>
        <GoverningNotice />
      </section>

      <section aria-labelledby="status">
        <h2 id="status" className="text-xl font-semibold text-slate-900">Available now</h2>
        <p className="mt-2 text-slate-700">
          <strong>Available:</strong> this overview, plus prediction, explanation and scenario comparison in fixture mode.
        </p>
        <ul className="mt-4 grid gap-4 md:grid-cols-3">
          {CAPABILITIES.map((item) => (
            <li key={item.title} className="rounded-lg border border-slate-200 border-t-4 border-t-lime-500 bg-white p-4">
              <p className="inline-block rounded bg-slate-100 px-2 py-0.5 text-xs font-semibold uppercase text-slate-700">
                Available in fixture mode
              </p>
              <h3 className="mt-2 font-semibold text-slate-900">{item.title}</h3>
              <p className="mt-1 text-sm text-slate-700">{item.body}</p>
              <Link href={item.link.href} className="mt-3 inline-block font-semibold text-slate-900 underline">
                {item.link.label}
              </Link>
            </li>
          ))}
        </ul>
      </section>

      <section aria-labelledby="inputs">
        <h2 id="inputs" className="text-xl font-semibold text-slate-900">Model inputs</h2>
        <p className="mt-2 text-slate-700">Explanations accept a narrower range than predictions.</p>
        <ol className="mt-4 divide-y divide-slate-200 rounded-lg border border-slate-200 bg-white">
          {FEATURES.map((feature) => (
            <li key={feature} className="grid gap-1 px-4 py-3 text-sm sm:grid-cols-3">
              <span className="font-medium text-slate-900">{FEATURE_LABELS[feature]}</span>
              <span className="text-slate-700">Prediction: {range(feature, PREDICTION_BOUNDS[feature])}</span>
              <span className="text-slate-700">Explanation: {range(feature, EXPLANATION_RANGES[feature])}</span>
            </li>
          ))}
        </ol>
      </section>

      <section aria-labelledby="limits">
        <h2 id="limits" className="text-xl font-semibold text-slate-900">Development-only limitations</h2>
        <ul className="mt-3 list-disc space-y-2 pl-5 text-slate-700">
          {LIMITATIONS.map((text) => (
            <li key={text}>{text}</li>
          ))}
        </ul>
      </section>
    </div>
  );
}
