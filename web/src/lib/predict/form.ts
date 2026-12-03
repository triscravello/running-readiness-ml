import { FEATURES, PREDICTION_BOUNDS, type Feature } from "../contracts/constants";
import { predictionRequestSchema, type PredictionRequest } from "../contracts/request";

/** What the user typed. Kept separate from the validated request type. */
export type FormValues = Record<Feature, string>;
export type FieldErrors = Partial<Record<Feature, string>>;

export const EMPTY_FORM: FormValues = {
  weekly_km_to_date: "",
  sleep_hours_last_night: "",
  resting_hr_morning: "",
  soreness_score_evening: "",
  prior_injury: "",
};

// Plain decimal notation with an optional exponent. Rejects "", "0x10", "Infinity" and "1,5".
const DECIMAL = /^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$/;

export type ParsedNumber = { ok: true; value: number } | { ok: false; error: string };

export function parseNumber(text: string): ParsedNumber {
  const trimmed = text.trim();
  if (trimmed === "") return { ok: false, error: "Enter a value." };
  if (!DECIMAL.test(trimmed)) return { ok: false, error: "Enter a number, such as 7 or 7.5." };
  const value = Number(trimmed);
  return Number.isFinite(value) ? { ok: true, value } : { ok: false, error: "Enter a finite number." };
}

const boundsMessage = (feature: Feature) => {
  if (feature === "prior_injury") return "Choose 0 or 1.";
  const [min, max] = PREDICTION_BOUNDS[feature];
  return `Enter a value from ${min} to ${max}.`;
};

export type ParsedForm = { ok: true; request: PredictionRequest } | { ok: false; errors: FieldErrors };

/** Parses the strings, then lets the unchanged wire schema decide validity. */
export function parseForm(values: FormValues): ParsedForm {
  const errors: FieldErrors = {};
  const candidate: Partial<Record<Feature, number>> = {};

  for (const feature of FEATURES) {
    const text = values[feature];
    if (feature === "prior_injury") {
      if (text === "0" || text === "1") candidate[feature] = Number(text);
      else errors[feature] = boundsMessage(feature);
      continue;
    }
    const parsed = parseNumber(text);
    if (parsed.ok) candidate[feature] = parsed.value;
    else errors[feature] = parsed.error;
  }

  const result = predictionRequestSchema.safeParse(candidate);
  if (result.success) return { ok: true, request: result.data };
  for (const issue of result.error.issues) {
    const feature = issue.path[0] as Feature;
    errors[feature] ??= boundsMessage(feature);
  }
  return { ok: false, errors };
}

export function formFrom(request: PredictionRequest): FormValues {
  return Object.fromEntries(FEATURES.map((feature) => [feature, String(request[feature])])) as FormValues;
}
