import type { Feature } from "./contracts/constants";

// Neutral labels: scale meanings and time windows are not documented in the contract sources.
export const FEATURE_LABELS: Record<Feature, string> = {
  weekly_km_to_date: "Weekly km to date",
  sleep_hours_last_night: "Sleep hours last night",
  resting_hr_morning: "Resting HR, morning",
  soreness_score_evening: "Soreness score, evening",
  prior_injury: "Prior injury flag",
};

/** Only units that a field name itself states. */
export const FEATURE_UNITS: Partial<Record<Feature, string>> = {
  weekly_km_to_date: "km",
  sleep_hours_last_night: "hours",
};
