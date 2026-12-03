// Presentation helpers only. Attributions are displayed as returned; nothing here is a model calculation.

export type DisplayOrder = "canonical" | "magnitude";

/**
 * Returns a new array. `explanation.v1` carries no ranking, so magnitude order is local display
 * sorting. Array.prototype.sort is stable, so exact ties keep the canonical order of the input.
 */
export function orderRows<T extends { attribution: number }>(rows: readonly T[], order: DisplayOrder): T[] {
  const copy = [...rows];
  if (order === "magnitude") copy.sort((a, b) => Math.abs(b.attribution) - Math.abs(a.attribution));
  return copy;
}

/** Half-width of a symmetric axis around zero that contains every value. 1 when all are zero. */
export function axisLimit(values: readonly number[]): number {
  const largest = Math.max(0, ...values.map(Math.abs));
  if (largest === 0) return 1;
  const unit = 10 ** Math.floor(Math.log10(largest));
  return Math.max(largest, Number((Math.ceil((largest / unit) * 2) / 2 * unit).toPrecision(12)));
}

/** Signed text. A nonzero value is never shown as zero. */
export function formatSigned(value: number): string {
  if (value === 0) return "0.0000";
  const size = Math.abs(value);
  const digits = size < 0.00005 ? size.toExponential(2) : size.toFixed(4);
  return `${value > 0 ? "+" : "-"}${digits}`;
}

export function directionText(value: number): string {
  if (value > 0) return "Toward the positive-class logit";
  if (value < 0) return "Away from the positive-class logit";
  return "No contribution";
}
