/**
 * Formats a probability and threshold with at least four decimals, adding more until two unequal
 * values no longer look equal. Display only: the class always comes from the response.
 */
export function formatPair(probability: number, threshold: number): [string, string] {
  let digits = 4;
  while (digits < 20 && probability !== threshold && probability.toFixed(digits) === threshold.toFixed(digits)) {
    digits += 1;
  }
  if (probability !== threshold && probability.toFixed(digits) === threshold.toFixed(digits)) {
    return [String(probability), String(threshold)];
  }
  return [probability.toFixed(digits), threshold.toFixed(digits)];
}
