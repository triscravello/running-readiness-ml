// Presentation ordering only. Rank membership and rank order come from the response.

export type ComparisonOrder = "canonical" | "ranked";

/** Ranked features in returned order, then the rest in canonical (input) order. Returns a new array. */
export function orderByRanking<T extends { feature: string }>(
  rows: readonly T[],
  ranking: readonly string[],
  order: ComparisonOrder,
): T[] {
  if (order === "canonical") return [...rows];
  return [
    ...ranking.flatMap((feature) => rows.filter((row) => row.feature === feature)),
    ...rows.filter((row) => !ranking.includes(row.feature)),
  ];
}

/** A ranking that names a feature twice is malformed. It is rejected, never repaired. */
export const hasRepeatedEntries = (ranking: readonly string[]) => new Set(ranking).size !== ranking.length;
