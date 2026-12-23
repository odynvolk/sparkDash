import type { LlmMetrics } from "../api/types";

/** Match by explicit port first; only an unported entry may use its position. */
export function findLlmMetricsForPort(
  metricsLlm: LlmMetrics[] | null | undefined,
  port: number,
  portIndex: number,
  allowPositional = true
): LlmMetrics | null {
  const explicit = metricsLlm?.find((entry) => entry?.port != null && entry.port === port);
  if (explicit) return explicit;
  const positioned = metricsLlm?.[portIndex];
  return allowPositional && positioned?.port == null ? (positioned ?? null) : null;
}
