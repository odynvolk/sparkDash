import { formatSince } from "./formatSince";

interface LlmRates {
  generationTps: number;
  prefillTps: number | null;
  /** A prompt is mid-prefill (engines that publish counters only when a request finishes). */
  prefillActive?: boolean;
  /** A request is decoding even when the engine has not reported a rate. */
  decodeActive?: boolean;
  requestsRunning?: number | null;
  requestsWaiting?: number | null;
}

const serving = (tps: number | null | undefined) => typeof tps === "number" && Number.isFinite(tps) && tps > 0;

/**
 * True when the endpoint is neither generating nor prefilling right now. A prompt
 * that is mid-prefill counts as serving even when neither rate is positive.
 */
export function isLlmIdle(llm: LlmRates): boolean {
  const active = (value: number | null | undefined) =>
    typeof value === "number" && Number.isFinite(value) && value > 0;
  if (
    llm.prefillActive === true ||
    llm.decodeActive === true ||
    active(llm.requestsRunning) ||
    active(llm.requestsWaiting)
  ) {
    return false;
  }
  return !serving(llm.generationTps) && !serving(llm.prefillTps);
}

/**
 * "Idle · last served 12m ago", or plain "Idle" when the server has not seen
 * the endpoint serve since it started (lastActiveAt is in-memory only).
 */
export function idleLabel(lastActiveAt: number | null | undefined, now: number = Date.now()): string {
  const since = formatSince(lastActiveAt, now);
  return since ? `Idle · last served ${since} ago` : "Idle";
}
