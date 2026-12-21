import { llmKey } from "./historyTiers.js";

const finite = (v) => typeof v === "number" && Number.isFinite(v);

/** Counters older than this are a gap, not one sample. */
const MAX_GAP_MS = 60_000;

/** Delta of two cumulative counters; null on first sample or reset. */
function delta(current, previous) {
  if (!finite(current) || current < 0) return { delta: null, next: previous };
  if (!finite(previous)) return { delta: null, next: current };
  if (current < previous) return { delta: null, next: current };
  return { delta: current - previous, next: current };
}

const counterFields = [
  ["prefillSeconds", "prefillSecondsTotal"],
  ["prefillCount", "prefillCountTotal"],
  ["decodeSeconds", "decodeSecondsTotal"],
  ["decodeCount", "decodeCountTotal"],
  ["ttftTime", "ttftSecondsTotal"],
  ["ttftCount", "ttftCountTotal"],
  ["latencyTime", "latencySecondsTotal"],
  ["latencyCount", "latencyCountTotal"],
  ["tpotTime", "tpotSecondsTotal"],
  ["tpotCount", "tpotCountTotal"],
  ["preemptions", "preemptionsTotal"],
  ["promptTokens", "totalPromptTokens"],
  ["cachedTokens", "totalCachedTokens"],
  ["genTokens", "totalOutputTokens"],
  ["decodeRounds", "decodeRoundsTotal"],
];

function counterValues(entry) {
  return counterFields.map(([name, field]) => [name, entry[field]]);
}

function seedCounters(state, entry) {
  for (const [name, current] of counterValues(entry)) {
    state.prev[name] = finite(current) && current >= 0 ? current : null;
  }
}

/** Live gauges plus per-sample counter deltas for each configured LLM port. */
export function createLlmHistoryTracker() {
  /** @type {Map<string, Map<number, { prev: Record<string, number|null>, at: number }>>} */
  const units = new Map();

  return {
    reset(unitId) {
      if (typeof unitId === "string") units.delete(unitId);
    },

    reconcile(snapshots) {
      const current = new Map();
      for (const snap of Array.isArray(snapshots) ? snapshots : []) {
        if (!snap || typeof snap.id !== "string" || !snap.id) continue;
        current.set(snap.id, new Set(Array.isArray(snap.llmPorts) ? snap.llmPorts : []));
      }
      for (const [unitId, ports] of units) {
        const configured = current.get(unitId);
        if (!configured) {
          units.delete(unitId);
          continue;
        }
        for (const port of ports.keys()) {
          if (!configured.has(port)) ports.delete(port);
        }
      }
    },

    record(snapshot, atMs, isFresh = () => true) {
      const unitId = snapshot?.id;
      if (!snapshot || snapshot.online !== true || !isFresh("llm")) {
        if (typeof unitId === "string" && unitId !== "") units.delete(unitId);
        return {};
      }
      if (typeof unitId !== "string" || unitId === "") return {};
      const entries = Array.isArray(snapshot.metrics?.llm) ? snapshot.metrics.llm : [];
      const configured = Array.isArray(snapshot.llmPorts) ? snapshot.llmPorts : [];
      const configuredPorts = new Set(configured);
      let ports = units.get(unitId);
      if (!ports) {
        ports = new Map();
        units.set(unitId, ports);
      }
      const out = {};
      const seenPorts = new Set();

      entries.forEach((entry, index) => {
        const port = Number.isInteger(entry?.port) ? entry.port : configured[index];
        if (!Number.isInteger(port) || !configuredPorts.has(port)) return;
        seenPorts.add(port);
        if (entry?.available !== true || entry?.measurementValid === false) {
          const seedTessera =
            entry?.available === true &&
            entry.backend === "tessera" &&
            entry.measurementValid === false &&
            finite(entry.totalOutputTokens) &&
            entry.totalOutputTokens >= 0 &&
            finite(entry.totalPromptTokens) &&
            entry.totalPromptTokens >= 0;
          if (seedTessera) {
            const state = { prev: {}, at: atMs };
            seedCounters(state, entry);
            ports.set(port, state);
          } else {
            ports.delete(port);
          }
          return;
        }
        let state = ports.get(port);
        if (!state) {
          state = { prev: {}, at: atMs };
          ports.set(port, state);
        }
        // Seed after a gap instead of reporting it as one interval.
        const gap = !finite(state.at) || atMs - state.at > MAX_GAP_MS;
        state.at = atMs;

        const set = (name, value) => {
          if (finite(value)) out[llmKey(port, name)] = value;
        };

        set("perStreamTps", entry.perStreamTps);
        const running = entry.slots?.running ?? entry.requestsRunning;
        const waiting = entry.slots?.waiting ?? entry.requestsWaiting;
        set("requestsRunning", running);
        set("requestsWaiting", waiting);
        set("slotsTotal", entry.slots?.total ?? entry.slotsTotal);
        // A positive rate means decoding even when the backend has no flag.
        const generating =
          entry.decodeActive === true ||
          (Number.isFinite(entry.generationTps) && entry.generationTps > 0);
        set("prefillActive", entry.prefillActive === true ? 1 : 0);
        set("decodeActive", generating ? 1 : 0);
        set("cacheHitRate", entry.prefixCacheHitRate);
        set("mtpAcceptance", entry.mtpAcceptanceRate);
        set("prefillProgress", entry.prefillProgressTokens);
        set("generationProgress", entry.generationProgressTokens);
        if (finite(entry.deviceMemoryBytes)) {
          set("deviceMemory", entry.deviceMemoryBytes / 1024 ** 3);
        }

        const counters = counterValues(entry);
        for (const [name, current] of counters) {
          if (gap) {
            state.prev[name] = finite(current) && current >= 0 ? current : null;
            continue;
          }
          const { delta: d, next } = delta(current, state.prev[name]);
          state.prev[name] = next;
          if (d != null) set(name, d);
        }
      });

      for (const port of ports.keys()) {
        if (!configuredPorts.has(port) || !seenPorts.has(port)) ports.delete(port);
      }

      return out;
    },
  };
}
