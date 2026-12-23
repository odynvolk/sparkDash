import { SparkMonitor } from "../../sparks/SparkMonitor.js";
import { UnitHistory } from "../../metrics/UnitHistory.js";
import { decodeBenchManager } from "../../collectors/DecodeBench.js";

const originalSnapshot = SparkMonitor.prototype.snapshot;
SparkMonitor.prototype.snapshot = function () {
  const snapshot = originalSnapshot.call(this);
  const positional = {
    available: true,
    backend: "tensorfold",
    modelId: "positional-model",
    mtpAcceptanceRate: 0.62,
    clientDisconnectionsTotal: 7,
    cache: { status: "unavailable", reason: "positional fixture" },
  };
  const explicit = {
    port: 8001,
    available: true,
    backend: "vllm",
    modelId: "explicit-model",
    mtpAcceptanceRate: 0.11,
    clientDisconnectionsTotal: 22,
    cache: { status: "open" },
  };
  const staleSinglePort =
    this.spark?.llmPorts?.length === 1 && this.spark.llmPorts[0] === 9000;
  snapshot.metrics.llm = staleSinglePort
    ? [
        { ...positional, modelId: "stale-positional", mtpAcceptanceRate: 0.99, clientDisconnectionsTotal: 99 },
        { ...explicit, port: undefined, modelId: "stale-second", mtpAcceptanceRate: 0.88, clientDisconnectionsTotal: 88 },
      ]
    : [positional, explicit];
  return snapshot;
};
SparkMonitor.prototype.start = function () {};

const stat = (avg, n = 1) => ({ avg, max: avg, n });
const point = {
  t: 1,
  requestsWaiting: stat(0),
  requestsRunning: stat(0),
  perStreamTps: stat(10),
  genTps: stat(10),
  ttftTime: stat(1, 2),
  ttftCount: stat(1, 2),
  prefillSeconds: stat(1, 2),
  prefillCount: stat(1, 2),
  decodeSeconds: stat(1, 2),
  decodeCount: stat(1, 2),
  latencyTime: stat(1, 2),
  latencyCount: stat(1, 2),
  cacheHitRate: stat(0.5),
  kvUsage: stat(0.2),
  deviceMemory: stat(100),
  promptTokens: stat(1000, 2),
  cachedTokens: stat(500, 2),
  genTokens: stat(100, 2),
  decodeRounds: stat(10, 2),
  mtpAcceptance: stat(0.1),
  preemptions: stat(0, 2),
};
UnitHistory.prototype.query = function () {
  return {
    llmStepMs: 60_000,
    stepMs: 60_000,
    from: 0,
    to: 1,
    llm: [8000, 8001, 9000].map((port) => ({ port, points: [point] })),
  };
};

decodeBenchManager.start = (config) => ({ benchId: "fixture", config });
