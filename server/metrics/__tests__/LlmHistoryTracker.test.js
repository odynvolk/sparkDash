import assert from "node:assert/strict";
import test from "node:test";
import { createLlmHistoryTracker } from "../LlmHistoryTracker.js";
import { llmKey } from "../historyTiers.js";

function snap(overrides = {}, llm = {}) {
  return {
    id: "unit",
    online: true,
    llmPorts: [8888],
    metrics: {
      llm: [
        {
          port: 8888,
          available: true,
          measurementValid: true,
          modelId: "model",
          generationTps: 50,
          perStreamTps: 25,
          requestsRunning: 2,
          requestsWaiting: 1,
          slotsTotal: 4,
          prefillActive: false,
          decodeActive: true,
          prefixCacheHitRate: 0.75,
          mtpAcceptanceRate: 0.6,
          kvCacheUsage: 0.5,
          deviceMemoryBytes: 100 * 1024 ** 3,
          totalPromptTokens: 1000,
          totalCachedTokens: 700,
          totalOutputTokens: 100,
          prefillSecondsTotal: 10,
          prefillCountTotal: 1,
          decodeSecondsTotal: 20,
          decodeCountTotal: 1,
          ttftSecondsTotal: 30,
          ttftCountTotal: 1,
          latencySecondsTotal: 55,
          latencyCountTotal: 1,
          tpotSecondsTotal: 0.4,
          tpotCountTotal: 1,
          preemptionsTotal: 0,
          decodeRoundsTotal: 10,
          ...llm,
        },
      ],
    },
    ...overrides,
  };
}

test("the first sample seeds cumulative baselines and records gauges only", () => {
  const tracker = createLlmHistoryTracker();
  const values = tracker.record(snap(), 1_000, () => true);
  assert.equal(values[llmKey(8888, "requestsRunning")], 2);
  assert.equal(values[llmKey(8888, "requestsWaiting")], 1);
  assert.equal(values[llmKey(8888, "perStreamTps")], 25);
  assert.equal(values[llmKey(8888, "decodeActive")], 1);
  assert.equal(values[llmKey(8888, "deviceMemory")], 100);
  // No delta on the first sample: a restart is not one interval of requests.
  assert.equal(values[llmKey(8888, "prefillSeconds")], undefined);
  // Derived series are computed at query time, never recorded here.
  assert.equal(values[llmKey(8888, "queued")], undefined);
  assert.equal(values[llmKey(8888, "queueWait")], undefined);
});

test("the second sample differences counters and derives queue/prefill shares", () => {
  const tracker = createLlmHistoryTracker();
  tracker.record(snap(), 1_000, () => true);
  const values = tracker.record(
    snap({}, {
      prefillSecondsTotal: 13,
      prefillCountTotal: 2,
      decodeSecondsTotal: 24,
      decodeCountTotal: 2,
      ttftSecondsTotal: 40,
      ttftCountTotal: 2,
      latencySecondsTotal: 71,
      latencyCountTotal: 2,
      tpotSecondsTotal: 0.6,
      tpotCountTotal: 2,
      totalPromptTokens: 1500,
      totalCachedTokens: 900,
      totalOutputTokens: 160,
      decodeRoundsTotal: 16,
    }),
    3_000,
    () => true
  );
  assert.equal(values[llmKey(8888, "prefillSeconds")], 3);
  assert.equal(values[llmKey(8888, "prefillCount")], 1);
  assert.equal(values[llmKey(8888, "decodeSeconds")], 4);
  assert.equal(values[llmKey(8888, "ttftTime")], 10);
  assert.equal(values[llmKey(8888, "promptTokens")], 500);
  assert.equal(values[llmKey(8888, "cachedTokens")], 200);
  assert.equal(values[llmKey(8888, "genTokens")], 60);
  assert.equal(values[llmKey(8888, "decodeRounds")], 6);
  assert.equal(values[llmKey(8888, "latencyTime")], 16);
  // Derived series are computed at query time, never recorded here.
  assert.equal(values[llmKey(8888, "queueWait")], undefined);
  assert.equal(values[llmKey(8888, "prefillShare")], undefined);
  assert.equal(values[llmKey(8888, "overheadSeconds")], undefined);
});

test("a gap longer than the baseline window seeds instead of reporting the gap", () => {
  const tracker = createLlmHistoryTracker();
  tracker.record(snap(), 1_000, () => true);
  const values = tracker.record(snap(), 200_000, () => true);
  assert.equal(values[llmKey(8888, "prefillSeconds")], undefined);
  assert.equal(values[llmKey(8888, "requestsRunning")], 2);
});

test("a counter reset omits the delta and reseeds from the new value", () => {
  const tracker = createLlmHistoryTracker();
  tracker.record(snap(), 1_000, () => true);
  const reset = tracker.record(snap({}, { totalOutputTokens: 10 }), 3_000, () => true);
  assert.equal(reset[llmKey(8888, "genTokens")], undefined);
  const next = tracker.record(snap({}, { totalOutputTokens: 40 }), 5_000, () => true);
  assert.equal(next[llmKey(8888, "genTokens")], 30);
});

test("unknown queue and run gauges stay gaps, not false idle", () => {
  const tracker = createLlmHistoryTracker();
  const values = tracker.record(
    snap({}, { requestsRunning: null, requestsWaiting: null }),
    1_000,
    () => true
  );
  assert.equal(values[llmKey(8888, "queued")], undefined);
  assert.equal(values[llmKey(8888, "idle")], undefined);
  assert.equal(values[llmKey(8888, "requestsWaiting")], undefined);
});

test("an offline unit or a stale LLM domain contributes nothing", () => {
  const tracker = createLlmHistoryTracker();
  assert.deepEqual(tracker.record(snap({ online: false }), 1_000, () => true), {});
  assert.deepEqual(tracker.record(snap(), 1_000, () => false), {});
});

test("an endpoint whose stats could not be read is a gap, not zeros", () => {
  const tracker = createLlmHistoryTracker();
  const values = tracker.record(snap({}, { measurementValid: false }), 1_000, () => true);
  assert.deepEqual(values, {});
});

test("an invalid entry clears its port baseline before recovery reseeds", () => {
  for (const invalid of [{ measurementValid: false }, { available: false }]) {
    const tracker = createLlmHistoryTracker();
    tracker.record(snap(), 1_000, () => true);
    assert.deepEqual(
      tracker.record(
        snap({}, { totalOutputTokens: 110, ...invalid }),
        2_000,
        () => true
      ),
      {}
    );

    const recovered = tracker.record(
      snap({}, { totalOutputTokens: 120, prefillSecondsTotal: 13 }),
      3_000,
      () => true
    );
    assert.equal(recovered[llmKey(8888, "genTokens")], undefined);
    assert.equal(recovered[llmKey(8888, "prefillSeconds")], undefined);
    assert.equal(recovered[llmKey(8888, "requestsRunning")], 2);

    const next = tracker.record(
      snap({}, { totalOutputTokens: 150, prefillSecondsTotal: 18 }),
      4_000,
      () => true
    );
    assert.equal(next[llmKey(8888, "genTokens")], 30);
    assert.equal(next[llmKey(8888, "prefillSeconds")], 5);
  }
});

test("a Tessera invalid-rate sample with valid counters seeds the next baseline", () => {
  const tracker = createLlmHistoryTracker();
  const invalid = tracker.record(
    snap({}, {
      backend: "tessera",
      measurementValid: false,
      totalPromptTokens: 1100,
      totalOutputTokens: 110,
      prefillSecondsTotal: 12,
    }),
    1_000,
    () => true
  );
  assert.deepEqual(invalid, {});

  const valid = tracker.record(
    snap({}, {
      backend: "tessera",
      totalPromptTokens: 1500,
      totalOutputTokens: 150,
      prefillSecondsTotal: 15,
    }),
    3_000,
    () => true
  );
  assert.equal(valid[llmKey(8888, "genTokens")], 40);
  assert.equal(valid[llmKey(8888, "promptTokens")], 400);
  assert.equal(valid[llmKey(8888, "prefillSeconds")], 3);
});

test("empty or missing llm arrays clear configured port baselines", () => {
  for (const metrics of [{ llm: [] }, {}]) {
    const tracker = createLlmHistoryTracker();
    tracker.record(snap({}, { backend: "tessera" }), 1_000, () => true);
    assert.deepEqual(
      tracker.record(snap({ metrics }, { backend: "tessera" }), 2_000, () => true),
      {}
    );

    const recovered = tracker.record(
      snap({}, { backend: "tessera", totalOutputTokens: 150 }),
      3_000,
      () => true
    );
    assert.equal(recovered[llmKey(8888, "genTokens")], undefined);
  }
});

test("a shorter llm array clears only missing configured ports", () => {
  const tracker = createLlmHistoryTracker();
  const base = { ...snap().metrics.llm[0], backend: "tessera" };
  const entry = (port, totalOutputTokens) => ({ ...base, port, totalOutputTokens });
  const snapshot = (entries) =>
    snap({ llmPorts: [8888, 8889], metrics: { llm: entries } });

  tracker.record(snapshot([entry(8888, 100), entry(8889, 200)]), 1_000, () => true);
  const shortened = tracker.record(snapshot([entry(8888, 110)]), 2_000, () => true);
  assert.equal(shortened[llmKey(8888, "genTokens")], 10);

  const recovered = tracker.record(
    snapshot([entry(8888, 120), entry(8889, 250)]),
    3_000,
    () => true
  );
  assert.equal(recovered[llmKey(8888, "genTokens")], 10);
  assert.equal(recovered[llmKey(8889, "genTokens")], undefined);
});

test("empty or non-array llmPorts clear port baselines", () => {
  for (const llmPorts of [[], null, {}]) {
    const tracker = createLlmHistoryTracker();
    tracker.record(snap(), 1_000, () => true);
    assert.deepEqual(
      tracker.record(
        snap({ llmPorts }, { totalOutputTokens: 110 }),
        2_000,
        () => true
      ),
      {}
    );

    const recovered = tracker.record(
      snap({}, { totalOutputTokens: 120 }),
      3_000,
      () => true
    );
    assert.equal(recovered[llmKey(8888, "genTokens")], undefined);
  }
});

test("a removed port is reseeded when it returns", () => {
  const tracker = createLlmHistoryTracker();
  const base = { ...snap().metrics.llm[0] };
  const entry = (port, totalOutputTokens) => ({ ...base, port, totalOutputTokens });
  const snapshot = (llmPorts, entries) =>
    snap({ llmPorts, metrics: { llm: entries } });

  tracker.record(
    snapshot([8888, 8889], [entry(8888, 100), entry(8889, 200)]),
    1_000,
    () => true
  );
  tracker.record(snapshot([8888], [entry(8888, 110)]), 2_000, () => true);

  const recovered = tracker.record(
    snapshot([8888, 8889], [entry(8888, 120), entry(8889, 250)]),
    3_000,
    () => true
  );
  assert.equal(recovered[llmKey(8888, "genTokens")], 10);
  assert.equal(recovered[llmKey(8889, "genTokens")], undefined);
});

test("reconcile clears empty or invalid port configuration without disturbing siblings", () => {
  for (const llmPorts of [[], null, {}, undefined]) {
    const tracker = createLlmHistoryTracker();
    const sibling = snap({ id: "sibling" });
    tracker.record(snap(), 1_000, () => true);
    tracker.record(sibling, 1_000, () => true);

    tracker.reconcile([snap({ llmPorts }), sibling]);
    const recovered = tracker.record(
      snap({}, { totalOutputTokens: 1_000 }),
      2_000,
      () => true
    );
    assert.equal(recovered[llmKey(8888, "genTokens")], undefined);

    const siblingValues = tracker.record(
      snap({ id: "sibling" }, { totalOutputTokens: 110 }),
      2_000,
      () => true
    );
    assert.equal(siblingValues[llmKey(8888, "genTokens")], 10);
  }
});

test("offline recovery reseeds counters before crediting deltas", () => {
  const tracker = createLlmHistoryTracker();
  tracker.record(snap(), 1_000, () => true);
  assert.deepEqual(
    tracker.record(snap({ online: false }, { totalOutputTokens: 110 }), 2_000, () => true),
    {}
  );

  const recovered = tracker.record(
    snap({}, { totalOutputTokens: 120 }),
    3_000,
    () => true
  );
  assert.equal(recovered[llmKey(8888, "genTokens")], undefined);

  const next = tracker.record(
    snap({}, { totalOutputTokens: 150 }),
    4_000,
    () => true
  );
  assert.equal(next[llmKey(8888, "genTokens")], 30);
});

test("stale recovery reseeds counters before crediting deltas", () => {
  const tracker = createLlmHistoryTracker();
  tracker.record(snap(), 1_000, () => true);
  assert.deepEqual(
    tracker.record(snap({}, { totalOutputTokens: 110 }), 2_000, () => false),
    {}
  );

  const recovered = tracker.record(
    snap({}, { totalOutputTokens: 120 }),
    3_000,
    () => true
  );
  assert.equal(recovered[llmKey(8888, "genTokens")], undefined);

  const next = tracker.record(
    snap({}, { totalOutputTokens: 150 }),
    4_000,
    () => true
  );
  assert.equal(next[llmKey(8888, "genTokens")], 30);
});

test("a generation-only Tessera invalid-rate sample seeds output without a prompt baseline", () => {
  const tracker = createLlmHistoryTracker();
  const invalid = tracker.record(
    snap({}, {
      backend: "tessera",
      measurementValid: false,
      totalPromptTokens: null,
      totalCachedTokens: null,
      totalOutputTokens: 100,
    }),
    1_000,
    () => true
  );
  assert.deepEqual(invalid, {});

  const valid = tracker.record(
    snap({}, {
      backend: "tessera",
      totalPromptTokens: null,
      totalCachedTokens: null,
      totalOutputTokens: 150,
    }),
    3_000,
    () => true
  );
  assert.equal(valid[llmKey(8888, "genTokens")], 50);
  assert.equal(valid[llmKey(8888, "promptTokens")], undefined);
});
