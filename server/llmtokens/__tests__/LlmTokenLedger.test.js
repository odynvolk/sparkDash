import { test } from "node:test";
import { strict as assert } from "node:assert";
import fs from "fs";
import os from "os";
import path from "path";
import {
  LlmTokenLedger,
  extractTokenObservations,
  normalizeLlmTokenRange,
} from "../LlmTokenLedger.js";
import {
  createLlmTokenRuntime,
  registerLlmTokenTotalsRoute,
} from "../LlmTokenRuntime.js";

function tmpLedger() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "llm-tokens-"));
  return new LlmTokenLedger(path.join(dir, "llm-token-totals.json"));
}

function obs(sparkId, port, modelId, output, prompt, cached) {
  return { sparkId, port, modelId, output, prompt, cached: cached ?? null };
}

test("extractTokenObservations: aligns metrics.llm with llmPorts and skips invalid rows", () => {
  const snapshots = [
    {
      id: "spark-a",
      llmPorts: [8888, 8000],
      metrics: {
        llm: [
          { available: true, modelId: "org/model-a", totalOutputTokens: 100, totalPromptTokens: 500 },
          { available: false, modelId: "org/model-b", totalOutputTokens: 999 },
        ],
      },
    },
    { id: "spark-b", llmPorts: [8888], metrics: { llm: [{ available: true, totalOutputTokens: 7 }] } },
    { id: "spark-c", llmPorts: [8888], metrics: { llm: [{ available: true }] } }, // no counter
    { id: "spark-d", llmPorts: [8888, 8000], metrics: { llm: [{ available: true, totalOutputTokens: 1 }] } }, // length mismatch
  ];
  const rows = extractTokenObservations(snapshots);
  assert.equal(rows.length, 2);
  assert.deepEqual(rows[0], {
    sparkId: "spark-a",
    port: 8888,
    modelId: "org/model-a",
    output: 100,
    prompt: 500,
    cached: null,
    cachedSource: null,
  });
  assert.deepEqual(rows[1], {
    sparkId: "spark-b",
    port: 8888,
    modelId: null,
    output: 7,
    prompt: null,
    cached: null,
    cachedSource: null,
  });
});

test("extractTokenObservations: includeInvalid marks absent ports and length mismatches", () => {
  const valid = { available: true, modelId: "org/a", totalOutputTokens: 10, totalPromptTokens: 100 };
  const invalid = (sparkId, port) => ({
    sparkId,
    port,
    modelId: null,
    output: null,
    prompt: null,
    cached: null,
    cachedSource: null,
    invalid: true,
  });
  const snapshots = [
    { id: "spark-absent", llmPorts: [8888, 8000] },
    { id: "spark-not-array", llmPorts: [9000], metrics: { llm: null } },
    { id: "spark-mismatch", llmPorts: [8888, 8000], metrics: { llm: [valid] } },
  ];

  assert.deepEqual(extractTokenObservations(snapshots, { includeInvalid: true }), [
    invalid("spark-absent", 8888),
    invalid("spark-absent", 8000),
    invalid("spark-not-array", 9000),
    invalid("spark-mismatch", 8888),
    invalid("spark-mismatch", 8000),
  ]);
  // The default remains the existing skip behavior for mismatched snapshots.
  assert.deepEqual(extractTokenObservations(snapshots), []);
});

test("extractTokenObservations: explicit ports survive reordering and mismatches never cross-wire entries", () => {
  const entry = (port, output, modelId) => ({
    port,
    available: true,
    modelId,
    totalOutputTokens: output,
    totalPromptTokens: output * 10,
  });
  const reordered = [{
    id: "spark-reordered",
    llmPorts: [8888, 8000],
    metrics: { llm: [entry(8000, 200, "org/8000"), entry(8888, 100, "org/8888")] },
  }];
  assert.deepEqual(extractTokenObservations(reordered).map((row) => [row.port, row.modelId, row.output]), [
    [8888, "org/8888", 100],
    [8000, "org/8000", 200],
  ]);

  const mismatch = [{
    id: "spark-mismatch",
    llmPorts: [8888, 8000],
    metrics: { llm: [entry(9000, 900, "org/9000"), entry(8000, 200, "org/8000")] },
  }];
  assert.deepEqual(extractTokenObservations(mismatch).map((row) => [row.port, row.output]), [[8000, 200]]);
  const rows = extractTokenObservations(mismatch, { includeInvalid: true });
  assert.equal(rows.length, 2);
  assert.deepEqual(rows[0], {
    sparkId: "spark-mismatch",
    port: 8888,
    modelId: null,
    output: null,
    prompt: null,
    cached: null,
    cachedSource: null,
    invalid: true,
  });
  assert.deepEqual([rows[1].port, rows[1].output, rows[1].invalid], [8000, 200, undefined]);
});

test("LlmTokenLedger: Tessera invalid rates reseed counters without crediting a delta", () => {
  const t0 = Date.UTC(2026, 10, 26, 12, 0, 0);
  const entry = {
    available: true,
    backend: "tessera",
    measurementValid: false,
    modelId: "org/tessera",
    totalOutputTokens: 100,
    totalPromptTokens: 1000,
    totalCachedTokens: 400,
    totalCachedTokensSource: "scheduler",
  };
  const snapshots = (value) => [{ id: "spark-a", llmPorts: [8888], metrics: { llm: [value] } }];
  const [reseed] = extractTokenObservations(snapshots(entry), { includeInvalid: true });
  assert.deepEqual(reseed, {
    sparkId: "spark-a",
    port: 8888,
    modelId: "org/tessera",
    output: 100,
    prompt: 1000,
    cached: 400,
    cachedSource: "scheduler",
    reseed: true,
  });
  assert.deepEqual(extractTokenObservations(snapshots(entry)), []);

  const ledger = tmpLedger();
  ledger.record([reseed], t0);
  assert.equal(ledger.snapshot().series[0].models.length, 0);
  ledger.record(extractTokenObservations(snapshots({
    ...entry,
    measurementValid: true,
    totalOutputTokens: 125,
    totalPromptTokens: 1100,
    totalCachedTokens: 450,
  })), t0 + 10_000);
  let model = ledger.snapshot().series[0].models[0];
  assert.equal(model.completionTokens, 25);
  assert.equal(model.promptTokens, 100);
  assert.equal(model.cachedTokens, 50);

  // A later reseed replaces the baseline but retains the accumulated rows.
  ledger.record(extractTokenObservations(snapshots({
    ...entry,
    totalOutputTokens: 200,
    totalPromptTokens: 1600,
    totalCachedTokens: 500,
  }), { includeInvalid: true }), t0 + 20_000);
  ledger.record(extractTokenObservations(snapshots({
    ...entry,
    measurementValid: true,
    totalOutputTokens: 225,
    totalPromptTokens: 1700,
    totalCachedTokens: 550,
  })), t0 + 30_000);
  model = ledger.snapshot().series[0].models[0];
  assert.equal(model.completionTokens, 50);
  assert.equal(model.promptTokens, 200);
  assert.equal(model.cachedTokens, 100);
  ledger.close();
});

test("extractTokenObservations: Tessera invalid rates reseed with a missing prompt baseline", () => {
  const t0 = Date.UTC(2026, 10, 26, 12, 0, 0);
  const snapshots = (entry) => [{ id: "spark-a", llmPorts: [8888], metrics: { llm: [entry] } }];
  const valid = (output, prompt, cached) => ({
    available: true,
    backend: "tessera",
    measurementValid: true,
    modelId: "org/tessera",
    totalOutputTokens: output,
    totalPromptTokens: prompt,
    totalCachedTokens: cached,
  });
  const ledger = tmpLedger();
  ledger.record(extractTokenObservations(snapshots(valid(100, 1000, 400))), t0);

  const invalidRate = { ...valid(150, null, null), measurementValid: false };
  const [reseed] = extractTokenObservations(snapshots(invalidRate), { includeInvalid: true });
  assert.equal(reseed.reseed, true);
  assert.equal(reseed.invalid, undefined);
  assert.equal(reseed.output, 150);
  assert.equal(reseed.prompt, null);
  ledger.record([reseed], t0 + 10_000);
  assert.equal(ledger.snapshot().series[0].models.length, 0);

  ledger.record(extractTokenObservations(snapshots(valid(175, 1100, 450))), t0 + 20_000);
  let model = ledger.snapshot().series[0].models[0];
  assert.equal(model.completionTokens, 25);
  assert.equal(model.promptTokens, 0);

  ledger.record(extractTokenObservations(snapshots(valid(200, 1200, 500))), t0 + 30_000);
  model = ledger.snapshot().series[0].models[0];
  assert.equal(model.completionTokens, 50);
  assert.equal(model.promptTokens, 100);
  assert.equal(model.cachedTokens, 50);
  ledger.close();
});

test("extractTokenObservations: missing generation and other invalid entries stay invalid", () => {
  const entries = [
    { available: true, backend: "tessera", measurementValid: false, totalOutputTokens: null, totalPromptTokens: 100 },
    { available: false, backend: "tessera", measurementValid: false, totalOutputTokens: 10, totalPromptTokens: 100 },
    { available: true, backend: "other", measurementValid: false, totalOutputTokens: 10, totalPromptTokens: 100 },
  ];
  const rows = extractTokenObservations([{
    id: "spark-a",
    llmPorts: [8888, 8001, 8002],
    metrics: { llm: entries },
  }], { includeInvalid: true });
  assert.equal(rows.length, entries.length);
  for (const row of rows) {
    assert.equal(row.invalid, true);
    assert.equal(row.reseed, undefined);
    assert.equal(row.output, null);
    assert.equal(row.prompt, null);
  }
});

test("LlmTokenLedger: seeds baseline on first observation, credits deltas after", () => {
  const ledger = tmpLedger();
  const t0 = 1_730_000_000_000;
  ledger.record([obs("spark-a", 8888, "org/model", 1000, 5000)], t0);
  // Snapshot: totals empty (baseline only).
  assert.equal(ledger.snapshot().series[0].models.length, 0);

  ledger.record([obs("spark-a", 8888, "org/model", 1100, 6000)], t0 + 10_000);
  const s = ledger.snapshot().series[0];
  assert.equal(s.models.length, 1);
  assert.equal(s.models[0].modelId, "org/model");
  assert.equal(s.models[0].completionTokens, 100);
  assert.equal(s.models[0].promptTokens, 1000);
  assert.equal(s.totals.completionTokens, 100);
});

test("LlmTokenLedger: attributes deltas to the model active at each observation", () => {
  const ledger = tmpLedger();
  const t0 = 1_730_000_000_000;
  ledger.record([obs("spark-a", 8888, "org/a", 100, 10)], t0);
  ledger.record([obs("spark-a", 8888, "org/a", 150, 60)], t0 + 5_000);
  ledger.record([obs("spark-a", 8888, "org/b", 250, 80)], t0 + 10_000);
  // Same tick batch: two models credited together.
  ledger.record(
    [obs("spark-a", 8888, "org/b", 260, 90), obs("spark-a", 8000, "org/c", 10, 5)],
    t0 + 15_000
  );

  const byModel = Object.fromEntries(
    ledger
      .snapshot()
      .series.filter((s) => s.port === 8888)
      .flatMap((s) => s.models.map((m) => [m.modelId, m]))
  );
  assert.equal(byModel["org/a"].completionTokens, 50);
  assert.equal(byModel["org/b"].completionTokens, 110); // 100 + 10
  assert.equal(byModel["org/b"].promptTokens, 30); // 20 + 10
});

test("LlmTokenLedger: fallback keeps last known model when probe omits modelId", () => {
  const ledger = tmpLedger();
  const t0 = 1_730_000_000_000;
  ledger.record([obs("spark-a", 8888, "org/a", 100, 0)], t0);
  ledger.record([obs("spark-a", 8888, null, 140, 10)], t0 + 5_000);
  const s = ledger.snapshot().series[0];
  assert.equal(s.models.length, 1);
  assert.equal(s.models[0].modelId, "org/a");
  assert.equal(s.models[0].completionTokens, 40);
  assert.equal(s.lastModelId, "org/a");
});

test("LlmTokenLedger: a missing model id warns on the second sample, not the first", () => {
  const ledger = tmpLedger();
  const warnings = [];
  const orig = console.warn;
  console.warn = (...args) => warnings.push(args.join(" "));
  try {
    const t0 = 1_730_000_000_000;
    ledger.record([obs("spark-a", 8888, "org/a", 100, 0)], t0);
    ledger.record([obs("spark-a", 8888, null, 140, 10)], t0 + 5_000);
    assert.equal(warnings.length, 0);
    ledger.record([obs("spark-a", 8888, null, 180, 20)], t0 + 10_000);
    assert.equal(warnings.length, 1);
    assert.match(warnings[0], /spark-a:8888/);
    assert.match(warnings[0], /org\/a/);
    ledger.record([obs("spark-a", 8888, "org/b", 200, 30)], t0 + 15_000);
    assert.equal(warnings.length, 1);
    assert.equal(ledger.snapshot().series[0].lastModelId, "org/b");
  } finally {
    console.warn = orig;
  }
});

test("LlmTokenLedger: counter reset (engine restart) re-seeds without crediting", () => {
  const ledger = tmpLedger();
  const t0 = 1_730_000_000_000;
  ledger.record([obs("spark-a", 8888, "org/a", 1000, 5000)], t0);
  ledger.record([obs("spark-a", 8888, "org/a", 1100, 6000)], t0 + 5_000);
  // Engine restarted: counters back to near zero.
  ledger.record([obs("spark-a", 8888, "org/a", 5, 10)], t0 + 10_000);
  // New traffic after restart.
  ledger.record([obs("spark-a", 8888, "org/a", 25, 30)], t0 + 15_000);

  const s = ledger.snapshot().series[0];
  assert.equal(s.models.length, 1);
  // Only post-restart delta (20) credited; pre-restart total (100) survives.
  assert.equal(s.models[0].completionTokens, 120);
  assert.equal(s.models[0].promptTokens, 1020);
});

test("LlmTokenLedger: daily buckets credit deltas and serve ranged snapshots", () => {
  const ledger = tmpLedger();
  // Two UTC days apart (2026-10-27 and 2026-10-28).
  const d1 = Date.UTC(2026, 9, 27, 23, 0, 0);
  const d2 = Date.UTC(2026, 9, 28, 10, 0, 0);
  ledger.record([obs("spark-a", 8888, "org/a", 100, 10)], d1);
  ledger.record([obs("spark-a", 8888, "org/a", 200, 20)], d1 + 60_000);
  ledger.record([obs("spark-a", 8888, "org/a", 300, 40)], d2);

  // Lifetime includes everything.
  const all = ledger.snapshot("all", d2).series[0];
  assert.equal(all.models[0].completionTokens, 200);

  // "today" is a rolling last-24-hours window (hourly buckets), so the d1
  // delta (23:00 UTC, 11 h before d2) is included.
  const today = ledger.snapshot("today", d2).series[0];
  assert.equal(today.models.length, 1);
  assert.equal(today.models[0].completionTokens, 200);
  assert.equal(today.models[0].promptTokens, 30);
  assert.equal(today.models[0].lastSeenAt, null);

  // 6h window: d1 (11 h before d2) falls outside, only the d2 delta counts.
  const six = ledger.snapshot("6h", d2).series[0];
  assert.equal(six.models[0].completionTokens, 100);
  assert.equal(six.models[0].promptTokens, 20);

  // 1h window: same — only the d2 delta.
  const one = ledger.snapshot("1h", d2).series[0];
  assert.equal(one.models[0].completionTokens, 100);

  // 7d/14d/30d windows include both days.
  const seven = ledger.snapshot("7d", d2).series[0];
  assert.equal(seven.models[0].completionTokens, 200);
  assert.equal(ledger.snapshot("30d", d2).range, "30d");

  // Invalid range falls back to lifetime.
  assert.equal(ledger.snapshot("nonsense", d2).range, "all");
});

test("LlmTokenLedger: cached tokens credit as a subset of prompt", () => {
  const ledger = tmpLedger();
  const t0 = 1_730_000_000_000;
  ledger.record([obs("spark-a", 8888, "org/a", 100, 1000, 600)], t0); // seed
  ledger.record([obs("spark-a", 8888, "org/a", 150, 2000, 1400)], t0 + 10_000);
  const s = ledger.snapshot().series[0];
  assert.equal(s.models[0].promptTokens, 1000);
  assert.equal(s.models[0].cachedTokens, 800); // 1400 - 600
  assert.equal(s.models[0].completionTokens, 50);
  assert.equal(s.totals.cachedTokens, 800);
  assert.ok(s.models[0].cachedTokens <= s.models[0].promptTokens);
});

test("LlmTokenLedger: cached delta clamps to prompt delta (no over-credit)", () => {
  const ledger = tmpLedger();
  const t0 = 1_730_000_000_000;
  ledger.record([obs("spark-a", 8888, "org/a", 100, 1000, 600)], t0);
  // Cached jumped far more than prompt — excess must not exceed the prompt bucket.
  ledger.record([obs("spark-a", 8888, "org/a", 150, 1100, 3000)], t0 + 10_000);
  const s = ledger.snapshot().series[0];
  assert.equal(s.models[0].promptTokens, 2400); // 100 + excess absorbed
  assert.equal(s.models[0].cachedTokens, 2400);
  assert.ok(s.models[0].cachedTokens <= s.models[0].promptTokens);
});

test("LlmTokenLedger: backends without the split keep cachedTokens at 0", () => {
  const ledger = tmpLedger();
  const t0 = 1_730_000_000_000;
  ledger.record([obs("spark-a", 8888, "org/a", 100, 1000)], t0); // no cached field
  ledger.record([obs("spark-a", 8888, "org/a", 150, 2000)], t0 + 10_000);
  const s = ledger.snapshot().series[0];
  assert.equal(s.models[0].cachedTokens, 0);
  assert.equal(s.models[0].promptTokens, 1000);
});

test("LlmTokenLedger: an engine that never reports the split is flagged, not read as 0 % hits", () => {
  const ledger = tmpLedger();
  const t0 = Date.UTC(2026, 9, 28, 12, 0, 0);
  ledger.record([obs("spark-a", 8888, "org/a", 100, 1000)], t0);
  ledger.record([obs("spark-a", 8888, "org/a", 150, 2000)], t0 + 60_000);
  const s = ledger.snapshot().series[0];
  assert.equal(s.models[0].cachedTokens, 0);
  assert.equal(s.models[0].cacheReported, false);
  assert.equal(s.totals.cacheReported, false);
  // Range buckets and the detailed history carry the same verdict.
  assert.equal(ledger.snapshot("today", t0 + 120_000).series[0].models[0].cacheReported, false);
  const row = ledger.history(t0 + 120_000).hour.at(-1);
  assert.equal(row.cacheReported, false);
});

test("LlmTokenLedger: prompt tokens credited without a cached counter are counted as unreported, not computed", () => {
  // An engine that starts publishing the counter mid-day: 2000 prompt tokens arrive before the
  // ledger can measure a cached delta (the first sample with the counter only seeds it), 1000 after.
  const ledger = tmpLedger();
  const t0 = Date.UTC(2026, 9, 28, 12, 0, 0);
  ledger.record([obs("spark-a", 8888, "org/a", 100, 1000)], t0);
  ledger.record([obs("spark-a", 8888, "org/a", 150, 2000)], t0 + 60_000);
  ledger.record([obs("spark-a", 8888, "org/a", 200, 3000, 500)], t0 + 120_000);
  ledger.record([obs("spark-a", 8888, "org/a", 250, 4000, 1300)], t0 + 180_000);
  const now = t0 + 240_000;
  const want = { promptTokens: 3000, cachedTokens: 800, unreportedPromptTokens: 2000 };
  const pick = (r) => ({ promptTokens: r.promptTokens, cachedTokens: r.cachedTokens, unreportedPromptTokens: r.unreportedPromptTokens });
  for (const range of ["all", "today", "7d"]) {
    const s = ledger.snapshot(range, now).series[0];
    assert.deepEqual(pick(s.models[0]), want, range);
    assert.deepEqual(pick(s.totals), want, `${range} totals`);
  }
  const h = ledger.history(now);
  assert.deepEqual(pick(h.day.at(-1)), want);
  assert.deepEqual(pick(h.hour.at(-1)), want);
});

test("LlmTokenLedger: the unreported count survives a restart; rows written before it fall back to their flag", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "llm-tokens-"));
  const file = path.join(dir, "llm-token-totals.json");
  const t0 = Date.UTC(2026, 9, 28, 12, 0, 0);
  const first = new LlmTokenLedger(file);
  // a reported row (the counter arrived later) with 1000 tokens still unknown: the flag alone would say 0
  first.record([obs("spark-a", 8888, "org/a", 100, 1000)], t0);
  first.record([obs("spark-a", 8888, "org/a", 150, 2000, 0)], t0 + 60_000);
  first.record([obs("spark-a", 8888, "org/a", 200, 3000, 400)], t0 + 120_000);
  first.close();
  for (const range of ["all", "today", "7d"]) {
    const m = new LlmTokenLedger(file).snapshot(range, t0 + 180_000).series[0].models[0];
    assert.deepEqual([m.cacheReported, m.unreportedPromptTokens], [true, 1000], range);
  }
  // A file from before the count: an unreported row's whole uncached prompt is unknown, a reported row's none.
  const legacy = path.join(dir, "legacy.json");
  const row = (cacheReported) => ({ promptTokens: 1000, completionTokens: 10, cachedTokens: 0, cacheReported, lastSeenAt: t0 });
  fs.writeFileSync(legacy, JSON.stringify({ version: 1, series: {
    "spark-a:8888": { updatedAt: t0, lastModelId: "org/a", counters: { output: 10, prompt: 1000, cached: null }, models: { "org/a": row(false) } },
    "spark-b:8888": { updatedAt: t0, lastModelId: "org/b", counters: { output: 10, prompt: 1000, cached: 0 }, models: { "org/b": row(true) } },
  } }));
  const old = new LlmTokenLedger(legacy);
  const byId = () => Object.fromEntries(old.snapshot("all", t0 + 120_000).series.map((x) => [x.sparkId, x.models[0].unreportedPromptTokens]));
  assert.deepEqual(byId(), { "spark-a": 1000, "spark-b": 0 });
  // new unmeasured traffic adds to what the old row already could not split
  old.record([obs("spark-a", 8888, "org/a", 10, 1000)], t0 + 60_000);
  old.record([obs("spark-a", 8888, "org/a", 20, 1300)], t0 + 120_000);
  assert.deepEqual(byId(), { "spark-a": 1300, "spark-b": 0 });
});

test("LlmTokenLedger: a lifetime row written before the count takes it from its retained unreported days", () => {
  // The engine reported its split on the 18th, then lost the counter: the lifetime row's flag says
  // reported, but the 20th's 1000 prompt tokens were never measured.
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "llm-tokens-"));
  const file = path.join(dir, "llm-token-totals.json");
  const t0 = Date.UTC(2026, 9, 20, 12, 0, 0);
  const day = (promptTokens, cachedTokens, cacheReported) => ({ "org/a": { promptTokens, completionTokens: 10, cachedTokens, cacheReported } });
  fs.writeFileSync(file, JSON.stringify({ version: 1, series: { "spark-a:8888": {
    updatedAt: t0, lastModelId: "org/a", counters: { output: 30, prompt: 1500, cached: null },
    models: { "org/a": { promptTokens: 1500, completionTokens: 20, cachedTokens: 400, cacheReported: true, lastSeenAt: t0 } },
    daily: { "2026-10-18": day(500, 400, true), "2026-10-20": day(1000, 0, false) },
  } } }));
  const ledger = new LlmTokenLedger(file);
  assert.equal(ledger.snapshot("all", t0).series[0].models[0].unreportedPromptTokens, 1000);
  ledger.record([obs("spark-a", 8888, "org/a", 30, 1500)], t0); // seeds the baseline, credits nothing
  ledger.record([obs("spark-a", 8888, "org/a", 40, 1700)], t0 + 60_000);
  ledger.close();
  assert.equal(new LlmTokenLedger(file).snapshot("all", t0 + 120_000).series[0].models[0].unreportedPromptTokens, 1200);
});

test("LlmTokenLedger: a cached backfill that the prompt absorbs also settles the unreported count", () => {
  // 1000 unmeasured tokens, then the counter arrives and backfills 1500 cached (more than the prompt
  // grew): that backfill explains the old prompt, so later measured misses must read as computed.
  const ledger = tmpLedger();
  const t0 = Date.UTC(2026, 9, 28, 12, 0, 0);
  ledger.record([obs("spark-a", 8888, "m", 0, 0)], t0);
  ledger.record([obs("spark-a", 8888, "m", 10, 1000)], t0 + 60_000);
  ledger.record([obs("spark-a", 8888, "m", 20, 1000, 0)], t0 + 120_000);
  ledger.record([obs("spark-a", 8888, "m", 30, 1000, 1500)], t0 + 180_000);
  ledger.record([obs("spark-a", 8888, "m", 40, 2000, 1500)], t0 + 240_000);
  for (const range of ["all", "today", "7d"]) {
    const m = ledger.snapshot(range, t0 + 300_000).series[0].models[0];
    assert.deepEqual([m.promptTokens, m.cachedTokens, m.unreportedPromptTokens], [2500, 1500, 0], range);
  }
});

test("LlmTokenLedger: a reporting engine stays reported even when nothing hit", () => {
  const ledger = tmpLedger();
  const t0 = 1_730_000_000_000;
  ledger.record([obs("spark-a", 8888, "org/a", 100, 1000, 0)], t0);
  ledger.record([obs("spark-a", 8888, "org/a", 150, 2000, 0)], t0 + 60_000);
  const s = ledger.snapshot().series[0];
  assert.equal(s.models[0].cachedTokens, 0);
  assert.equal(s.models[0].cacheReported, true); // a measured zero, i.e. real misses
  assert.equal(s.totals.cacheReported, true);
});

test("LlmTokenLedger: the reported flag survives a restart", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "llm-tokens-"));
  const file = path.join(dir, "llm-token-totals.json");
  const t0 = 1_730_000_000_000;
  const first = new LlmTokenLedger(file);
  first.record([obs("spark-a", 8888, "org/a", 100, 1000)], t0);
  first.record([obs("spark-a", 8888, "org/a", 150, 2000)], t0 + 60_000);
  first.close();
  const second = new LlmTokenLedger(file);
  assert.equal(second.snapshot().series[0].models[0].cacheReported, false);
});

test("LlmTokenLedger: legacy rows fall back to the endpoint's cached counter", () => {
  // A file written before the flag existed carries no cacheReported anywhere.
  const legacy = (counterCached, rowCached) => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "llm-tokens-"));
    const file = path.join(dir, "llm-token-totals.json");
    fs.writeFileSync(
      file,
      JSON.stringify({
        version: 1,
        series: {
          "spark-a:8888": {
            updatedAt: 1,
            lastModelId: "org/a",
            counters: { output: 100, prompt: 1000, cached: counterCached },
            models: {
              "org/a": { promptTokens: 1000, completionTokens: 100, cachedTokens: rowCached, lastSeenAt: 1 },
            },
          },
        },
      })
    );
    return new LlmTokenLedger(file).snapshot().series[0];
  };
  // Endpoint publishes the counter: a zero really is a cache miss.
  assert.equal(legacy(0, 0).models[0].cacheReported, true);
  // Endpoint never publishes it: the stored zero is not a measurement.
  assert.equal(legacy(null, 0).models[0].cacheReported, false);
  // Rows that did record cached tokens prove the backend reports the split.
  assert.equal(legacy(null, 500).models[0].cacheReported, true);
});

test("LlmTokenLedger: daily buckets carry the cached split", () => {
  const ledger = tmpLedger();
  const d1 = Date.UTC(2026, 9, 28, 12, 0, 0);
  ledger.record([obs("spark-a", 8888, "org/a", 100, 1000, 400)], d1);
  ledger.record([obs("spark-a", 8888, "org/a", 150, 2000, 900)], d1 + 60_000);
  const today = ledger.snapshot("today", d1 + 120_000).series[0];
  assert.equal(today.models[0].promptTokens, 1000);
  assert.equal(today.models[0].cachedTokens, 500);
});

test("LlmTokenLedger: persistence round-trips the cached split", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "llm-tokens-"));
  const file = path.join(dir, "llm-token-totals.json");
  const t0 = 1_730_000_000_000;
  const first = new LlmTokenLedger(file);
  first.record([obs("spark-a", 8888, "org/a", 100, 1000, 600)], t0);
  first.record([obs("spark-a", 8888, "org/a", 150, 2000, 1400)], t0 + 60_000);
  first.close();
  const second = new LlmTokenLedger(file);
  second.record([obs("spark-a", 8888, "org/a", 200, 2500, 1700)], t0 + 120_000);
  const s = second.snapshot().series[0];
  assert.equal(s.models[0].promptTokens, 1500);
  assert.equal(s.models[0].cachedTokens, 1100);
});

test("normalizeLlmTokenRange: accepts the documented keys only", () => {
  assert.equal(normalizeLlmTokenRange("today"), "today");
  assert.equal(normalizeLlmTokenRange("7d"), "7d");
  assert.equal(normalizeLlmTokenRange("14d"), "14d");
  assert.equal(normalizeLlmTokenRange("30d"), "30d");
  assert.equal(normalizeLlmTokenRange("all"), "all");
  assert.equal(normalizeLlmTokenRange(undefined), "all");
  assert.equal(normalizeLlmTokenRange("week"), "all");
});

test("LlmTokenLedger: persistence round-trips daily buckets", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "llm-tokens-"));
  const file = path.join(dir, "llm-token-totals.json");
  const t0 = Date.UTC(2026, 9, 28, 12, 0, 0);
  const first = new LlmTokenLedger(file);
  first.record([obs("spark-a", 8888, "org/a", 100, 10)], t0);
  first.record([obs("spark-a", 8888, "org/a", 150, 20)], t0 + 60_000);
  first.close();

  const second = new LlmTokenLedger(file);
  const today = second.snapshot("today", t0 + 120_000).series[0];
  assert.equal(today.models[0].completionTokens, 50);
  assert.equal(today.models[0].promptTokens, 10);
});

test("LlmTokenLedger: persistence round-trips counters", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "llm-tokens-"));
  const file = path.join(dir, "llm-token-totals.json");
  const t0 = 1_730_000_000_000;
  const first = new LlmTokenLedger(file);
  first.record([obs("spark-a", 8888, "org/a", 100, 10)], t0);
  first.record([obs("spark-a", 8888, "org/a", 160, 60)], t0 + 5_000);
  first.close();

  const second = new LlmTokenLedger(file);
  second.record([obs("spark-a", 8888, "org/a", 200, 100)], t0 + 10_000);
  const s = second.snapshot().series[0];
  assert.equal(s.models[0].completionTokens, 100);
  assert.equal(s.models[0].promptTokens, 90);
});

test("LlmTokenLedger.reconcile: invalidates stale series without losing history and persists re-add baselines", () => {
  const ledger = tmpLedger();
  const t0 = Date.UTC(2026, 10, 26, 12, 0, 0);
  const first = (output, prompt, cached, cachedSource) => ({
    ...obs("spark-a", 8888, "org/a", output, prompt, cached),
    cachedSource,
  });
  const other = (output, prompt) => obs("spark-a", 8000, "org/b", output, prompt);
  ledger.record([first(100, 1000, 100, "scheduler"), other(100, 1000)], t0);
  ledger.record([first(150, 1500, 200, "scheduler"), other(150, 1500)], t0 + 10_000);
  ledger.flush();
  const before = JSON.parse(fs.readFileSync(ledger.filePath, "utf8")).series;

  ledger.reconcile([{ id: "spark-a", llmPorts: [8888], metrics: { llm: [] } }], t0 + 20_000);
  let saved = JSON.parse(fs.readFileSync(ledger.filePath, "utf8")).series;
  assert.equal(saved["spark-a:8000"].counters.output, null);
  assert.equal(saved["spark-a:8888"].counters.output, 150);
  assert.deepEqual(saved["spark-a:8000"].models, before["spark-a:8000"].models);
  assert.deepEqual(saved["spark-a:8000"].daily, before["spark-a:8000"].daily);
  assert.deepEqual(saved["spark-a:8000"].hourly, before["spark-a:8000"].hourly);
  assert.equal(saved["spark-a:8000"].lastModelId, "org/b");
  assert.equal(saved["spark-a:8000"].counters.cached, before["spark-a:8000"].counters.cached);
  assert.equal(saved["spark-a:8000"].counters.cachedSource, before["spark-a:8000"].counters.cachedSource);

  ledger.reconcile([{ id: "spark-a", llmPorts: [] }], t0 + 30_000);
  saved = JSON.parse(fs.readFileSync(ledger.filePath, "utf8")).series;
  assert.equal(saved["spark-a:8888"].counters.output, null);
  assert.ok(saved["spark-a:8888"].daily);
  assert.ok(saved["spark-a:8888"].hourly);

  ledger.record([first(200, 2000, 200, "scheduler")], t0 + 40_000);
  ledger.reconcile([], t0 + 50_000);
  saved = JSON.parse(fs.readFileSync(ledger.filePath, "utf8")).series;
  assert.equal(saved["spark-a:8888"].counters.output, null);
  ledger.close();

  const reopened = new LlmTokenLedger(ledger.filePath);
  reopened.record([{ ...first(1000, 10_000, 1000, "scheduler"), modelId: "org/readded" }], t0 + 60_000);
  reopened.record([{ ...first(1100, 11_000, 1100, "scheduler"), modelId: "org/readded" }], t0 + 70_000);
  const model = reopened.snapshot().series.find((series) => series.port === 8888).models.find((row) => row.modelId === "org/readded");
  assert.equal(model.completionTokens, 100);
  assert.equal(model.promptTokens, 1000);
  assert.equal(model.cachedTokens, 100);
  reopened.close();
});

test("LlmTokenRuntime: tick pulls observations via orderedSnapshots and route registers", () => {
  const ledger = tmpLedger();
  let ticks = 0;
  let cleared = 0;
  const timers = [];
  const runtime = createLlmTokenRuntime({
    ledger,
    orderedSnapshots: () => {
      ticks++;
      return [
        {
          id: "spark-a",
          llmPorts: [8888],
          metrics: { llm: [{ available: true, modelId: "org/a", totalOutputTokens: 10 + ticks * 5, totalPromptTokens: 100 }] },
        },
      ];
    },
    now: () => 1_730_000_000_000,
    setIntervalFn: (fn, ms) => {
      timers.push(fn);
      return timers.length;
    },
    clearIntervalFn: () => {
      cleared++;
    },
  });

  assert.equal(runtime.start(), true);
  assert.equal(runtime.start(), false); // idempotent
  assert.equal(ticks, 1); // immediate first tick
  assert.equal(timers.length, 1);
  timers[0](); // manual tick
  assert.equal(ticks, 2);
  assert.equal(runtime.stop(), true);
  assert.equal(cleared, 1);

  const s = ledger.snapshot().series[0];
  assert.equal(s.models[0].completionTokens, 5); // second tick: 20 - 15

  const routes = [];
  const app = { get: (p, h) => routes.push({ p, h }), delete: () => {} };
  registerLlmTokenTotalsRoute(app, ledger);
  assert.deepEqual(routes.map((r) => r.p), ["/api/llm-token-totals/history", "/api/llm-token-totals"]);
  let sent = null;
  routes[1].h({}, { json: (v) => (sent = v) });
  assert.equal(sent.series[0].sparkId, "spark-a");
  let hist = null;
  routes[0].h({}, { json: (v) => (hist = v) });
  assert.ok(Array.isArray(hist.day) && Array.isArray(hist.hour));
});

test("LlmTokenLedger.history: day and hour rows carry the same credited deltas, oldest first", () => {
  const ledger = tmpLedger();
  const obs = (output, prompt, cached) => [
    { sparkId: "s1", port: 8888, modelId: "m/a", output, prompt, cached },
  ];
  const t0 = Date.UTC(2026, 9, 6, 23, 50); // 23:50 UTC on Oct 6
  ledger.record(obs(100, 1000, 200), t0); // baseline only
  ledger.record(obs(150, 1500, 400), t0 + 5 * 60_000); // 23:55 -> Oct 6 / hour 23
  ledger.record(obs(170, 1600, 400), t0 + 20 * 60_000); // 00:10 -> Oct 7 / hour 00
  const h = ledger.history(t0 + 30 * 60_000);
  assert.deepEqual(h.day.map((r) => [r.t, r.completionTokens, r.promptTokens, r.cachedTokens]), [
    ["2026-10-06", 50, 500, 200],
    ["2026-10-07", 20, 100, 0],
  ]);
  assert.deepEqual(h.hour.map((r) => r.t), ["2026-10-06T23", "2026-10-07T00"]);
  assert.equal(h.firstDay, "2026-10-06");
  assert.equal(h.retention.hours, 72);
  assert.equal(h.day[0].sparkId, "s1");
  assert.equal(h.day[0].port, 8888);
});

test("LlmTokenLedger: hourly buckets are pruned to 72 hours and survive a save/load round trip", () => {
  const ledger = tmpLedger();
  const base = Date.UTC(2026, 0, 1, 0, 0);
  let out = 0;
  ledger.record([{ sparkId: "s1", port: 1, modelId: "m", output: out, prompt: 0, cached: 0 }], base);
  for (let h = 1; h <= 100; h++) {
    out += 10;
    ledger.record([{ sparkId: "s1", port: 1, modelId: "m", output: out, prompt: 0, cached: 0 }], base + h * 3_600_000);
  }
  const hours = ledger.history(base + 100 * 3_600_000).hour;
  assert.equal(hours.length, 72);
  assert.equal(hours.at(-1).completionTokens, 10);
  ledger.flush();
  const reloaded = new LlmTokenLedger(ledger.filePath);
  assert.equal(reloaded.history().hour.length, 72);
});

test("reset() zeroes totals and history, per Spark or for all, and keeps counter baselines", () => {
  const ledger = tmpLedger();
  const t0 = Date.UTC(2026, 8, 1, 10, 0, 0);
  ledger.record([obs("a", 8000, "m1", 100, 1000), obs("b", 8000, "m2", 50, 500)], t0);
  ledger.record([obs("a", 8000, "m1", 160, 1400), obs("b", 8000, "m2", 80, 700)], t0 + 15_000);
  const total = (id) => ledger.snapshot("all").series.find((s) => s.sparkId === id)?.models.reduce((n, m) => n + m.completionTokens, 0) ?? 0;
  assert.equal(total("a"), 60);
  assert.equal(total("b"), 30);
  assert.equal(ledger.reset({ sparkId: "a" }), 1);
  assert.equal(total("a"), 0);
  assert.equal(total("b"), 30, "other Sparks are untouched");
  // The engine counter kept its baseline: only the new 40 tokens are credited, not all 200.
  ledger.record([obs("a", 8000, "m1", 200, 1500)], t0 + 30_000);
  assert.equal(total("a"), 40);
  assert.equal(ledger.reset(), 2);
  assert.equal(total("b"), 0);
  assert.equal(ledger.reset(), 0);
});

test("LlmTokenLedger: a change of cached-counter source re-baselines instead of crediting the jump (#448)", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "llm-tokens-"));
  const file = path.join(dir, "llm-token-totals.json");
  const t0 = Date.UTC(2026, 10, 25, 12, 0, 0);
  const src = (output, prompt, cached, cachedSource) => ({ sparkId: "spark-a", port: 8888, modelId: "org/a", output, prompt, cached, cachedSource });
  // Baseline written by a build that read the scheduler counter (no source tag in the file).
  fs.writeFileSync(file, JSON.stringify({ version: 1, series: {
    "spark-a:8888": { updatedAt: t0, lastModelId: "org/a", counters: { output: 100, prompt: 10000, cached: 9000 },
      models: { "org/a": { promptTokens: 10000, completionTokens: 100, cachedTokens: 9000, cacheReported: true, lastSeenAt: t0 } } },
  } }));
  const ledger = new LlmTokenLedger(file);
  // The upgraded probe reads the per-request counter, 600 above the old one on the same running engine.
  ledger.record([src(110, 10100, 9600, "sglang:request")], t0 + 10_000);
  let m = ledger.snapshot("all", t0 + 10_000).series[0].models[0];
  assert.equal(m.promptTokens, 10100); // +100 real prompt tokens, no phantom +500
  assert.equal(m.completionTokens, 110);
  assert.equal(m.cachedTokens, 9000); // the jump is not credited
  const day = ledger.snapshot("today", t0 + 10_000).series[0].models[0];
  assert.equal(day.promptTokens, 100);
  // Same source again: deltas credit normally from the new baseline, and the tag survives a restart.
  ledger.close();
  const reopened = new LlmTokenLedger(file);
  reopened.record([src(120, 10200, 9695, "sglang:request")], t0 + 20_000);
  m = reopened.snapshot("all", t0 + 20_000).series[0].models[0];
  assert.equal(m.promptTokens, 10200);
  assert.equal(m.cachedTokens, 9095); // +95
  // Engines without a tag keep crediting cached deltas exactly as before.
  const plain = tmpLedger();
  plain.record([obs("spark-b", 8000, "org/b", 10, 1000, 600)], t0);
  plain.record([obs("spark-b", 8000, "org/b", 20, 2000, 1400)], t0 + 10_000);
  assert.equal(plain.snapshot().series[0].models[0].cachedTokens, 800);
});

test("extractTokenObservations: carries the probe's cached-counter source", () => {
  const rows = extractTokenObservations([{ id: "spark-a", llmPorts: [30000, 8000], metrics: { llm: [
    { available: true, totalOutputTokens: 5, totalPromptTokens: 50, totalCachedTokens: 40, totalCachedTokensSource: "sglang:request", modelId: "m" },
    { available: true, totalOutputTokens: 5, totalPromptTokens: 50, totalCachedTokens: 40, modelId: "n" },
  ] } }]);
  assert.deepEqual(rows.map((r) => r.cachedSource), ["sglang:request", null]);
});

test("LlmTokenLedger: an invalid measurement re-baselines without changing accumulated history", () => {
  const ledger = tmpLedger();
  const t0 = Date.UTC(2026, 10, 26, 12, 0, 0);
  const valid = (output, prompt, cached, cachedSource = "scheduler") => ({
    ...obs("spark-a", 8888, "org/a", output, prompt, cached),
    cachedSource,
  });
  ledger.record([valid(100, 1000, 100)], t0);
  ledger.record([valid(150, 1500, 200)], t0 + 10_000);
  const before = ledger.snapshot("all", t0 + 10_000).series[0];
  const historyBefore = ledger.history(t0 + 10_000);

  // Stale counters and a new cache source must not become a delta.
  ledger.record([
    { ...valid(9000, 9000, 9000, "request"), measurementValid: false },
  ], t0 + 20_000);
  const invalidated = ledger.snapshot("all", t0 + 20_000).series[0];
  assert.deepEqual(invalidated.models, before.models);
  assert.deepEqual(invalidated.totals, before.totals);
  assert.equal(invalidated.lastModelId, "org/a");
  assert.deepEqual(ledger.history(t0 + 20_000).day, historyBefore.day);
  assert.deepEqual(ledger.history(t0 + 20_000).hour, historyBefore.hour);

  // Recovery only seeds; the following valid observation credits its delta.
  ledger.record([valid(200, 1600, 300, "request")], t0 + 30_000);
  assert.deepEqual(ledger.snapshot("all", t0 + 30_000).series[0].models, before.models);
  ledger.record([valid(250, 1700, 350, "request")], t0 + 40_000);
  const after = ledger.snapshot("all", t0 + 40_000).series[0];
  assert.equal(after.models[0].completionTokens, 100);
  assert.equal(after.models[0].promptTokens, 600);
  assert.equal(after.models[0].cachedTokens, 150);
  assert.equal(after.models[0].cacheReported, true);
  assert.equal(after.lastModelId, "org/a");
  ledger.close();
});

test("LlmTokenRuntime: unavailable endpoints invalidate existing baselines but never create empty series", () => {
  const ledger = tmpLedger();
  const t0 = Date.UTC(2026, 10, 26, 12, 0, 0);
  let now = t0;
  let tick;
  let entry = {
    available: false,
    modelId: "org/a",
    totalOutputTokens: 999,
    totalPromptTokens: 9000,
    totalCachedTokens: 900,
  };
  const runtime = createLlmTokenRuntime({
    ledger,
    orderedSnapshots: () => [{ id: "spark-a", llmPorts: [8888], metrics: { llm: [entry] } }],
    now: () => now,
    setIntervalFn: (fn) => {
      tick = fn;
      return 1;
    },
    clearIntervalFn: () => {},
  });
  const valid = (output, prompt, cached, cachedSource = "scheduler") => ({
    available: true,
    measurementValid: true,
    modelId: "org/a",
    totalOutputTokens: output,
    totalPromptTokens: prompt,
    totalCachedTokens: cached,
    totalCachedTokensSource: cachedSource,
  });

  runtime.start();
  assert.equal(ledger.snapshot().series.length, 0);
  entry = valid(100, 1000, 100);
  now = t0 + 10_000;
  tick();
  entry = valid(150, 1500, 200);
  now = t0 + 20_000;
  tick();
  assert.equal(ledger.snapshot().series[0].models[0].completionTokens, 50);

  entry = { ...valid(9000, 9000, 9000, "request"), available: false };
  now = t0 + 30_000;
  tick();
  entry = valid(200, 1600, 300, "request");
  now = t0 + 40_000;
  tick();
  assert.equal(ledger.snapshot().series[0].models[0].completionTokens, 50);
  entry = valid(250, 1700, 350, "request");
  now = t0 + 50_000;
  tick();
  const s = ledger.snapshot().series[0];
  assert.equal(s.models[0].completionTokens, 100);
  assert.equal(s.models[0].promptTokens, 600);
  assert.equal(s.models[0].cachedTokens, 150);
  assert.equal(runtime.stop(), true);
});

test("LlmTokenRuntime: a removed monitor is invalidated and re-add only credits new traffic", () => {
  const ledger = tmpLedger();
  const t0 = Date.UTC(2026, 10, 26, 12, 0, 0);
  let now = t0;
  let tick;
  const entry = (output, prompt) => ({
    available: true,
    modelId: "org/a",
    totalOutputTokens: output,
    totalPromptTokens: prompt,
  });
  let snapshots = [{ id: "spark-a", llmPorts: [8888], metrics: { llm: [entry(100, 1000)] } }];
  const runtime = createLlmTokenRuntime({
    ledger,
    orderedSnapshots: () => snapshots,
    now: () => now,
    setIntervalFn: (fn) => { tick = fn; return 1; },
    clearIntervalFn: () => {},
  });
  runtime.start();

  snapshots = [];
  now = t0 + 10_000;
  tick();
  const invalidated = JSON.parse(fs.readFileSync(ledger.filePath, "utf8")).series["spark-a:8888"];
  assert.equal(invalidated.counters.output, null);

  snapshots = [{ id: "spark-a", llmPorts: [8888], metrics: { llm: [entry(1000, 10_000)] } }];
  now = t0 + 20_000;
  tick();
  snapshots = [{ id: "spark-a", llmPorts: [8888], metrics: { llm: [entry(1100, 11_000)] } }];
  now = t0 + 30_000;
  tick();
  const model = ledger.snapshot().series[0].models[0];
  assert.equal(model.completionTokens, 100);
  assert.equal(model.promptTokens, 1000);
  assert.equal(runtime.stop(), true);
});

test("LlmTokenLedger: invalidation flushes a null output baseline across reopen", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "llm-tokens-"));
  const file = path.join(dir, "llm-token-totals.json");
  const first = new LlmTokenLedger(file);
  const t0 = Date.UTC(2026, 10, 26, 12, 0, 0);
  const valid = (output, prompt, cached, cachedSource = "scheduler") => ({
    ...obs("spark-a", 8888, "org/a", output, prompt, cached),
    cachedSource,
  });
  first.record([valid(100, 1000, 100)], t0);
  first.record([valid(150, 1500, 200)], t0 + 10_000);
  first.record([
    { ...valid(9000, 9000, 9000, "request"), available: false },
  ], t0 + 20_000);

  // Invalidation is durable without waiting for close or the delayed flush.
  const saved = JSON.parse(fs.readFileSync(file, "utf8"));
  assert.equal(saved.series["spark-a:8888"].counters.output, null);
  assert.equal(saved.series["spark-a:8888"].lastModelId, "org/a");
  assert.equal(saved.series["spark-a:8888"].models["org/a"].completionTokens, 50);
  assert.ok(saved.series["spark-a:8888"].daily);
  assert.ok(saved.series["spark-a:8888"].hourly);
  first.close();

  const second = new LlmTokenLedger(file);
  second.record([valid(200, 1600, 300, "request")], t0 + 30_000);
  let s = second.snapshot().series[0];
  assert.equal(s.models[0].completionTokens, 50);
  assert.equal(s.models[0].promptTokens, 500);
  assert.equal(s.models[0].cachedTokens, 100);
  second.record([valid(250, 1700, 350, "request")], t0 + 40_000);
  s = second.snapshot().series[0];
  assert.equal(s.models[0].completionTokens, 100);
  assert.equal(s.models[0].promptTokens, 600);
  assert.equal(s.models[0].cachedTokens, 150);
  second.close();
});

test("LlmTokenLedger: reseed persists the new baseline and accumulated history immediately", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "llm-tokens-"));
  const file = path.join(dir, "llm-token-totals.json");
  const ledger = new LlmTokenLedger(file);
  const t0 = Date.UTC(2026, 10, 26, 12, 0, 0);
  const valid = (output, prompt, cached) => ({
    ...obs("spark-a", 8888, "org/a", output, prompt, cached),
    cachedSource: "scheduler",
  });

  ledger.record([valid(100, 1000, 100)], t0);
  ledger.record([valid(150, 1500, 200)], t0 + 10_000);
  ledger.record([{ ...valid(200, 1600, 300), reseed: true }], t0 + 20_000);

  const saved = JSON.parse(fs.readFileSync(file, "utf8"));
  const series = saved.series["spark-a:8888"];
  assert.equal(series.counters.output, 200);
  assert.equal(series.counters.prompt, 1600);
  assert.equal(series.counters.cached, 300);
  assert.equal(series.models["org/a"].completionTokens, 50);
  assert.equal(series.models["org/a"].promptTokens, 500);
  assert.equal(series.models["org/a"].cachedTokens, 100);
  assert.ok(series.daily);
  assert.ok(series.hourly);
  ledger.close();

  const reopened = new LlmTokenLedger(file);
  reopened.record([valid(225, 1700, 350)], t0 + 30_000);
  const snapshot = reopened.snapshot().series[0];
  assert.equal(snapshot.models[0].completionTokens, 75);
  assert.equal(snapshot.models[0].promptTokens, 600);
  assert.equal(snapshot.models[0].cachedTokens, 150);
  reopened.close();
});

test("extractTokenObservations: includeInvalid marks missing and invalid output counters", () => {
  const invalidOutputs = [undefined, null, NaN, Infinity, -Infinity, -1];
  const snapshots = invalidOutputs.map((totalOutputTokens, index) => ({
    id: `spark-${index}`,
    llmPorts: [8888],
    metrics: {
      llm: [{ available: true, measurementValid: index % 2 === 0 ? true : undefined, modelId: "org/a", totalOutputTokens }],
    },
  }));

  const rows = extractTokenObservations(snapshots, { includeInvalid: true });
  assert.equal(rows.length, invalidOutputs.length);
  rows.forEach((row, index) => assert.deepEqual(row, {
    sparkId: `spark-${index}`,
    port: 8888,
    modelId: "org/a",
    output: null,
    prompt: null,
    cached: null,
    cachedSource: null,
    invalid: true,
  }));
  assert.deepEqual(extractTokenObservations(snapshots), []);
});

test("LlmTokenLedger: an invalid output counter invalidates then re-seeds the baseline", () => {
  const ledger = tmpLedger();
  const t0 = Date.UTC(2026, 10, 26, 12, 0, 0);
  const snapshots = (totalOutputTokens, totalPromptTokens) => [{
    id: "spark-a",
    llmPorts: [8888],
    metrics: {
      llm: [{ available: true, measurementValid: true, modelId: "org/a", totalOutputTokens, totalPromptTokens }],
    },
  }];

  ledger.record(extractTokenObservations(snapshots(100, 1000)), t0);
  ledger.record(extractTokenObservations(snapshots(150, 1500)), t0 + 10_000);
  const before = ledger.snapshot("all", t0 + 10_000).series[0];
  assert.equal(before.models[0].completionTokens, 50);

  const [invalid] = extractTokenObservations(snapshots(null, 9000), { includeInvalid: true });
  ledger.record([invalid], t0 + 20_000);
  assert.deepEqual(ledger.snapshot("all", t0 + 20_000).series[0].models, before.models);

  ledger.record(extractTokenObservations(snapshots(200, 1600)), t0 + 30_000);
  assert.deepEqual(ledger.snapshot("all", t0 + 30_000).series[0].models, before.models);
  ledger.record(extractTokenObservations(snapshots(250, 1700)), t0 + 40_000);
  const after = ledger.snapshot("all", t0 + 40_000).series[0];
  assert.equal(after.models[0].completionTokens, 100);
  assert.equal(after.models[0].promptTokens, 600);
  ledger.close();
});

test("LlmTokenRuntime: an initial empty LLM array preserves the persisted baseline", () => {
  const ledger = tmpLedger();
  const t0 = Date.UTC(2026, 10, 26, 12, 0, 0);
  ledger.record([obs("spark-a", 8888, "org/a", 100, 1000), obs("spark-a", 8888, "org/a", 150, 1500)], t0);
  let snapshots = [{ id: "spark-a", llmPorts: [8888], metrics: { llm: [] } }];
  let now = t0 + 10_000;
  let tick;
  const runtime = createLlmTokenRuntime({
    ledger,
    orderedSnapshots: () => snapshots,
    now: () => now,
    setIntervalFn: (fn) => {
      tick = fn;
      return 1;
    },
    clearIntervalFn: () => {},
  });

  runtime.start();
  assert.equal(ledger.snapshot().series[0].models[0].completionTokens, 50);

  snapshots = [{
    id: "spark-a",
    llmPorts: [8888],
    metrics: { llm: [{
      available: true,
      measurementValid: true,
      modelId: "org/a",
      totalOutputTokens: 200,
      totalPromptTokens: 2000,
    }] },
  }];
  now = t0 + 20_000;
  tick();

  const model = ledger.snapshot().series[0].models[0];
  assert.equal(model.completionTokens, 100, "only the 150 → 200 delta is newly credited");
  assert.equal(model.promptTokens, 1000);
  runtime.stop();
});
