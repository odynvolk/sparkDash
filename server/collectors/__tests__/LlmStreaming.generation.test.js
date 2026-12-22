import { test } from "node:test";
import { strict as assert } from "node:assert";
import {
  pollServerGenerationRates,
  readServerGenerationTokens,
} from "../LlmStreaming.js";

function textResponse(text) {
  return { ok: true, status: 200, text: async () => text };
}

function notFoundResponse() {
  return {
    ok: false,
    status: 404,
    text: async () => "",
    json: async () => ({}),
  };
}

async function withFetch(fetchImpl, fn) {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = fetchImpl;
  try {
    return await fn();
  } finally {
    globalThis.fetch = originalFetch;
  }
}

async function readMetrics(text) {
  return withFetch(
    async (url) =>
      new URL(String(url)).pathname === "/metrics"
        ? textResponse(text)
        : notFoundResponse(),
    () => readServerGenerationTokens("http://metrics.test")
  );
}

test("readServerGenerationTokens prefers native Tessera over vLLM", async () => {
  const tokens = await readMetrics(`vllm:generation_tokens_total 900
tessera:generation_tokens_total 1200
`);
  assert.equal(tokens, 1200);
});

test("readServerGenerationTokens preserves ds4 precedence", async () => {
  const tokens = await readMetrics(`ds4_tokens_decoded_total 50
vllm:generation_tokens_total 900
tessera:generation_tokens_total 1200
`);
  assert.equal(tokens, 50);
});

test("readServerGenerationTokens reads Tessera-only counters", async () => {
  assert.equal(
    await readMetrics("tessera:generation_tokens_total 1200\n"),
    1200
  );
});

test("readServerGenerationTokens falls back to vLLM-only counters", async () => {
  assert.equal(
    await readMetrics("vllm:generation_tokens_total 500\n"),
    500
  );
});

test("readServerGenerationTokens preserves a legitimate zero", async () => {
  const tokens = await readMetrics(`vllm:generation_tokens_total 50
tessera:generation_tokens_total 0
`);
  assert.equal(tokens, 0);
});

test("readServerGenerationTokens sums labeled series within the selected family", async () => {
  const tokens = await readMetrics(`tessera:generation_tokens_total{engine="0"} 10
tessera:generation_tokens_total{engine="1"} 32
vllm:generation_tokens_total{engine="0"} 900
`);
  assert.equal(tokens, 42);
});

test("pollServerGenerationRates reseeds when the counter source changes", async () => {
  const controller = new AbortController();
  const responses = [
    "vllm:generation_tokens_total 1000\n",
    "tessera:generation_tokens_total 900000\nvllm:generation_tokens_total 900010\n",
    "tessera:generation_tokens_total 900010\n",
  ];
  const samples = [];
  let index = 0;

  const result = await withFetch(
    async (url) => {
      if (new URL(String(url)).pathname !== "/metrics") return notFoundResponse();
      const text = responses[index];
      index += 1;
      if (index === responses.length) controller.abort();
      return textResponse(text);
    },
    () =>
      pollServerGenerationRates("http://metrics.test", controller.signal, 50, {
        onSample: (sample) => samples.push(sample),
      })
  );

  assert.equal(index, responses.length);
  assert.equal(result.samples, 1);
  assert.ok(result.max > 0);
  assert.ok(result.max < 1000, `cross-family difference produced ${result.max} tok/s`);
  assert.equal(samples.length, 1);
});

test("pollServerGenerationRates reseeds when a labeled series appears", async () => {
  const controller = new AbortController();
  const responses = [
    'vllm:generation_tokens_total 1000\n',
    `vllm:generation_tokens_total{engine="a"} 1000
vllm:generation_tokens_total{engine="b"} 500
`,
    `vllm:generation_tokens_total{engine="a"} 1010
vllm:generation_tokens_total{engine="b"} 510
`,
  ];
  let index = 0;

  const result = await withFetch(
    async (url) => {
      if (new URL(String(url)).pathname !== "/metrics") return notFoundResponse();
      const text = responses[index];
      index += 1;
      if (index === responses.length) controller.abort();
      return textResponse(text);
    },
    () => pollServerGenerationRates("http://metrics.test", controller.signal, 50)
  );

  assert.equal(index, responses.length);
  assert.equal(result.samples, 1);
  assert.ok(result.max > 0);
  assert.ok(result.max < 1000, `new labeled series polluted the delta: ${result.max} tok/s`);
});

test("pollServerGenerationRates reseeds when the health fallback backend changes", async () => {
  const controller = new AbortController();
  const responses = [
    { backend: "backend-a", busy: false, completion_tokens_total: 1000 },
    { backend: "backend-b", busy: false, completion_tokens_total: 900000 },
    { backend: "backend-b", busy: false, completion_tokens_total: 900010 },
  ];
  let index = 0;

  const result = await withFetch(
    async (url) => {
      if (new URL(String(url)).pathname !== "/health") return notFoundResponse();
      const data = responses[index];
      index += 1;
      if (index === responses.length) controller.abort();
      return { ok: true, status: 200, json: async () => data };
    },
    () => pollServerGenerationRates("http://health.test", controller.signal, 50)
  );

  assert.equal(index, responses.length);
  assert.equal(result.samples, 1);
  assert.ok(result.max > 0);
  assert.ok(result.max < 1000, `cross-backend difference produced ${result.max} tok/s`);
});

test("pollServerGenerationRates treats blank and non-string health backends as baseUrl fallback", async () => {
  const controller = new AbortController();
  const responses = [
    { backend: "", busy: false, completion_tokens_total: 1000 },
    { backend: "   ", busy: false, completion_tokens_total: 1100 },
    { backend: 42, busy: false, completion_tokens_total: 1200 },
    { busy: false, completion_tokens_total: 1210 },
  ];
  let index = 0;

  const result = await withFetch(
    async (url) => {
      if (new URL(String(url)).pathname !== "/health") return notFoundResponse();
      const data = responses[index];
      index += 1;
      if (index === responses.length) controller.abort();
      return { ok: true, status: 200, json: async () => data };
    },
    () => pollServerGenerationRates("http://health.test", controller.signal, 50)
  );

  assert.equal(index, responses.length);
  assert.equal(result.samples, 3);
  assert.ok(result.max > 0);
});

test("pollServerGenerationRates reseeds after a counter becomes unavailable", async () => {
  const controller = new AbortController();
  const responses = [
    "vllm:generation_tokens_total 1000\n",
    "",
    "vllm:generation_tokens_total 2000\n",
    "vllm:generation_tokens_total 2010\n",
  ];
  let index = 0;

  const result = await withFetch(
    async (url) => {
      if (new URL(String(url)).pathname !== "/metrics") return notFoundResponse();
      const text = responses[index];
      index += 1;
      if (index === responses.length) controller.abort();
      return textResponse(text);
    },
    () => pollServerGenerationRates("http://metrics.test", controller.signal, 50)
  );

  assert.equal(index, responses.length);
  assert.equal(result.samples, 1);
  assert.ok(result.max > 0);
  assert.ok(result.max < 1000, `difference across an unavailable counter produced ${result.max} tok/s`);
});
