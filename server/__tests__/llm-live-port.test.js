import assert from "node:assert/strict";
import { once } from "node:events";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { createServer } from "node:net";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { spawn } from "node:child_process";
import test from "node:test";
import { isolatedConfigEnv } from "./isolatedEnv.js";

async function freePort() {
  const server = createServer();
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  const { port } = server.address();
  await new Promise((resolve) => server.close(resolve));
  return port;
}

test("unported positional LLM entries drive decode and insights without cross-wiring explicit ports", async (t) => {
  const tmp = await mkdtemp(path.join(os.tmpdir(), "sparkdash-live-port-"));
  t.after(() => rm(tmp, { recursive: true, force: true }));
  const env = isolatedConfigEnv(tmp);
  await writeFile(env.SPARKS_JSON_PATH, '{"sparks":[]}\n');
  await writeFile(env.SETTINGS_JSON_PATH, '{"metricsHistory":true}\n');
  const port = await freePort();
  const fixture = pathToFileURL(path.resolve(import.meta.dirname, "fixtures/llmLivePort.js")).href;
  const child = spawn(process.execPath, ["--import", fixture, "server/index.js"], {
    cwd: path.resolve(import.meta.dirname, "../.."),
    env: {
      ...process.env,
      ...env,
      NODE_ENV: "test",
      BIND_HOST: "127.0.0.1",
      PORT: String(port),
      SPARKDASH_TOKEN: "",
      HOME: tmp,
    },
    stdio: ["ignore", "pipe", "pipe"],
  });
  t.after(() => child.kill("SIGTERM"));
  let output = "";
  child.stdout.on("data", (chunk) => (output += chunk));
  child.stderr.on("data", (chunk) => (output += chunk));
  await new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`server did not start:\n${output}`)), 10_000);
    const check = () => {
      if (output.includes("server listening")) {
        clearTimeout(timer);
        resolve();
      } else {
        setTimeout(check, 10);
      }
    };
    check();
  });

  const base = `http://127.0.0.1:${port}`;
  const created = await fetch(`${base}/api/sparks`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      id: "alpha",
      name: "alpha",
      lanIp: "127.0.0.1",
      isLocal: true,
      llmMonitoring: true,
      llmPorts: [8000, 8001],
      ssh: { host: "127.0.0.1", user: os.userInfo().username, auth: "key" },
    }),
  });
  assert.equal(created.status, 200);

  const createdStale = await fetch(`${base}/api/sparks`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      id: "beta",
      name: "beta",
      lanIp: "127.0.0.1",
      isLocal: true,
      llmMonitoring: true,
      llmPorts: [9000],
      ssh: { host: "127.0.0.1", user: os.userInfo().username, auth: "key" },
    }),
  });
  assert.equal(createdStale.status, 200);

  const decode = async (selectedPort) => {
    const response = await fetch(`${base}/api/sparks/alpha/llm/bench`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ port: selectedPort, concurrencies: [1], maxTokens: 64 }),
    });
    assert.equal(response.status, 202);
    return (await response.json()).config;
  };
  const positional = await decode(8000);
  assert.equal(positional.backend, "tensorfold");
  assert.equal(positional.modelId, "positional-model");

  const insights = async (selectedPort) => {
    const response = await fetch(`${base}/api/sparks/alpha/llm/insights?port=${selectedPort}`);
    assert.equal(response.status, 200);
    return response.json();
  };
  const positionalInsights = await insights(8000);
  assert.equal(positionalInsights.mtp.acceptance, 0.62);
  assert.equal(positionalInsights.kv.clientDisconnections, 7);
  assert.equal(positionalInsights.cache.telemetry, "unavailable");
  const explicitInsights = await insights(8001);
  assert.equal(explicitInsights.mtp.acceptance, 0.11);
  assert.equal(explicitInsights.kv.clientDisconnections, 22);
  assert.equal(explicitInsights.cache.telemetry, "open");

  const staleResponse = await fetch(`${base}/api/sparks/beta/llm/insights?port=9000`);
  assert.equal(staleResponse.status, 200);
  const staleInsights = await staleResponse.json();
  assert.equal(staleInsights.kv.clientDisconnections, null);
  assert.equal(staleInsights.cache.telemetry, null);
  assert.equal(staleInsights.mtp.acceptance, 0.1);
});
