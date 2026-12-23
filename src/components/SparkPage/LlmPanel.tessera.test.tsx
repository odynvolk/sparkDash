import { act } from "react";
import { describe, expect, it, vi } from "vitest";
import { render } from "../../testing/render";
import { makeSpark } from "../../testing/fixtures";
import { LlmPanel } from "./LlmPanel";

vi.mock("./LlmTokenTotals", () => ({ LlmTokenTotals: () => null }));
vi.mock("./LlmDailyChart", () => ({ LlmDailyChart: () => null }));
vi.mock("./LlmTrendChart", () => ({ LlmTrendChart: () => null }));

function tessera(requestsRunning: number | null, requestsWaiting: number | null = requestsRunning == null ? null : 0) {
  return {
    ...makeSpark().metrics.llm[0],
    backend: "tessera" as const,
    generationTps: 0,
    prefillTps: null,
    requestsRunning,
    requestsWaiting,
    prefillActive: false,
    decodeActive: false,
    measurementValid: true,
  };
}

describe("Tessera optional scheduler gauges", () => {
  it("does not invent an idle state when activity is unknown, but keeps a measured idle state", () => {
    const { container, root } = render(
      <LlmPanel llm={tessera(null)} sparkId="fixture" llmPort={8888} />
    );
    expect(container.querySelector("[data-llm-idle]")).toBeNull();

    act(() => root.render(<LlmPanel llm={tessera(0)} sparkId="fixture" llmPort={8888} />));
    expect(container.querySelector("[data-llm-idle]")?.textContent).toMatch(/^Idle/);
  });

  it("does not label running=0 with unknown waiting requests as idle", () => {
    const { container } = render(
      <LlmPanel llm={tessera(0, null)} sparkId="fixture" llmPort={8888} />
    );
    expect(container.querySelector("[data-llm-idle]")).toBeNull();
  });

  it("does not label queued or running requests as idle", () => {
    const { container, root } = render(
      <LlmPanel llm={tessera(0, 5)} sparkId="fixture" llmPort={8888} />
    );
    expect(container.querySelector("[data-llm-idle]")).toBeNull();

    act(() => root.render(<LlmPanel llm={tessera(2, 0)} sparkId="fixture" llmPort={8888} />));
    expect(container.querySelector("[data-llm-idle]")).toBeNull();
  });
});
