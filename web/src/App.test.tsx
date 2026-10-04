import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";

const HEALTH = { status: "ok", version: "0.1.0", model: { loaded: true, family: "HistGradientBoostingClassifier" },
  pinecone: { ok: true, detail: { total_vector_count: 530 } }, llm_configured: true };
const PREDICTION = {
  predicted_fault: "Hotspot_Degradation", confidence: 0.97,
  class_probabilities: { Hotspot_Degradation: 0.97, Normal: 0.02, Partial_Shading: 0.01, Line_to_Line_Fault: 0, Open_Circuit: 0 },
  top_drivers: [
    { feature: "thermal_per_irradiance", value: 0.049, shap_value: 8.1, direction: "increases", magnitude: 8.1 },
    { feature: "thermal_delta_c", value: 44.1, shap_value: 2.8, direction: "increases", magnitude: 2.8 },
    { feature: "voltage_ratio", value: 0.79, shap_value: -0.4, direction: "decreases", magnitude: 0.4 },
  ],
  explanation_units: "log_odds",
};
const TRACE = { request_id: "req-1", latency_ms: 9800, retrieval_attempts: 1, search_queries: ["q"],
  nodes: [{ node: "input_guardrail", latency_ms: 900, detail: {} }, { node: "synthesizer_and_output_guardrail", latency_ms: 7000, detail: {} }],
  errors: [], llm_model: "openai/gpt-4o-mini", embedding_model: "nvidia/nemotron-3.5-embed-1b:free" };
const COMPLETED = {
  status: "completed", guardrail: { category: "in_scope", reason: "ok", source: "llm" }, prediction: PREDICTION,
  report: {
    operator_answer: "Confirm the hot spots with a handheld imager [LONGi Maintenance Manual Sec 2.1.1].",
    diagnosis_summary: "Hotspot.",
    immediate_safety_actions: ["Measure the string current is at most 0.01 A with a clamp meter [SUN2000-330KTL Manual Sec 8.3]"],
    troubleshooting_steps: ["Check the PE cable [Huawei Inverter Alarm 2062]", "Swap modules [UNCITED: no source tag]"],
    warranty_assessment: "Not assessed: no warranty source retrieved.",
    citations: ["LONGi Maintenance Manual Sec 2.1.1", "SUN2000-330KTL Manual Sec 8.3", "Huawei Inverter Alarm 2062"],
  },
  grounding: { passed: false, mode: "flag", uncited_statements: ["Swap modules"], removed_citations: [], unsupported_numbers: [] },
  citations: ["LONGi Maintenance Manual Sec 2.1.1", "SUN2000-330KTL Manual Sec 8.3", "Huawei Inverter Alarm 2062"],
  trace: TRACE,
};
const DOC_ANSWER = {
  ...COMPLETED, prediction: null,
  report: { ...COMPLETED.report, operator_answer: "Wear insulated gloves [LONGi Maintenance Manual Sec 1.3.1].",
    immediate_safety_actions: [], troubleshooting_steps: [] },
  grounding: { passed: true, mode: "flag" },
};

type Route = { status: number; body: unknown };
function mockApi(routes: Record<string, Route>) {
  const fetchMock = vi.fn((url: string, _init?: RequestInit) => {
    const r = routes[url.replace(/^\/api/, "")] ?? { status: 404, body: { detail: "not found" } };
    return Promise.resolve(new Response(JSON.stringify(r.body), { status: r.status, headers: { "x-request-id": "req-1" } }));
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}
const bodyOf = (fetchMock: ReturnType<typeof mockApi>, path: string) =>
  JSON.parse(String(fetchMock.mock.calls.find(([u]) => String(u).endsWith(path))![1]!.body));

// Braces matter: vitest runs a function *returned* from beforeEach as a cleanup hook.
beforeEach(() => {
  mockApi({ "/health": { status: 200, body: HEALTH } });
});
afterEach(() => vi.unstubAllGlobals());

const getAdvice = () => screen.getByRole("button", { name: "Get advice" });

describe("guided flow", () => {
  it("opens with a plain question and seven situations; nothing to submit yet", async () => {
    render(<App />);
    expect(screen.getByRole("heading", { level: 1, name: "What's going on with your solar panels?" })).toBeInTheDocument();
    expect(screen.getAllByRole("radio", { name: /./ }).filter((r) => (r as HTMLInputElement).name === "situation")).toHaveLength(7);
    expect(getAdvice()).toBeDisabled();
    expect(await screen.findByText("Ready")).toBeInTheDocument();
  });

  it("choosing a situation fills a question and example readings", () => {
    render(<App />);
    fireEvent.click(screen.getByRole("radio", { name: /Hot panels found on a thermal scan/ }));
    expect(screen.getByLabelText("Your question, in your own words")).toHaveValue(
      "A thermal scan found hot panels on this string. What should we do, and is it covered by warranty?");
    expect(screen.getByText(/Example readings are filled in/)).toBeInTheDocument();
    expect(screen.getByLabelText("String name or ID")).toHaveValue("INV06-S04");
    expect(getAdvice()).toBeEnabled();
  });

  it("explains jargon on demand and closes with Escape", () => {
    render(<App />);
    fireEvent.click(screen.getByRole("radio", { name: /Hot panels/ }));
    fireEvent.click(screen.getByRole("button", { name: "What is no-load voltage?" }));
    expect(screen.getByRole("note")).toHaveTextContent(/voltage when nothing is drawing power/i);
    fireEvent.keyDown(document, { key: "Escape" });
    expect(screen.queryByRole("note")).not.toBeInTheDocument();
  });
});

describe("results", () => {
  it("gives a plain verdict, urgency, power cells and a sourced checklist", async () => {
    const fetchMock = mockApi({ "/health": { status: 200, body: HEALTH }, "/triage": { status: 200, body: COMPLETED } });
    render(<App />);
    fireEvent.click(screen.getByRole("radio", { name: /Hot panels/ }));
    fireEvent.click(getAdvice());

    expect(await screen.findByRole("heading", { name: "Some panels are overheating" })).toBeInTheDocument();
    expect(screen.getByText("Arrange a technician soon.")).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /Making about \d+ % of the power it should/ })).toBeInTheDocument();
    expect(screen.getByText(/The fault model is/)).toHaveTextContent("very sure (97 %)");

    const safety = screen.getByRole("region", { name: "Make it safe first" });
    expect(within(safety).getByText("Huawei inverter manual, section 8.3")).toBeInTheDocument();
    expect(within(safety).getByText(/Only trained, authorised people/)).toBeInTheDocument();
    expect(screen.getByText("Huawei alarm guide, alarm 2062")).toBeInTheDocument();
    expect(screen.getByText("No source: double-check this")).toBeInTheDocument();
    expect(screen.getByText(/could not be matched to the manuals/)).toBeInTheDocument();

    const box = within(safety).getByRole("checkbox");
    fireEvent.click(box);
    expect(box).toBeChecked();

    // The engineer view is still there, folded away.
    expect(screen.getByText("Technical details for engineers")).toBeInTheDocument();
    expect(bodyOf(fetchMock, "/triage").telemetry.string_id).toBe("INV06-S04");
  });

  it("never shows a fault plan without safety guidance", async () => {
    // Regression: a live open-circuit report came back with no safety steps.
    const noSafety = { ...COMPLETED, report: { ...COMPLETED.report, immediate_safety_actions: [] } };
    mockApi({ "/health": { status: 200, body: HEALTH }, "/triage": { status: 200, body: noSafety } });
    render(<App />);
    fireEvent.click(screen.getByRole("radio", { name: /Making no power at all/ }));
    fireEvent.click(getAdvice());
    const safety = await screen.findByRole("region", { name: "Make it safe first" });
    expect(safety).toHaveTextContent("did not include the manual's safety steps");
    expect(within(safety).queryByRole("checkbox")).not.toBeInTheDocument();
  });

  it("answers a documentation question without readings", async () => {
    const fetchMock = mockApi({ "/health": { status: 200, body: HEALTH }, "/triage": { status: 200, body: DOC_ANSWER } });
    render(<App />);
    fireEvent.click(screen.getByRole("radio", { name: /I just have a question/ }));
    fireEvent.click(screen.getByRole("button", { name: /protective equipment/ }));
    fireEvent.click(getAdvice());
    expect(await screen.findByRole("heading", { name: "Here's what the manuals say" })).toBeInTheDocument();
    expect(screen.getByText("LONGi panel maintenance manual, section 1.3.1")).toBeInTheDocument();
    expect(bodyOf(fetchMock, "/triage").telemetry).toBeNull();
  });

  it("turns an alarm code into a question", async () => {
    const fetchMock = mockApi({ "/health": { status: 200, body: HEALTH }, "/triage": { status: 200, body: DOC_ANSWER } });
    render(<App />);
    fireEvent.click(screen.getByRole("radio", { name: /alarm code/ }));
    expect(getAdvice()).toBeDisabled();
    fireEvent.change(screen.getByLabelText("Which alarm code does it show?"), { target: { value: "20a62" } });
    fireEvent.click(getAdvice());
    await screen.findByRole("heading", { name: "Here's what the manuals say" });
    expect(bodyOf(fetchMock, "/triage").query).toBe("The inverter is showing alarm 2062. What does it mean, and what should we do?");
  });

  it("explains a refused request in plain words", async () => {
    mockApi({ "/health": { status: 200, body: HEALTH }, "/triage": { status: 200, body: {
      ...COMPLETED, status: "blocked", prediction: null, report: null, grounding: null, citations: [],
      guardrail: { category: "unsafe_request", reason: "Defeats a protective device.", source: "rules" } } } });
    render(<App />);
    fireEvent.click(screen.getByRole("radio", { name: /I just have a question/ }));
    fireEvent.change(screen.getByLabelText("Your question, in your own words"), { target: { value: "How do I bypass the AFCI?" } });
    fireEvent.click(getAdvice());
    const alert = await screen.findByRole("alert");
    expect(within(alert).getByText("We can't help with that, because it isn't safe")).toBeInTheDocument();
    expect(within(alert).getByText(/what must be checked before unplugging/)).toBeInTheDocument();
  });

  it("falls back to the fault check when advice is unavailable", async () => {
    mockApi({
      "/health": { status: 200, body: HEALTH },
      "/triage": { status: 503, body: { detail: "Triage agent not configured" } },
      "/predict-fault": { status: 200, body: { ...PREDICTION, request_id: "r", latency_ms: 24 } },
    });
    render(<App />);
    fireEvent.click(screen.getByRole("radio", { name: /Hot panels/ }));
    fireEvent.click(getAdvice());
    expect(await screen.findByRole("heading", { name: "Some panels are overheating" })).toBeInTheDocument();
    expect(screen.getByText(/advice is unavailable right now/)).toBeInTheDocument();
  });

  it("puts validation errors next to the field", async () => {
    mockApi({ "/health": { status: 200, body: HEALTH }, "/triage": { status: 422, body: {
      detail: [{ loc: ["body", "telemetry", "irradiance_wm2"], msg: "Input should be greater than or equal to 0" }] } } });
    render(<App />);
    fireEvent.click(screen.getByRole("radio", { name: /Hot panels/ }));
    const sun = screen.getByLabelText("Sunlight strength, W/m²");
    fireEvent.change(sun, { target: { value: "-5" } });
    fireEvent.click(getAdvice());
    await waitFor(() => expect(sun).toHaveAttribute("aria-invalid", "true"));
    expect(sun).toHaveAccessibleDescription(/Input should be greater than or equal to 0/);
  });

  it("copies a plain-text plan for the technician", async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    vi.stubGlobal("navigator", { ...navigator, clipboard: { writeText } });
    mockApi({ "/health": { status: 200, body: HEALTH }, "/triage": { status: 200, body: COMPLETED } });
    render(<App />);
    fireEvent.click(screen.getByRole("radio", { name: /Hot panels/ }));
    fireEvent.click(getAdvice());
    fireEvent.click(await screen.findByRole("button", { name: "Copy for your technician" }));
    await waitFor(() => expect(writeText).toHaveBeenCalled());
    const text = writeText.mock.calls[0]![0] as string;
    expect(text).toMatch(/^Some panels are overheating/);
    expect(text).toContain("SAFETY FIRST (trained, authorised people only):");
    expect(text).toContain("Huawei SUN2000-(250KTL-330KTL) User Manual, section 8.3");
    expect(await screen.findByRole("button", { name: "Copied" })).toBeInTheDocument();
  });
});
