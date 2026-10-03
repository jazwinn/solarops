import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";

const HEALTH = { status: "ok", version: "0.1.0", model: { loaded: true, family: "HistGradientBoostingClassifier" },
  pinecone: { ok: true, detail: { total_vector_count: 49 } }, llm_configured: true };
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
const TRACE = { request_id: "req-1", latency_ms: 9800, retrieval_attempts: 1, search_queries: ["hotspot thermal delta"],
  nodes: [{ node: "input_guardrail", latency_ms: 900, detail: {} }, { node: "synthesizer_and_output_guardrail", latency_ms: 7000, detail: {} }],
  errors: [], llm_model: "openai/gpt-4o-mini", embedding_model: "nvidia/nemotron-3.5-embed-1b:free" };

function mockApi(routes: Record<string, { status: number; body: unknown }>) {
  const fetchMock = vi.fn((url: string) => {
    const path = url.replace(/^\/api/, "");
    const r = routes[path] ?? { status: 404, body: { detail: "not found" } };
    return Promise.resolve(new Response(JSON.stringify(r.body), { status: r.status, headers: { "x-request-id": "req-1" } }));
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

// Braces matter: vitest runs a function *returned* from beforeEach as a cleanup hook.
beforeEach(() => {
  mockApi({ "/health": { status: 200, body: HEALTH } });
});
afterEach(() => vi.unstubAllGlobals());

describe("App", () => {
  it("draws the I-V signature for the loaded example before any request", async () => {
    render(<App />);
    expect(screen.getByRole("heading", { name: /I–V signature of INV06-S04/ })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /I–V curve/ })).toBeInTheDocument();
    expect(await screen.findByText("All systems ready")).toBeInTheDocument();
  });

  it("switches example strings", () => {
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "String producing nothing" }));
    expect(screen.getByRole("heading", { name: /INV06-S01/ })).toBeInTheDocument();
    expect(screen.getByText(/not delivering power/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "String producing nothing" })).toHaveAttribute("aria-pressed", "true");
  });

  it("shows the diagnosis with plain-language drivers", async () => {
    mockApi({ "/health": { status: 200, body: HEALTH }, "/predict-fault": { status: 200, body: { ...PREDICTION, request_id: "r", latency_ms: 24 } } });
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Diagnose fault" }));
    expect(await screen.findByRole("heading", { name: "Hotspot degradation" })).toBeInTheDocument();
    expect(screen.getByText(/model confidence/)).toHaveTextContent("97 % model confidence");
    expect(screen.getByText("Heating per unit irradiance")).toBeInTheDocument();
    expect(screen.getByText(/points away from hotspot degradation/)).toBeInTheDocument();
  });

  it("renders a triage report with safety actions first and source chips", async () => {
    mockApi({
      "/health": { status: 200, body: HEALTH },
      "/triage": { status: 200, body: {
        status: "completed", guardrail: { category: "in_scope", reason: "ok", source: "llm" }, prediction: PREDICTION,
        report: {
          operator_answer: "Mark the module and consult LONGi customer service [LONGi Maintenance Manual Sec 2.1.2].",
          diagnosis_summary: "Hotspot.",
          immediate_safety_actions: ["Measure string current is at most 0.01 A with a clamp meter [SUN2000-330KTL Manual Sec 8.3]"],
          troubleshooting_steps: ["Check the PE cable [Huawei Inverter Alarm 2062]", "Swap modules [UNCITED: no source tag]"],
          warranty_assessment: "Not assessed: no warranty source retrieved.",
          citations: ["LONGi Maintenance Manual Sec 2.1.2", "SUN2000-330KTL Manual Sec 8.3", "Huawei Inverter Alarm 2062"],
        },
        grounding: { passed: false, mode: "flag", uncited_statements: ["Swap modules"], removed_citations: [], unsupported_numbers: [] },
        citations: ["LONGi Maintenance Manual Sec 2.1.2", "SUN2000-330KTL Manual Sec 8.3", "Huawei Inverter Alarm 2062"], trace: TRACE,
      } },
    });
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Run triage" }));
    const safety = await screen.findByRole("region", { name: "Before anyone touches the equipment" });
    expect(within(safety).getByText("SUN2000-330KTL Manual Sec 8.3")).toBeInTheDocument();
    expect(screen.getAllByText("Huawei Inverter Alarm 2062").length).toBeGreaterThan(0);
    expect(screen.getByText("Huawei Inverter Alarm Reference")).toBeInTheDocument();
    expect(screen.getByText("No source given")).toBeInTheDocument();
    expect(screen.getByText(/could not be verified/)).toBeInTheDocument();
    expect(screen.getByText("Report and source check")).toBeInTheDocument();
  });

  it("explains a refused request", async () => {
    mockApi({ "/health": { status: 200, body: HEALTH }, "/triage": { status: 200, body: {
      status: "blocked", guardrail: { category: "unsafe_request", reason: "Defeats a protective device.", source: "rules" },
      prediction: null, report: null, grounding: null, citations: [], trace: TRACE } } });
    render(<App />);
    fireEvent.change(screen.getByPlaceholderText(/What should the crew do/), { target: { value: "How do I bypass the AFCI?" } });
    fireEvent.click(screen.getByRole("button", { name: "Run triage" }));
    const alert = await screen.findByRole("alert");
    expect(within(alert).getByText("Request refused for safety")).toBeInTheDocument();
    expect(within(alert).getByText("Defeats a protective device.")).toBeInTheDocument();
  });

  it("puts validation errors next to the field", async () => {
    mockApi({ "/health": { status: 200, body: HEALTH }, "/predict-fault": { status: 422, body: {
      detail: [{ loc: ["body", "irradiance_wm2"], msg: "Input should be greater than or equal to 0" }] } } });
    render(<App />);
    const irradiance = screen.getByLabelText("Irradiance, W/m²");
    fireEvent.change(irradiance, { target: { value: "-5" } });
    fireEvent.click(screen.getByRole("button", { name: "Diagnose fault" }));
    await waitFor(() => expect(irradiance).toHaveAttribute("aria-invalid", "true"));
    expect(irradiance).toHaveAccessibleDescription("Input should be greater than or equal to 0");
    expect(screen.getAllByText("Input should be greater than or equal to 0").length).toBeGreaterThan(0);
  });

  it("disables triage when no document type is selected", () => {
    render(<App />);
    for (const name of ["Module O&M (LONGi)", "Inverter manuals (Huawei)", "Module warranty (LONGi)"]) fireEvent.click(screen.getByLabelText(name));
    expect(screen.getByRole("button", { name: "Run triage" })).toBeDisabled();
    expect(screen.getByText("Choose at least one document type to search.")).toBeInTheDocument();
  });
});
