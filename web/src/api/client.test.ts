import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, api } from "./client";

const respond = (status: number, body: unknown, headers: Record<string, string> = {}) =>
  vi.fn().mockResolvedValue(new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json", ...headers } }));

afterEach(() => vi.unstubAllGlobals());

describe("api client", () => {
  it("maps FastAPI 422 errors onto field names", async () => {
    vi.stubGlobal("fetch", respond(422, {
      detail: [{ loc: ["body", "irradiance_wm2"], msg: "Input should be greater than or equal to 0" }],
    }, { "x-request-id": "abc" }));
    const err = await api.predictFault({ irradiance_wm2: -1 } as never).catch((e) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(err.status).toBe(422);
    expect(err.requestId).toBe("abc");
    expect(err.fieldErrors).toEqual({ irradiance_wm2: "Input should be greater than or equal to 0" });
  });

  it("strips pydantic's 'Value error' prefix from model-level errors", async () => {
    vi.stubGlobal("fetch", respond(422, { detail: [{ loc: ["body"], msg: "Value error, Provide a query, telemetry, or both." }] }));
    const err = await api.triage({ query: "" }).catch((e) => e);
    expect(err.fieldErrors.body).toBe("Provide a query, telemetry, or both.");
  });

  it("passes server error details through", async () => {
    vi.stubGlobal("fetch", respond(503, { detail: "Triage agent not configured: OPENAI_API_KEY is not set", request_id: "r1" }));
    const err = await api.triage({ query: "x" }).catch((e) => e);
    expect(err.message).toBe("Triage agent not configured: OPENAI_API_KEY is not set");
  });

  it("explains an unreachable API in plain terms", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
    const err = await api.health().catch((e) => e);
    expect(err.status).toBe(0);
    expect(err.message).toMatch(/Cannot reach the triage API/);
  });

  it("returns the body of a 503 health check instead of throwing", async () => {
    const body = { status: "unavailable", version: "0.1.0", model: { loaded: false }, pinecone: { ok: true, detail: {} }, llm_configured: true };
    vi.stubGlobal("fetch", vi.fn().mockImplementation(() => respond(503, body)()));
    await expect(api.health()).resolves.toMatchObject({ status: "unavailable" });
  });
});
