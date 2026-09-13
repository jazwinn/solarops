import type { components } from "./schema";

type Schemas = components["schemas"];
export type Telemetry = Schemas["TelemetryInput"];
export type HealthResponse = Schemas["HealthResponse"];
export type PredictFaultResponse = Schemas["PredictFaultResponse"];
export type TriageRequest = Schemas["TriageRequest"];
export type TriageResponse = Schemas["TriageResponse"];
export type TriageReport = Schemas["TriageReport"];
export type GroundingResult = Schemas["GroundingResult"];
export type FaultDriver = Schemas["FaultDriver"];
export type FaultPrediction = Schemas["FaultPrediction"];
export type DocType = NonNullable<TriageRequest["doc_types"]>[number];

const BASE = import.meta.env.VITE_API_BASE ?? "/api";

/** An API failure with what the UI needs to explain it. */
export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly requestId: string | null,
    /** Field name -> message, from FastAPI 422 validation errors. */
    readonly fieldErrors: Record<string, string> = {},
  ) {
    super(message);
    this.name = "ApiError";
  }
}

interface ValidationItem {
  loc: (string | number)[];
  msg: string;
}

function describeFailure(status: number, body: unknown): { message: string; fieldErrors: Record<string, string> } {
  const detail = (body as { detail?: unknown } | null)?.detail;
  if (status === 422 && Array.isArray(detail)) {
    const fieldErrors: Record<string, string> = {};
    for (const item of detail as ValidationItem[]) {
      const field = String(item.loc[item.loc.length - 1] ?? "request");
      fieldErrors[field] = item.msg.replace(/^Value error, /, "");
    }
    const first = Object.values(fieldErrors)[0];
    return { message: first ? `Check the highlighted fields: ${first}` : "The request was not valid.", fieldErrors };
  }
  if (typeof detail === "string") return { message: detail, fieldErrors: {} };
  if (status === 503) return { message: "The service is not ready. Check its health status.", fieldErrors: {} };
  return { message: `The server returned an error (HTTP ${status}).`, fieldErrors: {} };
}

async function request<T>(path: string, init?: RequestInit & { signal?: AbortSignal }): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${BASE}${path}`, {
      ...init,
      headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    });
  } catch (err) {
    if ((err as Error).name === "AbortError") throw err;
    throw new ApiError("Cannot reach the triage API. Make sure it is running on port 8000.", 0, null);
  }
  const requestId = res.headers.get("x-request-id");
  const body: unknown = await res.json().catch(() => null);
  if (!res.ok) {
    const { message, fieldErrors } = describeFailure(res.status, body);
    throw new ApiError(message, res.status, requestId, fieldErrors);
  }
  return body as T;
}

export const api = {
  /** /health answers 503 with a valid body when the model is missing; surface that body. */
  async health(signal?: AbortSignal): Promise<HealthResponse> {
    try {
      return await request<HealthResponse>("/health", { signal });
    } catch (err) {
      if (err instanceof ApiError && err.status === 503) {
        const res = await fetch(`${BASE}/health`, { signal });
        return (await res.json()) as HealthResponse;
      }
      throw err;
    }
  },
  predictFault(telemetry: Telemetry, signal?: AbortSignal): Promise<PredictFaultResponse> {
    return request("/predict-fault", { method: "POST", body: JSON.stringify(telemetry), signal });
  },
  triage(body: TriageRequest, signal?: AbortSignal): Promise<TriageResponse> {
    return request("/triage", { method: "POST", body: JSON.stringify(body), signal });
  },
};
