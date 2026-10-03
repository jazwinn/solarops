"""Typed request/response models for the REST API.

Domain models are reused from the pipeline packages (one source of truth for the
telemetry contract, predictions and reports); this module only adds the HTTP
envelopes around them.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agent.state import GroundingResult, InputScreen, TriageReport
from agent.tools import TelemetryInput
from ml_pipeline.inference import FaultPrediction

DocType = Literal["module", "inverter", "warranty"]

# A real Hotspot_Degradation row from data/raw/pv_telemetry.csv (58 C above ambient).
EXAMPLE_TELEMETRY: dict[str, Any] = {
    "string_id": "INV12-S09",
    "inverter_model": "SUN2000-330KTL-H1",
    "irradiance_wm2": 1020.8,
    "ambient_temp_c": 21.1,
    "module_temp_c": 79.3,
    "v_mp_v": 1078.1,
    "i_mp_a": 11.17,
    "v_oc_v": 1340.3,
    "i_sc_a": 14.21,
    "panel_age_years": 10.8,
}


# ----------------------------------------------------------------------------
# /health
# ----------------------------------------------------------------------------


class ModelInfo(BaseModel):
    loaded: bool
    family: str | None = None
    trained_at: str | None = None
    holdout_macro_f1: float | None = None
    error: str | None = None


class DependencyStatus(BaseModel):
    ok: bool
    detail: dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "unavailable"]
    version: str
    model: ModelInfo
    pinecone: DependencyStatus
    llm_configured: bool


# ----------------------------------------------------------------------------
# /predict-fault
# ----------------------------------------------------------------------------


class PredictFaultRequest(TelemetryInput):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [EXAMPLE_TELEMETRY]})


class PredictFaultResponse(FaultPrediction):
    request_id: str
    latency_ms: float = Field(description="Server-side latency including SHAP explanation.")  # type: ignore[assignment]


# ----------------------------------------------------------------------------
# /triage
# ----------------------------------------------------------------------------


class TriageRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{
            "query": "IR drone flagged this string. What do I do and is it a warranty case?",
            "telemetry": EXAMPLE_TELEMETRY,
        }]},
    )

    query: str = Field(default="", max_length=2000, description="Operator question. May be empty if telemetry is given.")
    telemetry: TelemetryInput | None = None
    doc_types: list[DocType] | None = Field(default=None, description="Restrict retrieval to these document types.")

    @model_validator(mode="after")
    def _needs_something(self) -> "TriageRequest":
        if not self.query.strip() and self.telemetry is None:
            raise ValueError("Provide a query, telemetry, or both.")
        return self


class TraceNode(BaseModel):
    node: str
    latency_ms: float
    detail: dict[str, Any] = Field(default_factory=dict)


class TraceMetadata(BaseModel):
    request_id: str
    latency_ms: float
    retrieval_attempts: int
    search_queries: list[str]
    nodes: list[TraceNode]
    errors: list[str]
    llm_model: str
    embedding_model: str


class TriageResponse(BaseModel):
    status: Literal["completed", "blocked"]
    guardrail: InputScreen
    prediction: FaultPrediction | None = None
    report: TriageReport | None = None
    grounding: GroundingResult | None = None
    citations: list[str] = Field(default_factory=list, description="Sections retrieved and graded relevant this turn.")
    trace: TraceMetadata


class ErrorResponse(BaseModel):
    detail: str
    request_id: str | None = None
