"""FastAPI service: health, ML fault prediction and full agentic triage.

Run locally:
    uvicorn api.main:app --reload

Expensive or credentialed dependencies are resolved through FastAPI dependencies
(`get_predictor_dep`, `get_triage_runner`) so tests override them, and so the
service still starts (and /predict-fault still works) without LLM/Pinecone keys.
"""

from __future__ import annotations

import json
import time
import uuid
from contextlib import asynccontextmanager
from importlib.metadata import PackageNotFoundError, version
from typing import Any, AsyncIterator, Callable

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from agent.graph import TriageResult, run_triage
from api.schemas import (
    DependencyStatus,
    ErrorResponse,
    HealthResponse,
    ModelInfo,
    PredictFaultRequest,
    PredictFaultResponse,
    TraceMetadata,
    TraceNode,
    TriageRequest,
    TriageResponse,
)
from core.logging_utils import get_logger
from core.settings import get_settings
from ml_pipeline.inference import FaultPredictor, get_predictor
from rag_pipeline.clients import MissingCredentialsError, pinecone_healthcheck

logger = get_logger("api")

try:
    APP_VERSION = version("solarops-triage-copilot")
except PackageNotFoundError:
    APP_VERSION = "0.1.0"


# ----------------------------------------------------------------------------
# Dependencies (overridable in tests)
# ----------------------------------------------------------------------------


def get_predictor_dep() -> FaultPredictor:
    try:
        return get_predictor()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


TriageRunner = Callable[[str, dict[str, Any] | None, list[str] | None], TriageResult]


def get_triage_runner() -> TriageRunner:
    return lambda query, telemetry, doc_types: run_triage(query, telemetry, doc_types)


def get_pinecone_health() -> Callable[[], dict[str, Any]]:
    return pinecone_healthcheck


def _model_info() -> ModelInfo:
    settings = get_settings()
    try:
        predictor = get_predictor()
    except Exception as exc:  # noqa: BLE001 - health reports, never raises
        return ModelInfo(loaded=False, error=f"{type(exc).__name__}: {exc}")
    info = ModelInfo(loaded=True, family=type(predictor.classifier).__name__)
    try:
        meta = json.loads(settings.model_metadata_path.read_text())
        info.trained_at = meta.get("trained_at")
        info.holdout_macro_f1 = meta.get("metrics", {}).get("test_macro_f1")
    except (OSError, ValueError):
        pass
    return info


# ----------------------------------------------------------------------------
# App
# ----------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Warm the model so the first request does not pay for loading + SHAP setup.
    info = _model_info()
    logger.info("startup", extra={"version": APP_VERSION, "model_loaded": info.loaded, "model_error": info.error})
    yield


app = FastAPI(
    title="SolarOps Triage Copilot",
    version=APP_VERSION,
    description="PV string fault classification (scikit-learn + SHAP) and grounded field triage "
                "(LangGraph + Pinecone) with input/output guardrails.",
    lifespan=lifespan,
    responses={500: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)


@app.middleware("http")
async def request_context(request: Request, call_next: Callable[..., Any]) -> Any:
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
    request.state.request_id = request_id
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:  # noqa: BLE001 - last-resort handler: log with id, return JSON
        logger.exception("unhandled_error", extra={"request_id": request_id, "path": request.url.path})
        response = JSONResponse(status_code=500, content={"detail": "Internal server error", "request_id": request_id})
    response.headers["x-request-id"] = request_id
    logger.info("request", extra={
        "request_id": request_id, "method": request.method, "path": request.url.path,
        "status": response.status_code, "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    })
    return response


@app.exception_handler(HTTPException)
async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code,
                        content={"detail": exc.detail, "request_id": getattr(request.state, "request_id", None)})


@app.get("/health", response_model=HealthResponse, responses={503: {"model": HealthResponse}})
def health(pinecone_health: Callable[[], dict[str, Any]] = Depends(get_pinecone_health)) -> JSONResponse:
    """Readiness: the ML model is required (503 without it); Pinecone/LLM only degrade."""
    settings = get_settings()
    model = _model_info()
    pc = pinecone_health()
    llm_configured = settings.openai_api_key is not None
    if not model.loaded:
        status = "unavailable"
    elif not pc.get("ok") or not llm_configured:
        status = "degraded"
    else:
        status = "ok"
    body = HealthResponse(
        status=status, version=APP_VERSION, model=model,
        pinecone=DependencyStatus(ok=bool(pc.get("ok")), detail={k: v for k, v in pc.items() if k != "ok"}),
        llm_configured=llm_configured,
    )
    return JSONResponse(status_code=503 if status == "unavailable" else 200, content=body.model_dump())


@app.post("/predict-fault", response_model=PredictFaultResponse)
def predict_fault(
    payload: PredictFaultRequest,
    request: Request,
    predictor: FaultPredictor = Depends(get_predictor_dep),
) -> PredictFaultResponse:
    """Classify one string's telemetry and explain it with the top 3 SHAP drivers."""
    t0 = time.perf_counter()
    prediction = predictor.predict(payload.model_dump())[0]
    return PredictFaultResponse(
        **prediction.model_dump(exclude={"latency_ms"}),
        request_id=request.state.request_id,
        latency_ms=round((time.perf_counter() - t0) * 1000, 2),
    )


@app.post("/triage", response_model=TriageResponse)
def triage(payload: TriageRequest, request: Request, runner: TriageRunner = Depends(get_triage_runner)) -> TriageResponse:
    """Run the full agent: guardrail -> ML diagnosis -> self-corrective RAG -> grounded report.

    A request refused by the input guardrail is a successful call (200, status="blocked").
    """
    settings = get_settings()
    telemetry = payload.telemetry.model_dump() if payload.telemetry else None
    try:
        result = runner(payload.query, telemetry, payload.doc_types)
    except MissingCredentialsError as exc:
        raise HTTPException(status_code=503, detail=f"Triage agent not configured: {exc}") from exc

    return TriageResponse(
        status=result.status,
        guardrail=result.guardrail,  # type: ignore[arg-type]
        prediction=result.prediction,  # type: ignore[arg-type]
        report=result.report,  # type: ignore[arg-type]
        grounding=result.grounding,  # type: ignore[arg-type]
        citations=result.retrieved_citations,
        trace=TraceMetadata(
            request_id=request.state.request_id,
            latency_ms=result.latency_ms,
            retrieval_attempts=result.retrieval_attempts,
            search_queries=result.search_queries,
            nodes=[TraceNode(**e) for e in result.trace],
            errors=result.errors,
            llm_model=settings.llm_model,
            embedding_model=settings.embedding_model,
        ),
    )
