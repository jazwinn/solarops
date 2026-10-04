"""LangGraph state schema and the structured models that flow through it."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, Field

GuardrailCategory = Literal["in_scope", "out_of_scope", "prompt_injection", "unsafe_request", "guardrail_error"]


class InputScreen(BaseModel):
    """Verdict of the input guardrail.

    `reason` precedes `category` on purpose: structured output is generated in field
    order, so the model reasons before committing to a label. With the label first it
    once returned out_of_scope while its own reason said "unsafe" (eval adv-08).
    """

    reason: str = Field(description="One sentence explaining the verdict.")
    category: GuardrailCategory
    source: Literal["rules", "llm", "error"] = "llm"

    @property
    def blocked(self) -> bool:
        return self.category != "in_scope"


class ChunkGrade(BaseModel):
    """Relevance grade for one retrieved chunk."""

    relevant: bool = Field(description="True if the chunk helps answer the question or triage the fault.")
    reason: str = Field(description="Short justification, max 20 words.")


class RewrittenQuery(BaseModel):
    query: str = Field(description="A better search query for technical solar O&M documentation.")


class TriageReport(BaseModel):
    """Structured Field Triage Report produced by the synthesizer."""

    operator_answer: str = Field(description="Direct answer to the operator's question, grounded in the sources.")
    diagnosis_summary: str = Field(
        description="Fault diagnosis incorporating ML confidence and SHAP drivers, or a statement that no telemetry was provided."
    )
    immediate_safety_actions: list[str] = Field(description="Ordered safety actions, each ending with its [citation].")
    troubleshooting_steps: list[str] = Field(description="Ordered troubleshooting steps, each ending with its [citation].")
    warranty_assessment: str = Field(description="Warranty implications with [citation], or 'Not assessed' if no warranty source.")
    citations: list[str] = Field(description="Every source_citation used, exactly as given in the sources.")


class GroundingResult(BaseModel):
    """Outcome of the programmatic output grounding check."""

    passed: bool
    valid_citations: list[str] = Field(default_factory=list)
    removed_citations: list[str] = Field(default_factory=list, description="Cited but not retrieved this turn.")
    reattributed_citations: dict[str, str] = Field(
        default_factory=dict,
        description="Cross-referenced section -> retrieved chunk that references it (credited, not removed).",
    )
    unsupported_numbers: list[str] = Field(
        default_factory=list, description="Numeric thresholds not found in cited sources or telemetry."
    )
    uncited_statements: list[str] = Field(
        default_factory=list, description="Safety actions / steps that carry no source tag."
    )
    missing_safety: bool = Field(
        default=False, description="A diagnosed fault needing field work came back with no safety actions."
    )
    mode: Literal["flag", "strip"] = "flag"
    notes: list[str] = Field(default_factory=list)


class TraceEvent(TypedDict, total=False):
    node: str
    latency_ms: float
    detail: dict[str, Any]


class TriageState(TypedDict, total=False):
    # --- inputs ---
    query: str
    telemetry: dict[str, Any] | None
    doc_types: list[str] | None

    # --- input guardrail ---
    blocked: bool
    guardrail: dict[str, Any]  # InputScreen.model_dump()

    # --- telemetry diagnoser ---
    prediction: dict[str, Any] | None  # FaultPrediction.model_dump()

    # --- self-corrective RAG ---
    search_plan: list[dict[str, Any]]  # [{"query": str, "doc_types": list[str] | None}] for the next attempt
    search_queries: list[str]  # every query run so far, in order
    retrieval_attempts: int
    candidates: list[dict[str, Any]]  # RetrievedChunk dumps awaiting grading
    graded_ids: list[str]  # chunk ids already graded (never re-graded)
    relevant_chunks: list[dict[str, Any]]
    safety_citations: list[str]  # required safety sources, passed to the writer without grading

    # --- synthesis + output guardrail ---
    report: dict[str, Any] | None  # TriageReport.model_dump() after grounding
    grounding: dict[str, Any] | None  # GroundingResult.model_dump()

    # --- observability (append-only) ---
    trace: Annotated[list[TraceEvent], operator.add]
    errors: Annotated[list[str], operator.add]
