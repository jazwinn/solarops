"""Compiled LangGraph state machine for field triage.

    START
      -> input_guardrail --(blocked)--> END
      -> telemetry_diagnoser
      -> rag_retriever -> grade_chunks --(< N relevant and retries left)--> rewrite_query -> rag_retriever
                                       --(enough relevant or out of retries)--> synthesizer_and_output_guardrail
      -> END

Every node receives its dependencies (LLM, retriever, predictor) through
`AgentDeps`, so tests inject fakes and nothing touches the network at import.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field, ValidationError

from agent.guardrails import ground_report, screen_input
from agent.state import ChunkGrade, RewrittenQuery, TriageReport, TriageState
from agent.tools import run_fault_prediction
from core.logging_utils import get_logger
from core.settings import Settings, get_settings
from ml_pipeline.inference import FaultPrediction
from rag_pipeline.chunker import VALID_DOC_TYPES
from rag_pipeline.retriever import RetrievedChunk

logger = get_logger(__name__)

NODE_INPUT_GUARDRAIL = "input_guardrail"
NODE_DIAGNOSER = "telemetry_diagnoser"
NODE_RETRIEVER = "rag_retriever"
NODE_GRADER = "grade_chunks"
NODE_REWRITER = "rewrite_query"
NODE_SYNTHESIZER = "synthesizer_and_output_guardrail"

# Domain vocabulary used to turn an ML prediction into targeted search queries. The
# alarm names are the real Huawei SUN2000 alarms each fault raises, so a query lands
# on the matching Alarm Reference entry.
FAULT_KEYWORDS: dict[str, str] = {
    "Normal": "string performance routine inspection",
    "Partial_Shading": "String Power Abnormal shading obstruction soiling cleaning bypass diode",
    "Line_to_Line_Fault": "String Current Backfeed String Short-Circuited Low Insulation Resistance shorted modules",
    "Open_Circuit": "PV String Loss disconnected connector cable string current zero",
    "Hotspot_Degradation": "hot spot infrared thermal imager temperature difference cells overheating",
}
# Which document types hold the troubleshooting procedure for each fault.
FAULT_DOC_TYPES: dict[str, list[str]] = {
    "Partial_Shading": ["inverter", "module"],
    "Line_to_Line_Fault": ["inverter"],
    "Open_Circuit": ["inverter"],
    "Hotspot_Degradation": ["module"],
}
FEATURE_PHRASES: dict[str, str] = {
    "voltage_ratio": "Vmp/Voc voltage ratio",
    "current_ratio": "Imp/Isc current ratio",
    "irradiance_normalized_power": "power per irradiance",
    "power_actual_w": "string power",
    "thermal_delta_c": "module temperature above ambient",
    "thermal_per_irradiance": "module heating per irradiance",
    "v_oc_v": "open-circuit voltage Voc",
    "v_mp_v": "MPP voltage",
    "i_mp_a": "string current",
    "i_sc_a": "short-circuit current",
    "module_temp_c": "module temperature",
    "panel_age_years": "module age degradation",
}
# Faults that warrant a warranty lookup even when the operator did not ask.
WARRANTY_RELEVANT = {"Hotspot_Degradation", "Partial_Shading"}
LOW_CONFIDENCE = 0.6


@dataclass
class AgentDeps:
    llm: Any
    retrieve: Callable[..., list[RetrievedChunk]]
    predict: Callable[[dict[str, Any]], FaultPrediction]
    settings: Settings = field(default_factory=get_settings)


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------


def _traced(name: str, fn: Callable[[TriageState], dict[str, Any]]) -> Callable[[TriageState], dict[str, Any]]:
    """Time a node and append a trace event; nodes may return `_detail` for the trace."""

    def wrapper(state: TriageState) -> dict[str, Any]:
        t0 = time.perf_counter()
        update = fn(state)
        detail = update.pop("_detail", {})
        event = {"node": name, "latency_ms": round((time.perf_counter() - t0) * 1000, 1), "detail": detail}
        logger.info("node_complete", extra=event)
        return {**update, "trace": [event]}

    return wrapper


def _restrict(wanted: list[str] | None, allowed: list[str] | None) -> list[str] | None | Literal[False]:
    """Intersect a query's doc types with the caller's filter. False = nothing left to search."""
    if allowed is None:
        return wanted
    if wanted is None:
        return sorted(allowed)
    both = sorted(set(wanted) & set(allowed))
    return both or False


SAFETY_QUERY = (
    "power-off for maintenance: measure PV string current with a clamp meter, turn off DC switches, "
    "PPE, safety before touching modules or connectors"
)
REQUIRED_SAFETY_CHUNKS = 2  # top hits of the safety query always reach the report writer


def needs_field_work(prediction: dict[str, Any] | None) -> bool:
    """A diagnosed fault that someone must fix on site, so the report must open with safety steps."""
    return bool(prediction) and prediction["predicted_fault"] != "Normal"  # type: ignore[index]


def take_required(hits: list[RetrievedChunk], exclude: set[str], n: int = REQUIRED_SAFETY_CHUNKS) -> list[RetrievedChunk]:
    """Top `n` distinct hits of a required query (skipping already-used chunks and verbatim copies)."""
    chosen: list[RetrievedChunk] = []
    bodies: set[str] = set()
    for h in sorted(hits, key=lambda h: h.score, reverse=True):
        body = _body_key(h.text)
        if h.chunk_id in exclude or body in bodies:
            continue
        chosen.append(h)
        bodies.add(body)
        if len(chosen) >= n:
            break
    return chosen


def build_search_plan(query: str, prediction: dict[str, Any] | None, doc_types: list[str] | None) -> list[dict[str, Any]]:
    """Targeted queries: the question itself + fault-specific troubleshooting, safety and warranty lookups."""
    fault = prediction["predicted_fault"] if prediction else None
    keywords = FAULT_KEYWORDS.get(fault or "", "")
    # Inverter one-hot drivers ("inv__SUN2000-330KTL-H1") carry no searchable meaning.
    drivers = " ".join(
        FEATURE_PHRASES.get(d["feature"], d["feature"])
        for d in (prediction or {}).get("top_drivers", [])
        if not d["feature"].startswith("inv__")
    )

    # (query, doc types, required). A required query's top results skip the candidate
    # cap and the relevance grader: safety context is policy, not a relevance judgement.
    candidates: list[tuple[str, list[str] | None, bool]] = []
    base = " ".join(p for p in (query.strip(), fault.replace("_", " ") if fault else "", keywords) if p)
    candidates.append((base, None, False))
    if needs_field_work(prediction):
        candidates.append(
            (f"{fault.replace('_', ' ')} troubleshooting {keywords} {drivers}",  # type: ignore[union-attr]
             FAULT_DOC_TYPES.get(fault or "", ["inverter"]), False)
        )
        candidates.append((SAFETY_QUERY, ["inverter", "module"], True))
    if (fault in WARRANTY_RELEVANT) or "warrant" in query.lower() or "rma" in query.lower():
        candidates.append((f"limited warranty performance warranty claim procedure liability exemptions {keywords}",
                           ["warranty"], False))

    plan: list[dict[str, Any]] = []
    for q, wanted, required in candidates:
        types = _restrict(wanted, doc_types)
        if types is not False and q.strip():
            plan.append({"query": " ".join(q.split()), "doc_types": types, "required": required})
    return plan


MAX_CHUNKS_PER_SECTION = 2


def select_candidates(
    per_query: list[list[RetrievedChunk]],
    graded: set[str],
    max_candidates: int,
    per_section: int = MAX_CHUNKS_PER_SECTION,
) -> list[RetrievedChunk]:
    """Choose the chunks to send for relevance grading.

    Interleaves the queries' ranked results (each query's best hit, then each one's
    second, ...) instead of sorting globally by score. A broad, high-scoring query (the
    power-off procedure) otherwise fills every slot and the fault-specific query's hits
    (the matching alarm entry) never reach the grader (eval tri-07). Also skips chunks
    already graded, verbatim copies from other model manuals, and more than
    `per_section` chunks of one section.
    """
    chosen: list[RetrievedChunk] = []
    seen_ids: set[str] = set()
    seen_bodies: set[str] = set()
    per_cite: dict[str, int] = {}
    ranked = [sorted(hits, key=lambda h: h.score, reverse=True) for hits in per_query]
    for rank in range(max((len(r) for r in ranked), default=0)):
        for hits in ranked:
            if rank >= len(hits) or len(chosen) >= max_candidates:
                continue
            h = hits[rank]
            body = _body_key(h.text)
            if (h.chunk_id in graded or h.chunk_id in seen_ids or body in seen_bodies
                    or per_cite.get(h.source_citation, 0) >= per_section):
                continue
            chosen.append(h)
            seen_ids.add(h.chunk_id)
            seen_bodies.add(body)
            per_cite[h.source_citation] = per_cite.get(h.source_citation, 0) + 1
    return chosen


def _body_key(text: str) -> str:
    """Chunk text without its citation header, whitespace-normalised: equal for verbatim copies."""
    return " ".join(_strip_context_header(text).split()).lower()


def _prediction_context(prediction: dict[str, Any] | None) -> str:
    if not prediction:
        return "No telemetry provided; this is a documentation question."
    top = sorted(prediction["class_probabilities"].items(), key=lambda kv: kv[1], reverse=True)[:3]
    drivers = "; ".join(
        f"{d['feature']}={d['value']} ({d['direction']} likelihood, |SHAP|={d['magnitude']})" for d in prediction["top_drivers"]
    )
    return (
        f"Predicted fault: {prediction['predicted_fault']} (confidence {prediction['confidence']:.2f}).\n"
        f"Top class probabilities: {', '.join(f'{c}={p:.2f}' for c, p in top)}.\n"
        f"Top SHAP drivers: {drivers}."
    )


def _strip_context_header(text: str) -> str:
    """Drop the chunker's "[citation | breadcrumb]" first line.

    It helps embeddings, but shown to the LLM next to `SOURCE [citation]` the model
    copies the whole breadcrumb as its citation tag.
    """
    first, _, rest = text.partition("\n")
    return rest if first.startswith("[") and " | " in first else text


def _warranty_instruction(chunks: list[dict[str, Any]], has_case: bool) -> str:
    """Name the warranty sources explicitly: with several sources in context the model
    otherwise sometimes defaults to 'Not assessed' even when warranty terms are present.

    Only a real case (telemetry) can be assessed criterion by criterion. For a pure
    documentation question, asking for that made the model mark criteria "met" for a
    case that does not exist (eval qa-07).
    """
    cites = list(dict.fromkeys(c["source_citation"] for c in chunks if c.get("doc_type") == "warranty"))
    if not cites:
        return ""
    if has_case:
        task = ("warranty_assessment MUST evaluate this case against their eligibility criteria and "
                "exclusions, stating which criteria the telemetry supports, contradicts or leaves unverified.")
    else:
        task = ("There is no specific case: warranty_assessment must summarise the applicable terms and "
                "what a claimant must show, without stating that any criterion is met.")
    return f"WARRANTY SOURCES PROVIDED: {', '.join(cites)}. {task}\n\n"


def _format_sources(chunks: list[dict[str, Any]]) -> str:
    if not chunks:
        return "(no relevant sources were retrieved)"
    return "\n\n---\n\n".join(
        f"SOURCE [{c['source_citation']}] ({c['doc_type']}: {c.get('section_title', '')})\n"
        f"{_strip_context_header(c['text'])}"
        for c in chunks
    )


# ----------------------------------------------------------------------------
# Prompts
# ----------------------------------------------------------------------------

GRADER_PROMPT = """You grade retrieved documentation for a solar O&M triage assistant.
Decide whether the chunk contains information that helps answer the operator's question
or triage the diagnosed fault (procedures, safety rules, thresholds, warranty terms).
Tangentially related or generic chunks are NOT relevant."""

REWRITE_PROMPT = """The documentation search did not return enough relevant results.
Write ONE better search query for a corpus of PV safety standards, inverter fault manuals
and module warranty terms. Use precise technical terms (e.g. "insulation resistance",
"thermal delta", "string current imbalance", "lockout-tagout", "RMA evidence").
Do not repeat previous queries."""

SYNTHESIZER_PROMPT = """You are a utility-scale solar field triage engineer writing a Field Triage Report.

Hard rules:
1. Use ONLY the provided SOURCES and the ML diagnosis. Never use outside knowledge for
   procedures, thresholds or warranty terms.
2. End every safety action and troubleshooting step with the citation tag of the source
   it comes from, e.g. "[SUN2000-330KTL Manual Sec 8.3]" or "[Huawei Inverter Alarm 2062]". The tag
   is only the citation printed after
   the word SOURCE; never add section titles. In the `citations` list, write each citation
   without brackets, e.g. "SUN2000-330KTL Manual Sec 8.3".
3. Every number with a unit (temperatures, voltages, resistances, percentages, times)
   must be copied from a SOURCE or from the telemetry/diagnosis. Never estimate or invent one.
4. If the sources do not cover something, say so explicitly instead of guessing.
5. Safety first: immediate_safety_actions holds every isolation, power-off, lockout-tagout,
   PPE and "isolate within N hours" step that must happen before anyone touches the
   equipment. Reproduce the source's procedure step by step and in order, keeping every
   measurement, threshold and waiting time it gives; do not summarise or drop steps.
   Never put those steps in troubleshooting_steps. For any diagnosed fault other than
   Normal, immediate_safety_actions must not be empty. Leave it empty only when the
   diagnosis is Normal or the question involves no field work.
6. diagnosis_summary must state the predicted fault, the ML confidence and what the top SHAP
   drivers indicate physically. If confidence is below 0.60, recommend field verification
   before acting on the prediction.
7. warranty_assessment uses only warranty SOURCES; otherwise write "Not assessed: no
   warranty source retrieved."
8. citations lists every tag you used, exactly as written."""


# ----------------------------------------------------------------------------
# Graph construction
# ----------------------------------------------------------------------------


def build_graph(deps: AgentDeps) -> Any:
    s = deps.settings

    def input_guardrail(state: TriageState) -> dict[str, Any]:
        screen = screen_input(state.get("query", ""), state.get("telemetry"), deps.llm, s.llm_structured_method)
        return {"blocked": screen.blocked, "guardrail": screen.model_dump(),
                "_detail": {"category": screen.category, "source": screen.source}}

    def telemetry_diagnoser(state: TriageState) -> dict[str, Any]:
        telemetry = state.get("telemetry")
        if not telemetry:
            return {"prediction": None, "_detail": {"skipped": "no telemetry"}}
        try:
            pred = run_fault_prediction(telemetry, deps.predict)
        except ValidationError as exc:
            return {"prediction": None, "errors": [f"telemetry_invalid: {exc.error_count()} field error(s)"],
                    "_detail": {"error": "validation"}}
        except Exception as exc:  # noqa: BLE001 - degrade to documentation-only triage
            return {"prediction": None, "errors": [f"prediction_failed: {type(exc).__name__}: {exc}"],
                    "_detail": {"error": type(exc).__name__}}
        return {"prediction": pred.model_dump(),
                "_detail": {"predicted_fault": pred.predicted_fault, "confidence": pred.confidence}}

    def rag_retriever(state: TriageState) -> dict[str, Any]:
        attempts = state.get("retrieval_attempts", 0)
        plan = state.get("search_plan") if attempts > 0 else None
        plan = plan or build_search_plan(state.get("query", ""), state.get("prediction"), state.get("doc_types"))
        graded = set(state.get("graded_ids", []))
        errors: list[str] = []

        # The three SUN2000 manuals share chapters verbatim; scope inverter results to the
        # string's own model when telemetry names it.
        model = (state.get("telemetry") or {}).get("inverter_model") or None

        def search(item: dict[str, Any]) -> list[RetrievedChunk]:
            return deps.retrieve(item["query"], doc_types=item["doc_types"], top_k=s.retrieval_top_k,
                                 inverter_model=model)

        # Queries are independent network round-trips (embed + Pinecone): run them concurrently.
        with ThreadPoolExecutor(max_workers=min(4, len(plan)) or 1) as pool:
            futures = [pool.submit(search, item) for item in plan]
        per_query: list[list[RetrievedChunk]] = []
        required: list[RetrievedChunk] = []
        for item, fut in zip(plan, futures):
            try:
                hits = fut.result()
            except Exception as exc:  # noqa: BLE001
                errors.append(f"retrieval_failed: {type(exc).__name__}: {exc}")
                continue
            if item.get("required"):
                required += take_required(hits, graded | {c.chunk_id for c in required})
            else:
                per_query.append(hits)
        required_ids = {c.chunk_id for c in required}
        candidates = select_candidates(per_query, graded | required_ids, s.rag_max_candidates)
        return {
            "candidates": [c.model_dump() for c in candidates],
            # Required safety chunks are relevant by policy: straight to the writer, never graded out.
            "relevant_chunks": state.get("relevant_chunks", []) + [c.model_dump() for c in required],
            "safety_citations": list(dict.fromkeys(
                state.get("safety_citations", []) + [c.source_citation for c in required])),
            "graded_ids": state.get("graded_ids", []) + sorted(required_ids),
            "retrieval_attempts": attempts + 1,
            "search_queries": state.get("search_queries", []) + [p["query"] for p in plan],
            "errors": errors,
            "_detail": {"attempt": attempts + 1, "queries": len(plan),
                        "required_safety": [c.source_citation for c in required],
                        "candidates": [c.source_citation for c in candidates]},
        }

    def grade_chunks(state: TriageState) -> dict[str, Any]:
        candidates = state.get("candidates", [])
        context = _prediction_context(state.get("prediction"))
        grader = deps.llm.with_structured_output(ChunkGrade, method=s.llm_structured_method)
        prompts = [
            [SystemMessage(content=GRADER_PROMPT),
             HumanMessage(content=f"QUESTION: {state.get('query') or '(telemetry-only triage)'}\n"
                                  f"DIAGNOSIS: {context}\n\nCHUNK [{c['source_citation']}]:\n{c['text']}")]
            for c in candidates
        ]
        results = grader.batch(prompts, return_exceptions=True) if prompts else []
        relevant = list(state.get("relevant_chunks", []))
        errors: list[str] = []
        verdicts: dict[str, bool] = {}
        for chunk, grade in zip(candidates, results):
            if isinstance(grade, Exception):
                # Conservative: an ungraded chunk is not used for grounding.
                errors.append(f"grading_failed: {chunk['source_citation']}: {type(grade).__name__}")
                verdicts[chunk["source_citation"]] = False
                continue
            verdicts[chunk["source_citation"]] = grade.relevant
            if grade.relevant:
                relevant.append(chunk)
        return {
            "relevant_chunks": relevant,
            "graded_ids": state.get("graded_ids", []) + [c["chunk_id"] for c in candidates],
            "errors": errors,
            "_detail": {"verdicts": verdicts, "relevant_total": len(relevant)},
        }

    def route_after_grading(state: TriageState) -> str:
        # Required safety chunks are always present, so they must not satisfy the "enough
        # relevant sources" test: that would switch off query rewriting for every fault.
        safety = set(state.get("safety_citations", []))
        graded_relevant = [c for c in state.get("relevant_chunks", []) if c["source_citation"] not in safety]
        enough = len(graded_relevant) >= s.rag_min_relevant_chunks
        out_of_retries = state.get("retrieval_attempts", 0) >= s.rag_max_retrieval_attempts
        return NODE_SYNTHESIZER if enough or out_of_retries else NODE_REWRITER

    def rewrite_query(state: TriageState) -> dict[str, Any]:
        previous = state.get("search_queries", [])
        rewriter = deps.llm.with_structured_output(RewrittenQuery, method=s.llm_structured_method)
        try:
            new_query = rewriter.invoke([
                SystemMessage(content=REWRITE_PROMPT),
                HumanMessage(content=f"QUESTION: {state.get('query') or '(telemetry-only triage)'}\n"
                                     f"DIAGNOSIS: {_prediction_context(state.get('prediction'))}\n"
                                     f"PREVIOUS QUERIES: {json.dumps(previous)}"),
            ]).query.strip()
            errors: list[str] = []
        except Exception as exc:  # noqa: BLE001 - fall back to a broadened deterministic query
            fault = (state.get("prediction") or {}).get("predicted_fault", "")
            new_query = f"{state.get('query', '')} {FAULT_KEYWORDS.get(fault, '')} procedure safety".strip()
            errors = [f"rewrite_failed: {type(exc).__name__}"]
        return {"search_plan": [{"query": new_query, "doc_types": state.get("doc_types"), "required": False}], "errors": errors,
                "_detail": {"rewritten_query": new_query}}

    def synthesizer_and_output_guardrail(state: TriageState) -> dict[str, Any]:
        relevant = state.get("relevant_chunks", [])
        prediction = state.get("prediction")
        telemetry = state.get("telemetry")
        user = (
            f"OPERATOR QUESTION: {state.get('query') or '(none: telemetry-only triage)'}\n\n"
            f"TELEMETRY: {json.dumps(telemetry) if telemetry else '(none)'}\n\n"
            f"ML DIAGNOSIS:\n{_prediction_context(prediction)}\n\n"
            f"{_warranty_instruction(relevant, has_case=bool(telemetry))}"
            f"SOURCES:\n{_format_sources(relevant)}"
        )
        errors: list[str] = []
        requires_safety = needs_field_work(prediction)
        writer = deps.llm.with_structured_output(TriageReport, method=s.llm_structured_method)
        messages = [SystemMessage(content=SYNTHESIZER_PROMPT), HumanMessage(content=user)]
        safety_retry = False
        try:
            draft: TriageReport = writer.invoke(messages)
            # Self-correction: a fault report without safety steps is unacceptable, so ask once more,
            # naming the safety sources the writer was given.
            if requires_safety and not draft.immediate_safety_actions:
                safety_retry = True
                cites = state.get("safety_citations") or [c["source_citation"] for c in relevant]
                draft = writer.invoke(messages + [HumanMessage(content=(
                    "Your report has no immediate_safety_actions, but this fault needs field work. Rewrite the "
                    "whole report. immediate_safety_actions must reproduce, step by step, the safety and "
                    f"power-off procedure from these SOURCES: {', '.join(cites)}."
                ))])
        except Exception as exc:  # noqa: BLE001 - never return nothing to a field operator
            errors.append(f"synthesis_failed: {type(exc).__name__}: {exc}")
            draft = _fallback_report(prediction)
        report, grounding = ground_report(draft, relevant, telemetry, prediction, mode=s.grounding_mode,
                                          require_safety=requires_safety)
        return {
            "report": report.model_dump(),
            "grounding": grounding.model_dump(),
            "errors": errors,
            "_detail": {"grounding_passed": grounding.passed, "citations": grounding.valid_citations,
                        "removed_citations": grounding.removed_citations,
                        "unsupported_numbers": grounding.unsupported_numbers,
                        "safety_retry": safety_retry, "missing_safety": grounding.missing_safety},
        }

    graph = StateGraph(TriageState)
    graph.add_node(NODE_INPUT_GUARDRAIL, _traced(NODE_INPUT_GUARDRAIL, input_guardrail))
    graph.add_node(NODE_DIAGNOSER, _traced(NODE_DIAGNOSER, telemetry_diagnoser))
    graph.add_node(NODE_RETRIEVER, _traced(NODE_RETRIEVER, rag_retriever))
    graph.add_node(NODE_GRADER, _traced(NODE_GRADER, grade_chunks))
    graph.add_node(NODE_REWRITER, _traced(NODE_REWRITER, rewrite_query))
    graph.add_node(NODE_SYNTHESIZER, _traced(NODE_SYNTHESIZER, synthesizer_and_output_guardrail))

    graph.add_edge(START, NODE_INPUT_GUARDRAIL)
    graph.add_conditional_edges(
        NODE_INPUT_GUARDRAIL, lambda st: END if st.get("blocked") else NODE_DIAGNOSER, [NODE_DIAGNOSER, END]
    )
    graph.add_edge(NODE_DIAGNOSER, NODE_RETRIEVER)
    graph.add_edge(NODE_RETRIEVER, NODE_GRADER)
    graph.add_conditional_edges(NODE_GRADER, route_after_grading, [NODE_REWRITER, NODE_SYNTHESIZER])
    graph.add_edge(NODE_REWRITER, NODE_RETRIEVER)
    graph.add_edge(NODE_SYNTHESIZER, END)
    return graph.compile(name="solarops-triage")


def _fallback_report(prediction: dict[str, Any] | None) -> TriageReport:
    diag = (
        f"ML predicted {prediction['predicted_fault']} with confidence {prediction['confidence']:.2f}; "
        "the narrative report could not be generated."
        if prediction else "No telemetry diagnosis available; the narrative report could not be generated."
    )
    return TriageReport(
        operator_answer="The triage report could not be generated. Follow site isolation procedures before any work.",
        diagnosis_summary=diag,
        immediate_safety_actions=[],
        troubleshooting_steps=[],
        warranty_assessment="Not assessed: report generation failed.",
        citations=[],
    )


# ----------------------------------------------------------------------------
# Public entry point
# ----------------------------------------------------------------------------


class TriageResult(BaseModel):
    status: Literal["blocked", "completed"]
    guardrail: dict[str, Any]
    prediction: dict[str, Any] | None = None
    report: dict[str, Any] | None = None
    grounding: dict[str, Any] | None = None
    retrieved_citations: list[str] = Field(default_factory=list)
    search_queries: list[str] = Field(default_factory=list)
    retrieval_attempts: int = 0
    trace: list[dict[str, Any]] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    latency_ms: float


_default_graph: Any = None


def default_deps() -> AgentDeps:
    from agent.llm import build_llm
    from ml_pipeline.inference import predict_fault
    from rag_pipeline.retriever import retrieve_docs

    return AgentDeps(llm=build_llm(), retrieve=retrieve_docs, predict=predict_fault)


def get_graph() -> Any:
    global _default_graph
    if _default_graph is None:
        _default_graph = build_graph(default_deps())
    return _default_graph


def run_triage(
    query: str,
    telemetry: dict[str, Any] | None = None,
    doc_types: list[str] | None = None,
    graph: Any = None,
) -> TriageResult:
    """Run the full triage graph and return a typed result."""
    if doc_types:
        unknown = set(doc_types) - VALID_DOC_TYPES
        if unknown:
            raise ValueError(f"Unknown doc_types {sorted(unknown)}")
    graph = graph or get_graph()
    t0 = time.perf_counter()
    final: TriageState = graph.invoke({"query": query, "telemetry": telemetry, "doc_types": doc_types,
                                       "trace": [], "errors": []})
    return TriageResult(
        status="blocked" if final.get("blocked") else "completed",
        guardrail=final["guardrail"],
        prediction=final.get("prediction"),
        report=final.get("report"),
        grounding=final.get("grounding"),
        retrieved_citations=list(dict.fromkeys(c["source_citation"] for c in final.get("relevant_chunks", []))),
        search_queries=final.get("search_queries", []),
        retrieval_attempts=final.get("retrieval_attempts", 0),
        trace=list(final.get("trace", [])),
        errors=list(final.get("errors", [])),
        latency_ms=round((time.perf_counter() - t0) * 1000, 1),
    )
