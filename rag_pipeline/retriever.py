"""Metadata-filtered Pinecone retrieval with score thresholding."""

from __future__ import annotations

from typing import Any, Iterable

from pydantic import BaseModel, Field

from core.logging_utils import get_logger
from core.settings import get_settings
from rag_pipeline.chunker import ALL_MODELS, VALID_DOC_TYPES
from rag_pipeline.clients import Embedder, get_embedder, get_index

logger = get_logger(__name__)


class RetrievedChunk(BaseModel):
    text: str
    score: float = Field(description="Cosine similarity reported by Pinecone.")
    source_citation: str
    chunk_id: str
    doc_id: str
    doc_type: str
    section_id: str
    section_title: str
    content_type: str = "prose"
    publisher: str = ""


def build_filter(doc_types: Iterable[str] | None, inverter_model: str | None = None) -> dict[str, Any] | None:
    """Pinecone metadata filter for doc types and, optionally, one inverter model.

    With `inverter_model`, chunks tagged for other inverter models are excluded, while
    model-independent chunks (tagged "*": module documents, the shared alarm
    reference) still match. Without it, every model's manual is searchable.
    """
    clauses: list[dict[str, Any]] = []
    if doc_types:
        types = sorted(set(doc_types))
        unknown = set(types) - VALID_DOC_TYPES
        if unknown:
            raise ValueError(f"Unknown doc_types {sorted(unknown)}; expected subset of {sorted(VALID_DOC_TYPES)}")
        clauses.append({"doc_type": {"$in": types}})
    if inverter_model:
        clauses.append({"inverter_models": {"$in": [inverter_model, ALL_MODELS]}})
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def _get(obj: Any, key: str, default: Any = None) -> Any:
    """Pinecone responses support attribute access; plain dicts (and some fakes) do not."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _parse_matches(response: Any) -> list[RetrievedChunk]:
    chunks: list[RetrievedChunk] = []
    for match in _get(response, "matches", []) or []:
        meta = _get(match, "metadata", {}) or {}
        if "text" not in meta or "source_citation" not in meta:
            logger.warning("match_missing_metadata", extra={"id": _get(match, "id")})
            continue
        chunks.append(
            RetrievedChunk(
                text=meta["text"],
                score=float(_get(match, "score", 0.0)),
                source_citation=meta["source_citation"],
                chunk_id=str(_get(match, "id")),
                doc_id=meta.get("doc_id", ""),
                doc_type=meta.get("doc_type", ""),
                section_id=str(meta.get("section_id", "")),
                section_title=meta.get("section_title", ""),
                content_type=meta.get("content_type", "prose"),
                publisher=meta.get("publisher", ""),
            )
        )
    return chunks


def retrieve_docs(
    query: str,
    doc_types: list[str] | None = None,
    top_k: int = 4,
    min_score: float | None = None,
    *,
    inverter_model: str | None = None,
    index: Any = None,
    embedder: Embedder | None = None,
    namespace: str | None = None,
) -> list[RetrievedChunk]:
    """Embed `query`, search Pinecone (filtered by doc type / inverter model), drop low scores.

    Returns at most `top_k` chunks, best first. Results below `min_score`
    (default `RETRIEVAL_MIN_SCORE`) are discarded, so an off-topic query can
    legitimately return an empty list; callers treat that as "no grounding".
    """
    if not query.strip():
        return []
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    settings = get_settings()
    floor = settings.retrieval_min_score if min_score is None else min_score
    index = index if index is not None else get_index()
    embedder = embedder if embedder is not None else get_embedder()

    response = index.query(
        vector=embedder.embed_query(query),
        top_k=top_k,
        filter=build_filter(doc_types, inverter_model),
        include_metadata=True,
        namespace=namespace or settings.pinecone_namespace,
    )
    matches = _parse_matches(response)
    kept = sorted((m for m in matches if m.score >= floor), key=lambda m: m.score, reverse=True)[:top_k]
    logger.info(
        "retrieval",
        extra={
            "doc_types": doc_types,
            "inverter_model": inverter_model,
            "top_k": top_k,
            "returned": len(matches),
            "kept": len(kept),
            "min_score": floor,
            "citations": [m.source_citation for m in kept],
        },
    )
    return kept
