"""Lazily-constructed embedding and Pinecone clients.

Kept separate from ingest/retrieve so tests (and the API health check) can swap in
fakes, and so importing the RAG package never requires API keys.
"""

from __future__ import annotations

import threading
from typing import Any, Protocol, runtime_checkable

from core.logging_utils import get_logger
from core.settings import Settings, get_settings

logger = get_logger(__name__)


@runtime_checkable
class Embedder(Protocol):
    """Subset of the LangChain `Embeddings` interface we rely on."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class MissingCredentialsError(RuntimeError):
    """Raised when a required API key is not configured."""


def build_embedder(settings: Settings | None = None) -> Embedder:
    """OpenAI-compatible embeddings (OpenAI, OpenRouter, Gemini's OpenAI endpoint)."""
    from langchain_openai import OpenAIEmbeddings

    settings = settings or get_settings()
    if settings.openai_api_key is None:
        raise MissingCredentialsError("OPENAI_API_KEY is not set; required for embeddings.")
    custom_endpoint = settings.openai_base_url is not None
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        dimensions=settings.embedding_dimension,
        openai_api_key=settings.openai_api_key,  # type: ignore[arg-type]
        openai_api_base=settings.openai_base_url,
        # tiktoken pre-tokenisation only matches OpenAI's own models; non-OpenAI
        # endpoints expect raw strings.
        check_embedding_ctx_length=not custom_endpoint,
    )


def build_pinecone_client(settings: Settings | None = None) -> Any:
    from pinecone import Pinecone

    settings = settings or get_settings()
    if settings.pinecone_api_key is None:
        raise MissingCredentialsError("PINECONE_API_KEY is not set.")
    return Pinecone(api_key=settings.pinecone_api_key.get_secret_value())


def resolve_embedding_dimension(embedder: Embedder, settings: Settings | None = None) -> int:
    """Vector size the index must have: the configured value, else probed from the model.

    OpenRouter does not publish dimensions for most embedding models, so probing
    one embedding is the only reliable source.
    """
    settings = settings or get_settings()
    probed = len(embedder.embed_query("dimension probe"))
    if settings.embedding_dimension is not None and probed != settings.embedding_dimension:
        raise ValueError(
            f"EMBEDDING_DIMENSION={settings.embedding_dimension} but {settings.embedding_model!r} returned "
            f"{probed}-d vectors. Unset EMBEDDING_DIMENSION, or use a model that supports reduced dimensions."
        )
    logger.info("embedding_dimension_resolved", extra={"model": settings.embedding_model, "dimension": probed})
    return probed


def ensure_index(pc: Any, dimension: int, settings: Settings | None = None, reset: bool = False) -> Any:
    """Create (or with `reset`, recreate) the serverless index and return a handle."""
    from pinecone import ServerlessSpec

    settings = settings or get_settings()
    name = settings.pinecone_index_name
    if reset and pc.has_index(name):
        logger.warning("pinecone_index_deleting", extra={"index": name})
        pc.delete_index(name)
    if not pc.has_index(name):
        logger.info(
            "pinecone_index_creating",
            extra={"index": name, "dimension": dimension, "region": settings.pinecone_region},
        )
        pc.create_index(
            name=name,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
        )  # blocks until the index is ready
    else:
        dim = pc.describe_index(name).dimension
        if dim != dimension:
            raise ValueError(
                f"Index {name!r} has dimension {dim} but {settings.embedding_model!r} produces {dimension}-d "
                "vectors (embedding model changed?). Re-run ingest with --reset."
            )
    return pc.Index(name)


# ----------------------------------------------------------------------------
# Process-wide singletons for the retriever / API
# ----------------------------------------------------------------------------
_lock = threading.Lock()
_embedder: Embedder | None = None
_index: Any = None


def get_embedder() -> Embedder:
    global _embedder
    with _lock:
        if _embedder is None:
            _embedder = build_embedder()
        return _embedder


def get_index() -> Any:
    """Handle to an existing index (does not create it)."""
    global _index
    with _lock:
        if _index is None:
            settings = get_settings()
            _index = build_pinecone_client(settings).Index(settings.pinecone_index_name)
        return _index


def set_clients(embedder: Embedder | None = None, index: Any = None) -> None:
    """Override the singletons (tests, or the API wiring its own clients)."""
    global _embedder, _index
    with _lock:
        if embedder is not None:
            _embedder = embedder
        if index is not None:
            _index = index


def reset_clients() -> None:
    global _embedder, _index
    with _lock:
        _embedder, _index = None, None


def pinecone_healthcheck() -> dict[str, Any]:
    """Cheap connectivity probe used by GET /health."""
    try:
        stats = get_index().describe_index_stats()
        total = getattr(stats, "total_vector_count", None)
        if total is None and isinstance(stats, dict):
            total = stats.get("total_vector_count")
        return {"ok": True, "total_vector_count": total}
    except Exception as exc:  # noqa: BLE001 - health check reports, never raises
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
