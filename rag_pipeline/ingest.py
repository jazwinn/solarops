"""Chunk reference docs, embed them and upsert into Pinecone Serverless.

Usage:
    python -m rag_pipeline.ingest              # create index if missing, replace each doc's vectors
    python -m rag_pipeline.ingest --reset      # drop and recreate the index first
    python -m rag_pipeline.ingest --dry-run    # chunk only, print a summary (no API keys needed)
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterator, Sequence, TypeVar

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.logging_utils import get_logger  # noqa: E402
from core.settings import Settings, get_settings  # noqa: E402
from rag_pipeline.chunker import Chunk, chunk_directory  # noqa: E402
from rag_pipeline.clients import (  # noqa: E402
    Embedder,
    build_embedder,
    build_pinecone_client,
    ensure_index,
    resolve_embedding_dimension,
)

logger = get_logger(__name__)
T = TypeVar("T")


def _batched(items: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def chunk_to_record(chunk: Chunk, vector: list[float]) -> dict[str, Any]:
    """Pinecone record: metadata is flat str/int fields + the chunk text for retrieval."""
    return {
        "id": chunk.chunk_id,
        "values": vector,
        "metadata": {**chunk.metadata.model_dump(), "text": chunk.text},
    }


def delete_doc_vectors(index: Any, doc_ids: Sequence[str], namespace: str) -> None:
    """Drop existing vectors for these docs so re-ingesting an edited doc leaves no stale chunks."""
    for doc_id in doc_ids:
        try:
            index.delete(filter={"doc_id": {"$eq": doc_id}}, namespace=namespace)
        except Exception as exc:  # noqa: BLE001 - a fresh index/namespace has nothing to delete (404)
            logger.info("stale_delete_skipped", extra={"doc_id": doc_id, "reason": type(exc).__name__})


def upsert_chunks(
    chunks: Sequence[Chunk],
    index: Any,
    embedder: Embedder,
    namespace: str,
    embed_batch_size: int = 64,
    upsert_batch_size: int = 100,
) -> int:
    """Embed and upsert chunks in batches. Deterministic ids make re-runs idempotent."""
    records: list[dict[str, Any]] = []
    for batch in _batched(chunks, embed_batch_size):
        vectors = embedder.embed_documents([c.text for c in batch])
        if len(vectors) != len(batch):
            raise RuntimeError(f"Embedder returned {len(vectors)} vectors for {len(batch)} texts.")
        records.extend(chunk_to_record(c, v) for c, v in zip(batch, vectors))
    for batch in _batched(records, upsert_batch_size):
        index.upsert(vectors=list(batch), namespace=namespace)
    logger.info("chunks_upserted", extra={"count": len(records), "namespace": namespace})
    return len(records)


def ingest(
    settings: Settings | None = None,
    reset: bool = False,
    pinecone_client: Any = None,
    embedder: Embedder | None = None,
) -> dict[str, Any]:
    """End-to-end ingest. Clients may be injected for tests."""
    settings = settings or get_settings()
    chunks = chunk_directory(settings.docs_dir)
    if not chunks:
        raise FileNotFoundError(f"No documents found in {settings.docs_dir}. Run `python -m scripts.seed_data`.")
    pc = pinecone_client or build_pinecone_client(settings)
    embedder = embedder or build_embedder(settings)
    dimension = resolve_embedding_dimension(embedder, settings)
    index = ensure_index(pc, dimension, settings, reset=reset)
    if not reset:
        delete_doc_vectors(index, sorted({c.metadata.doc_id for c in chunks}), settings.pinecone_namespace)
    count = upsert_chunks(
        chunks, index, embedder, settings.pinecone_namespace, settings.embed_batch_size, settings.upsert_batch_size
    )
    summary = {
        "index": settings.pinecone_index_name,
        "namespace": settings.pinecone_namespace,
        "embedding_model": settings.embedding_model,
        "dimension": dimension,
        "upserted": count,
        "by_doc_type": dict(Counter(c.metadata.doc_type for c in chunks)),
        "reset": reset,
    }
    logger.info("ingest_complete", extra=summary)
    return summary


def dry_run(settings: Settings | None = None) -> None:
    settings = settings or get_settings()
    chunks = chunk_directory(settings.docs_dir)
    print(f"{len(chunks)} chunks from {settings.docs_dir}")
    print(f"{'source_citation':<28} {'type':<6} {'chars':>5}  section_title")
    for c in chunks:
        m = c.metadata
        print(f"{m.source_citation:<28} {m.content_type:<6} {len(c.text):>5}  {m.section_title}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reset", action="store_true", help="Delete and recreate the Pinecone index first.")
    parser.add_argument("--dry-run", action="store_true", help="Chunk and print a summary; no network calls.")
    args = parser.parse_args()
    if args.dry_run:
        dry_run()
    else:
        ingest(reset=args.reset)


if __name__ == "__main__":
    main()
