"""Offline fakes for external services (Pinecone, embeddings).

The fakes are behavioural, not just call recorders: the index performs real
cosine search with Pinecone-style `$eq` / `$in` metadata filters, and the
embedder is a deterministic hashed bag-of-words model, so retrieval tests check
ranking and filtering, not just that a mock was called.
"""

from __future__ import annotations

import hashlib
import re
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

FAKE_DIM = 512
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_STOP = frozenset("a an the of to and or for in on at by is are be with from that this as it its not no".split())


class FakeEmbedder:
    """Hashed unigram+bigram bag-of-words embeddings, L2-normalised."""

    def __init__(self, dim: int = FAKE_DIM) -> None:
        self.dim = dim
        self.calls = 0

    def _embed(self, text: str) -> list[float]:
        tokens = [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP]
        grams = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
        vec = np.zeros(self.dim)
        for g in grams:
            h = int(hashlib.md5(g.encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0 if (h >> 64) % 2 else -1.0
        norm = np.linalg.norm(vec)
        return (vec / norm if norm else vec).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def _matches_filter(meta: dict[str, Any], flt: dict[str, Any] | None) -> bool:
    if not flt:
        return True
    for key, cond in flt.items():
        value = meta.get(key)
        if isinstance(cond, dict):
            for op, arg in cond.items():
                if op == "$eq" and value != arg:
                    return False
                if op == "$in" and value not in arg:
                    return False
                if op not in {"$eq", "$in"}:
                    raise NotImplementedError(op)
        elif value != cond:
            return False
    return True


class FakeIndex:
    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self.namespaces: dict[str, dict[str, dict[str, Any]]] = {}
        self.upsert_calls = 0
        self.query_calls: list[dict[str, Any]] = []

    def upsert(self, *, vectors: list[dict[str, Any]], namespace: str = "") -> dict[str, int]:
        self.upsert_calls += 1
        ns = self.namespaces.setdefault(namespace, {})
        for rec in vectors:
            assert len(rec["values"]) == self.dimension, "vector dimension mismatch"
            ns[rec["id"]] = rec
        return {"upserted_count": len(vectors)}

    def delete(self, *, ids: list[str] | None = None, delete_all: bool = False,
               filter: dict[str, Any] | None = None, namespace: str = "") -> None:
        if namespace not in self.namespaces:
            raise KeyError("Namespace not found")  # mirrors Pinecone 404
        ns = self.namespaces[namespace]
        if delete_all:
            ns.clear()
        for rid in ids or []:
            ns.pop(rid, None)
        if filter:
            for rid in [r for r, rec in ns.items() if _matches_filter(rec["metadata"], filter)]:
                del ns[rid]

    def query(self, *, vector: list[float], top_k: int, filter: dict[str, Any] | None = None,
              include_metadata: bool = False, namespace: str = "") -> SimpleNamespace:
        self.query_calls.append({"top_k": top_k, "filter": filter, "namespace": namespace})
        q = np.asarray(vector)
        scored = []
        for rec in self.namespaces.get(namespace, {}).values():
            if _matches_filter(rec["metadata"], filter):
                v = np.asarray(rec["values"])
                denom = np.linalg.norm(q) * np.linalg.norm(v)
                scored.append((float(q @ v / denom) if denom else 0.0, rec))
        scored.sort(key=lambda s: s[0], reverse=True)
        matches = [
            SimpleNamespace(id=rec["id"], score=score, metadata=rec["metadata"] if include_metadata else None)
            for score, rec in scored[:top_k]
        ]
        return SimpleNamespace(matches=matches)

    def describe_index_stats(self) -> SimpleNamespace:
        return SimpleNamespace(total_vector_count=sum(len(ns) for ns in self.namespaces.values()))

    def count(self, namespace: str) -> int:
        return len(self.namespaces.get(namespace, {}))


class FakePineconeClient:
    def __init__(self) -> None:
        self.indexes: dict[str, FakeIndex] = {}
        self.create_calls: list[dict[str, Any]] = []
        self.deleted: list[str] = []

    def has_index(self, name: str) -> bool:
        return name in self.indexes

    def create_index(self, *, name: str, dimension: int, metric: str, spec: Any) -> None:
        self.create_calls.append({"name": name, "dimension": dimension, "metric": metric, "spec": spec})
        self.indexes[name] = FakeIndex(dimension)

    def delete_index(self, name: str) -> None:
        self.deleted.append(name)
        del self.indexes[name]

    def describe_index(self, name: str) -> SimpleNamespace:
        return SimpleNamespace(dimension=self.indexes[name].dimension)

    def Index(self, name: str) -> FakeIndex:  # noqa: N802 - mirrors the SDK
        return self.indexes[name]


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def fake_pinecone() -> FakePineconeClient:
    return FakePineconeClient()
