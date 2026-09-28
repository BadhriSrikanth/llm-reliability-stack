"""Query in, ranked chunks out.

Deliberately thin. Embed the question, search, return results in order. No
reranking, no hybrid keyword search, no query expansion — those are later phases
if the Phase 2 numbers say they are needed, and adding them now would mean the
baseline is not a baseline.

Filtering is here because the corpus needs it: four retailers with overlapping
fiscal years, where "operating income in 2024" is genuinely three different
questions. Phase 2 uses the same filters to ask scoped questions.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Protocol

from .embeddings import Embedder
from .store import ChunkStore, SearchResult

logger = logging.getLogger(__name__)

DEFAULT_K = 5


@dataclass(frozen=True)
class Retrieval:
    results: list[SearchResult]
    latency_s: float

    @property
    def is_empty(self) -> bool:
        return not self.results


class SearchBackend(Protocol):
    """Anything with `Retriever`'s `search` signature: a `Retriever`, or one wrapped
    in reranking and routing. Every stage is a drop-in for the one it wraps, so the
    callers depend on this rather than on any concrete class."""

    def search(
        self, question: str, k: int = DEFAULT_K, where: dict[str, Any] | None = None
    ) -> Retrieval: ...


def build_filter(
    ticker: str | None = None, fiscal_year: int | None = None
) -> dict[str, Any] | None:
    """A Chroma `where` clause, or None when nothing is being narrowed."""
    clauses: list[dict[str, Any]] = []
    if ticker:
        clauses.append({"ticker": ticker.upper()})
    if fiscal_year:
        clauses.append({"fiscal_year": int(fiscal_year)})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


class Retriever:
    def __init__(self, embedder: Embedder, store: ChunkStore) -> None:
        self._embedder = embedder
        self._store = store

    def search(
        self,
        question: str,
        k: int = DEFAULT_K,
        where: dict[str, Any] | None = None,
    ) -> Retrieval:
        started = time.perf_counter()
        # bge expects its instruction prefix on the query and none on documents;
        # `embed_query` applies it, which is why this does not call embed_documents.
        vector = self._embedder.embed_query(question)
        results = self._store.search(vector, k=k, where=where)
        elapsed = time.perf_counter() - started

        logger.debug("retrieved %d chunks in %.3fs", len(results), elapsed)
        return Retrieval(results=results, latency_s=elapsed)
