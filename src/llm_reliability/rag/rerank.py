"""Reranking: fetch a deep candidate set, then reorder it with a model that reads
the question and the chunk together.

Why this exists, from the Phase 2a measurement rather than from taste. Unfiltered
`recall_any@30` is 0.90 while `recall_any@5` is 0.23: the answer is almost always
retrieved, and almost never near the top. Similarity spread across the top five is
0.012-0.024, so the bi-encoder is barely distinguishing candidates at all - the
ordering is close to noise.

That is not fixable with a different bi-encoder. A bi-encoder embeds the question
and the chunk *separately* and compares two vectors, so it never sees the pair; the
chunk vector was computed at ingest time, before any question existed. MiniLM makes
the same mistake bge does, measured in Phase 1.

A cross-encoder reads `(question, chunk)` as a single input and scores how well the
chunk answers the question. Far more accurate and far slower, which is why it runs
over ~30 candidates rather than 5,040. The bi-encoder's job becomes recall; the
cross-encoder's job is precision.

Runs locally on CPU. No API key, no per-query cost.
"""

from __future__ import annotations

import logging
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Protocol

from .retrieval import Retrieval, Retriever
from .store import SearchResult

if TYPE_CHECKING:  # pragma: no cover - import cost is paid only at runtime
    from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)

# Small, fast, the standard baseline for this task.
DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# How many candidates to pull before reranking. 30 is where unfiltered recall_any
# reaches 0.90; 50 reaches 0.97 for roughly 65% more scoring work.
DEFAULT_CANDIDATES = 30


class Reranker(Protocol):
    """What `RerankingRetriever` depends on, so tests can substitute something
    trivial and stay offline."""

    def rerank(self, question: str, results: list[SearchResult], k: int) -> list[SearchResult]: ...


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        batch_size: int = 32,
        use_context_header: bool = True,
    ) -> None:
        from sentence_transformers import CrossEncoder

        logger.info("loading cross-encoder %s", model_name)
        self._model: CrossEncoder = CrossEncoder(model_name)
        self._batch_size = batch_size
        # `chunk.text` carries the provenance header naming company, form and fiscal
        # year; `source_text` is the bare filing text. With four near-identical
        # retailers in the corpus, telling the model which company it is looking at
        # plausibly matters, so this is a switch rather than an assumption.
        self._use_context_header = use_context_header
        self.model_name = model_name

    def _passage(self, result: SearchResult) -> str:
        chunk = result.chunk
        return chunk.text if self._use_context_header else chunk.source_text

    def rerank(self, question: str, results: list[SearchResult], k: int) -> list[SearchResult]:
        if not results:
            return []

        pairs = [(question, self._passage(r)) for r in results]
        scores = self._model.predict(pairs, batch_size=self._batch_size)

        ordered = sorted(zip(results, scores, strict=True), key=lambda p: float(p[1]), reverse=True)
        # Rank is renumbered so downstream code sees a dense 0-based ordering, the
        # same shape the store returns. The bi-encoder score is replaced rather than
        # kept: two scores on one result invites comparing values from different
        # models on different scales.
        return [
            replace(result, score=float(score), rank=rank)
            for rank, (result, score) in enumerate(ordered[:k])
        ]


class RerankingRetriever:
    """A `Retriever` with a reranking stage bolted on.

    Deliberately exposes the same `search(question, k, where)` signature, so it is a
    drop-in wherever a `Retriever` is used and the A/B costs one constructor
    argument. `Retriever` itself stays untouched - it is the committed baseline, and
    a baseline that quietly acquires features stops being one.
    """

    def __init__(
        self,
        retriever: Retriever,
        reranker: Reranker,
        candidates: int = DEFAULT_CANDIDATES,
    ) -> None:
        if candidates < 1:
            raise ValueError(f"candidates must be positive, got {candidates}")
        self._retriever = retriever
        self._reranker = reranker
        self.candidates = candidates

    def search(
        self,
        question: str,
        k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> Retrieval:
        # Never fetch fewer than the caller asked for: reranking must not be able to
        # reduce recall, only reorder within what it was given.
        depth = max(self.candidates, k)
        first = self._retriever.search(question, k=depth, where=where)

        started = time.perf_counter()
        reranked = self._reranker.rerank(question, list(first.results), k)
        rerank_s = time.perf_counter() - started

        logger.debug(
            "reranked %d candidates to %d in %.3fs", len(first.results), len(reranked), rerank_s
        )
        return Retrieval(results=reranked, latency_s=first.latency_s + rerank_s)
