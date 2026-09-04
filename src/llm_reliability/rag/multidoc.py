"""Search each relevant filing separately, then interleave.

The problem this exists for, measured on ten comparison questions: retrieval never
once returned both sides. Restricted to exactly the two relevant filings, the top 10
came back 10/10 from one company. One question becomes one vector, that vector lands
in one neighbourhood, and it stays there. `cross_company recall_all` was 0.00
unfiltered under both rerankers - a reranker can only reorder what it was handed, and
the second company was never in the pile.

Two design points, both of which quietly undo the whole thing if reversed:

**Rerank inside each document, then merge.** Interleaving first and reranking the
merged list lets the cross-encoder re-sort by its own score, and since one company's
chunks score higher it reassembles the exact 10/10 problem. That ordering is enforced
here by construction: the per-document backend is called first and already includes
whatever reranking is configured, and the merge never rescores.

**Round-robin, not by score.** Merging the per-document lists by score hands every
slot to whichever filing scores higher - the same bug in a different costume.
Round-robin *guarantees* representation instead of hoping for it.

Bounds worth knowing, both already measured. Capping per-document contribution from a
single deep search tops out at 0.20, because for 80% of comparison questions the
second company is not in the top 50 at all. Searching each document separately tops
out at 0.90. That gap is why this module searches rather than filters.
"""

from __future__ import annotations

import logging
import time
from dataclasses import replace
from typing import Any, Protocol

from .retrieval import Retrieval
from .routing import MetadataRouter, Route
from .store import SearchResult

logger = logging.getLogger(__name__)


class SearchBackend(Protocol):
    """A `Retriever`, or a `RerankingRetriever` wrapping one."""

    def search(
        self, question: str, k: int = 5, where: dict[str, Any] | None = None
    ) -> Retrieval: ...


def round_robin(lists: list[list[SearchResult]], k: int) -> list[SearchResult]:
    """Take the best from each list, then the second from each, until k.

    Lists that run out are skipped rather than padded, so a question routed to three
    filings where one has little to say still fills its k.
    """
    merged: list[SearchResult] = []
    seen: set[str] = set()
    for position in range(max((len(results) for results in lists), default=0)):
        for results in lists:
            if position >= len(results):
                continue
            result = results[position]
            if result.chunk.chunk_id in seen:
                continue
            seen.add(result.chunk.chunk_id)
            merged.append(result)
            if len(merged) == k:
                return [replace(r, rank=i) for i, r in enumerate(merged)]
    return [replace(r, rank=i) for i, r in enumerate(merged)]


class MultiDocRetriever:
    """Routes a question to filings, searches each one, interleaves the results.

    Exposes the same `search(question, k, where)` signature as `Retriever`, so it is
    a drop-in at both call sites. An explicit `where` from the caller wins over the
    router: the eval's oracle pass supplies one, and it must not be second-guessed.
    """

    def __init__(
        self,
        router: MetadataRouter,
        backend: SearchBackend,
        max_documents: int = 6,
    ) -> None:
        if max_documents < 1:
            raise ValueError(f"max_documents must be positive, got {max_documents}")
        self._router = router
        self._backend = backend
        self.max_documents = max_documents
        self.last_route: Route | None = None

    def search(
        self,
        question: str,
        k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> Retrieval:
        if where is not None:
            self.last_route = None
            return self._backend.search(question, k=k, where=where)

        route = self._router.route(question)
        self.last_route = route

        if route.is_empty:
            # A company named with a period the corpus does not hold. Returning
            # nothing is correct: the pipeline abstains on empty retrieval, which is
            # the right answer for a question about a year we do not have.
            logger.debug("empty route for %r (%s)", question[:60], route.reason)
            return Retrieval(results=[], latency_s=0.0)

        doc_ids = route.doc_ids[: self.max_documents]
        if len(doc_ids) == 1:
            return self._backend.search(question, k=k, where={"doc_id": doc_ids[0]})

        started = time.perf_counter()
        # Each document gets a full k, so a filing holding the answer at its own rank
        # 4 can still surface it. The merge decides how many of each survive.
        per_document = [
            self._backend.search(question, k=k, where={"doc_id": doc_id}).results
            for doc_id in doc_ids
        ]
        merged = round_robin(per_document, k)
        elapsed = time.perf_counter() - started

        logger.debug(
            "searched %d documents, merged %d results in %.3fs", len(doc_ids), len(merged), elapsed
        )
        return Retrieval(results=merged, latency_s=elapsed)
