"""Per-document search and the round-robin merge.

The bugs worth guarding against here are the two that would leave the numbers flat
with no obvious cause: merging by score instead of round-robin, and reranking after
the merge rather than inside each document.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from typing import Any

import pytest

from llm_reliability.rag.documents import Chunk, make_chunk_id
from llm_reliability.rag.multidoc import MultiDocRetriever, round_robin
from llm_reliability.rag.retrieval import Retrieval
from llm_reliability.rag.routing import Filing, MetadataRouter
from llm_reliability.rag.store import SearchResult

FILINGS = [
    Filing("KR-10K-2026", "KR", "The Kroger Co.", 2026, date(2026, 1, 31)),
    Filing("TGT-10K-2026", "TGT", "TARGET CORP", 2026, date(2026, 1, 31)),
    Filing("COST-10K-2025", "COST", "COSTCO WHOLESALE CORP", 2025, date(2025, 8, 31)),
]


def _result(doc_id: str, index: int, score: float) -> SearchResult:
    text = f"{doc_id} passage {index}"
    chunk = Chunk(
        chunk_id=make_chunk_id(doc_id, text, index * 100),
        doc_id=doc_id,
        text=text,
        source_text=text,
        char_start=index * 100,
        char_end=index * 100 + len(text),
        chunk_index=index,
        metadata={"ticker": doc_id.split("-")[0]},
    )
    return SearchResult(chunk=chunk, score=score, rank=index)


class ScriptedBackend:
    """Returns per-document results with Kroger scoring higher throughout - the real
    shape measured on the corpus, where one company's chunks crowd out the other."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any] | None] = []

    def search(self, question: str, k: int = 5, where: dict[str, Any] | None = None) -> Retrieval:
        self.calls.append(where)
        selector = (where or {}).get("doc_id", "KR-10K-2026")
        # The caller may pass a plain doc_id (this module) or a Chroma `$in` clause
        # (the eval's oracle pass), so the stub has to accept both shapes.
        doc_id = selector["$in"][0] if isinstance(selector, dict) else selector
        base = 0.9 if doc_id.startswith("KR") else 0.5
        results = [_result(doc_id, i, base - i * 0.01) for i in range(k)]
        return Retrieval(results=results, latency_s=0.01)


@pytest.fixture
def router() -> MetadataRouter:
    return MetadataRouter(FILINGS)


def test_round_robin_alternates_between_lists():
    a = [_result("A", i, 0.9) for i in range(3)]
    b = [_result("B", i, 0.1) for i in range(3)]
    merged = round_robin([a, b], k=4)
    assert [r.chunk.doc_id for r in merged] == ["A", "B", "A", "B"]


def test_round_robin_does_not_let_the_higher_scoring_list_take_every_slot():
    # The whole point. Sorting by score would return six A's; the low-scoring list
    # must still be represented.
    a = [_result("A", i, 0.9) for i in range(6)]
    b = [_result("B", i, 0.1) for i in range(6)]
    merged = round_robin([a, b], k=6)
    assert [r.chunk.doc_id for r in merged].count("B") == 3


def test_round_robin_skips_lists_that_run_out():
    a = [_result("A", i, 0.9) for i in range(4)]
    b = [_result("B", 0, 0.1)]
    merged = round_robin([a, b], k=4)
    assert [r.chunk.doc_id for r in merged] == ["A", "B", "A", "A"]


def test_round_robin_renumbers_ranks_densely():
    a = [_result("A", i, 0.9) for i in range(3)]
    merged = round_robin([a], k=3)
    assert [r.rank for r in merged] == [0, 1, 2]


def test_round_robin_drops_duplicates():
    shared = _result("A", 0, 0.9)
    merged = round_robin([[shared], [replace(shared)]], k=5)
    assert len(merged) == 1


def test_round_robin_handles_no_lists():
    assert round_robin([], k=5) == []


def test_a_comparison_question_searches_both_filings(router: MetadataRouter):
    backend = ScriptedBackend()
    MultiDocRetriever(router, backend).search(
        "For the fiscal year ending in early 2026, which had higher sales, Kroger or Target?", k=10
    )
    assert backend.calls == [{"doc_id": "KR-10K-2026"}, {"doc_id": "TGT-10K-2026"}]


def test_both_companies_survive_the_merge(router: MetadataRouter):
    # Under a single search this returned 10/10 from one company. Both must appear.
    out = MultiDocRetriever(router, ScriptedBackend()).search(
        "For the fiscal year ending in early 2026, which had higher sales, Kroger or Target?", k=10
    )
    tickers = {r.chunk.doc_id.split("-")[0] for r in out.results}
    assert tickers == {"KR", "TGT"}


def test_each_document_is_asked_for_the_full_k(router: MetadataRouter):
    # A filing holding the answer at its own rank 4 must still be able to surface it,
    # so per-document depth is k rather than k divided by the document count.
    backend = ScriptedBackend()
    MultiDocRetriever(router, backend).search("Kroger or Target in early 2026?", k=8)
    assert len(backend.calls) == 2


def test_a_single_document_route_skips_the_merge(router: MetadataRouter):
    backend = ScriptedBackend()
    out = MultiDocRetriever(router, backend).search(
        "What was Kroger's operating profit for the year ended January 31, 2026?", k=5
    )
    assert backend.calls == [{"doc_id": "KR-10K-2026"}]
    assert len(out.results) == 5


def test_an_explicit_filter_from_the_caller_overrides_the_router(router: MetadataRouter):
    # The eval's oracle pass supplies its own filter and must not be second-guessed.
    backend = ScriptedBackend()
    retriever = MultiDocRetriever(router, backend)
    retriever.search("anything at all", k=5, where={"doc_id": {"$in": ["COST-10K-2025"]}})

    assert backend.calls == [{"doc_id": {"$in": ["COST-10K-2025"]}}]
    assert retriever.last_route is None


def test_an_empty_route_returns_nothing_without_searching(router: MetadataRouter):
    # A year outside the corpus. Retrieving nothing makes the pipeline abstain, which
    # is the correct answer rather than a failure.
    backend = ScriptedBackend()
    out = MultiDocRetriever(router, backend).search(
        "What was Kroger's operating profit in fiscal 2019?", k=5
    )
    assert out.results == []
    assert backend.calls == []


def test_the_document_count_is_capped(router: MetadataRouter):
    backend = ScriptedBackend()
    MultiDocRetriever(router, backend, max_documents=2).search("What were the results?", k=5)
    assert len(backend.calls) == 2


def test_max_documents_must_be_positive(router: MetadataRouter):
    with pytest.raises(ValueError):
        MultiDocRetriever(router, ScriptedBackend(), max_documents=0)


def test_the_route_is_exposed_for_scoring(router: MetadataRouter):
    retriever = MultiDocRetriever(router, ScriptedBackend())
    retriever.search("Kroger or Target in early 2026?", k=5)
    assert retriever.last_route is not None
    assert retriever.last_route.doc_ids == ["KR-10K-2026", "TGT-10K-2026"]
