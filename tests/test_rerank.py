"""Reranking tests, offline.

No cross-encoder is downloaded here: a stub reranker with a known ordering is
enough to pin down the wiring, which is where the bugs would be. Whether the real
model helps is a measurement, not a test - it lives in the eval run.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_reliability.rag.documents import Chunk, make_chunk_id
from llm_reliability.rag.rerank import RerankingRetriever
from llm_reliability.rag.retrieval import Retriever
from llm_reliability.rag.store import ChunkStore, SearchResult

DIM = 4


class StubEmbedder:
    @property
    def dimension(self) -> int:
        return DIM

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0, 0.0]


class ReversingReranker:
    """Reverses whatever it is given. Any ordering the retriever produced is
    therefore visibly overturned, which is the behaviour under test."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def rerank(self, question: str, results: list[SearchResult], k: int) -> list[SearchResult]:
        self.calls.append((question, len(results)))
        from dataclasses import replace

        return [
            replace(r, rank=i) for i, r in enumerate(list(reversed(results))[:k])
        ]


def _chunk(doc_id: str, start: int, text: str) -> Chunk:
    return Chunk(
        chunk_id=make_chunk_id(doc_id, text, start),
        doc_id=doc_id,
        text=f"WMT FY2026\n\n{text}",
        source_text=text,
        char_start=start,
        char_end=start + len(text),
        chunk_index=0,
        metadata={"ticker": "WMT", "company": "Walmart Inc.", "fiscal_year": 2026},
    )


@pytest.fixture
def store(tmp_path: Path) -> ChunkStore:
    store = ChunkStore(tmp_path / "chroma", collection_name="rerank")
    chunks = [_chunk("WMT-10K-2026", i * 100, f"passage number {i}") for i in range(12)]
    store.add(chunks, [[1.0, 0.0, 0.0, 0.0] for _ in chunks])
    return store


@pytest.fixture
def base(store: ChunkStore) -> Retriever:
    return Retriever(StubEmbedder(), store)


def test_reranker_sees_the_deep_candidate_set_not_the_final_k(base: Retriever):
    # The whole point: recall comes from depth, precision from the reranker. If it
    # were handed only k candidates it could not promote anything from rank 11.
    reranker = ReversingReranker()
    RerankingRetriever(base, reranker, candidates=10).search("q", k=3)

    assert reranker.calls[0][1] == 10


def test_only_k_results_come_back(base: Retriever):
    out = RerankingRetriever(base, ReversingReranker(), candidates=10).search("q", k=3)
    assert len(out.results) == 3


def test_ranks_are_renumbered_densely_from_zero(base: Retriever):
    out = RerankingRetriever(base, ReversingReranker(), candidates=10).search("q", k=4)
    assert [r.rank for r in out.results] == [0, 1, 2, 3]


def test_reranking_actually_changes_the_order(base: Retriever):
    plain = base.search("q", k=10)
    reranked = RerankingRetriever(base, ReversingReranker(), candidates=10).search("q", k=10)

    plain_ids = [r.chunk.chunk_id for r in plain.results]
    reranked_ids = [r.chunk.chunk_id for r in reranked.results]
    assert reranked_ids == list(reversed(plain_ids))


def test_asking_for_more_than_the_candidate_depth_still_fetches_enough(base: Retriever):
    # Reranking must never be able to *reduce* recall. If k exceeds the configured
    # candidate depth, the fetch has to widen to k rather than silently truncate.
    reranker = ReversingReranker()
    out = RerankingRetriever(base, reranker, candidates=3).search("q", k=8)

    assert reranker.calls[0][1] == 8
    assert len(out.results) == 8


def test_latency_covers_both_stages(base: Retriever):
    out = RerankingRetriever(base, ReversingReranker(), candidates=10).search("q", k=3)
    assert out.latency_s > 0


def test_empty_retrieval_survives_reranking(tmp_path: Path):
    empty = ChunkStore(tmp_path / "chroma", collection_name="empty")
    out = RerankingRetriever(
        Retriever(StubEmbedder(), empty), ReversingReranker(), candidates=10
    ).search("q", k=5)

    assert out.results == []
    assert out.is_empty


def test_candidate_depth_must_be_positive(base: Retriever):
    with pytest.raises(ValueError):
        RerankingRetriever(base, ReversingReranker(), candidates=0)


def test_it_is_a_drop_in_for_a_plain_retriever(base: Retriever):
    # Both are passed to the same call sites - BaselineRAG and the eval runner - so
    # the signatures have to agree.
    reranking = RerankingRetriever(base, ReversingReranker(), candidates=10)
    for backend in (base, reranking):
        out = backend.search("q", k=2, where={"ticker": "WMT"})
        assert len(out.results) == 2
