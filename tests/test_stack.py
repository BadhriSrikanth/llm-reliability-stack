"""The assembled retrieval stack, offline.

What matters here is that the stack answering questions is the stack that was
measured, in the order it was measured. Both ways of getting that wrong are silent:
different defaults just move the numbers, and reranking after the merge just
flattens them.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from llm_reliability.llm import FakeLLMClient
from llm_reliability.rag.documents import Chunk, make_chunk_id
from llm_reliability.rag.multidoc import MultiDocRetriever
from llm_reliability.rag.pipeline import BaselineRAG
from llm_reliability.rag.rerank import RerankingRetriever
from llm_reliability.rag.retrieval import Retriever
from llm_reliability.rag.routing import Filing
from llm_reliability.rag.stack import StackConfig, build_retriever
from llm_reliability.rag.store import ChunkStore, SearchResult

MEASURED = Path(__file__).parents[1] / "data" / "evals" / "route-rerank-minilm-c30.json"

FILINGS = [
    Filing("KR-10K-2026", "KR", "The Kroger Co.", 2026, date(2026, 1, 31)),
    Filing("TGT-10K-2026", "TGT", "TARGET CORP", 2026, date(2026, 1, 31)),
]

OFF = StackConfig(rerank_model=None, route=False)


class StubEmbedder:
    dimension = 4

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0, 0.0]


class RecordingReranker:
    """Reverses what it is given and remembers which filings each call saw."""

    def __init__(self) -> None:
        self.calls: list[set[str]] = []

    def rerank(self, question: str, results: list[SearchResult], k: int) -> list[SearchResult]:
        self.calls.append({r.chunk.doc_id for r in results})
        return list(reversed(results))[:k]


def _chunk(doc_id: str, index: int) -> Chunk:
    text = f"{doc_id} passage {index}"
    return Chunk(
        chunk_id=make_chunk_id(doc_id, text, index * 100),
        doc_id=doc_id,
        text=text,
        source_text=text,
        char_start=index * 100,
        char_end=index * 100 + len(text),
        chunk_index=index,
        metadata={"ticker": doc_id.split("-")[0], "fiscal_year": 2026},
    )


@pytest.fixture
def base(tmp_path: Path) -> Retriever:
    store = ChunkStore(tmp_path / "chroma", collection_name="test")
    chunks = [_chunk(doc_id, i) for doc_id in ("KR-10K-2026", "TGT-10K-2026") for i in range(4)]
    # Kroger points closer to every query, the measured shape where one company's
    # chunks crowd out the other's in a single search.
    vectors = [[1.0, 0.1 * i, 0.0, 0.0] for i in range(4)] + [
        [0.5, 1.0 + 0.1 * i, 0.0, 0.0] for i in range(4)
    ]
    store.add(chunks, vectors)
    return Retriever(StubEmbedder(), store)


def test_defaults_are_the_measured_configuration():
    # Guards against the defaults drifting from the run the 0.57 came from.
    measured = json.loads(MEASURED.read_text(encoding="utf-8"))["config"]
    config = StackConfig()
    assert config.rerank_model == measured["rerank_model"]
    assert config.candidates == measured["rerank_candidates"]
    assert config.context_header == measured["rerank_context_header"]
    assert config.route == measured["routing"]
    assert config.max_documents == measured["max_documents"]


def test_everything_off_is_the_plain_retriever(base: Retriever):
    assert build_retriever(base, FILINGS, OFF) is base


def test_an_injected_reranker_replaces_the_cross_encoder(base: Retriever):
    reranker = RecordingReranker()
    stack = build_retriever(base, FILINGS, StackConfig(route=False), reranker=reranker)
    assert isinstance(stack, RerankingRetriever)
    stack.search("q", k=2)
    assert len(reranker.calls) == 1


def test_routing_wraps_reranking(base: Retriever):
    stack = build_retriever(base, FILINGS, reranker=RecordingReranker())
    assert isinstance(stack, MultiDocRetriever)


def test_reranking_runs_inside_each_filing_before_the_merge(base: Retriever):
    # If reranking saw the merged list it would see both filings at once.
    reranker = RecordingReranker()
    stack = build_retriever(base, FILINGS, reranker=reranker)
    out = stack.search("Which company held more cash at January 31, 2026, Target or Kroger?", k=4)

    assert len(reranker.calls) == 2
    assert all(len(seen) == 1 for seen in reranker.calls)
    assert [r.chunk.doc_id for r in out.results].count("TGT-10K-2026") == 2


def test_an_explicit_filter_skips_the_router_but_is_still_reranked(base: Retriever):
    reranker = RecordingReranker()
    stack = build_retriever(base, FILINGS, reranker=reranker)
    out = stack.search("anything", k=3, where={"doc_id": "TGT-10K-2026"})

    assert reranker.calls == [{"TGT-10K-2026"}]
    assert {r.chunk.doc_id for r in out.results} == {"TGT-10K-2026"}


def test_pipeline_abstains_without_a_model_call_on_a_year_outside_the_corpus(base: Retriever):
    # Six of the ten unanswerable golden questions take this path. The 2b grader has to
    # count these as the router's abstentions, not the model's.
    client = FakeLLMClient(responses=["this must never be returned"])
    rag = BaselineRAG(
        retriever=build_retriever(base, FILINGS, reranker=RecordingReranker()),
        client=client,
        model="fake-model-v1",
    )
    answer = rag.ask("What were Kroger's total assets as of February 1, 2020?")

    assert client.call_count == 0
    assert answer.abstained
    assert answer.sources == []
