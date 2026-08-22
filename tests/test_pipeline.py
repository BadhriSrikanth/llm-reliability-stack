"""Pipeline tests, run entirely offline against a fake model and a temp database.

The scripted fake client is what makes these deterministic: the model returns
exactly what the test says it returns, so assertions are about the *pipeline's*
behaviour rather than about what a real model happened to produce that day.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_reliability.llm import FakeLLMClient
from llm_reliability.rag.documents import Chunk, make_chunk_id
from llm_reliability.rag.pipeline import Answer, BaselineRAG
from llm_reliability.rag.prompts import ABSTAIN_PHRASE, SYSTEM_PROMPT, build_user_message
from llm_reliability.rag.retrieval import Retriever, build_filter
from llm_reliability.rag.store import ChunkStore

DIM = 4


class StubEmbedder:
    """Maps a handful of known strings to fixed vectors. No model, no download."""

    def __init__(self, vectors: dict[str, list[float]] | None = None) -> None:
        self._vectors = vectors or {}

    @property
    def dimension(self) -> int:
        return DIM

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vectors.get(t, [1.0, 0.0, 0.0, 0.0]) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vectors.get(text, [1.0, 0.0, 0.0, 0.0])


def _chunk(doc_id: str, start: int, text: str, ticker: str, year: int) -> Chunk:
    return Chunk(
        chunk_id=make_chunk_id(doc_id, text, start),
        doc_id=doc_id,
        text=f"{ticker} FY{year}\n\n{text}",
        source_text=text,
        char_start=start,
        char_end=start + len(text),
        chunk_index=0,
        metadata={"ticker": ticker, "company": f"{ticker} Inc.", "fiscal_year": year},
    )


@pytest.fixture
def populated_store(tmp_path: Path) -> ChunkStore:
    store = ChunkStore(tmp_path / "chroma", collection_name="test")
    # These must differ in *direction*, not magnitude: the store uses cosine
    # distance, so [1,0,0,0] and [0.9,0,0,0] are identical to it and the ranking
    # would be arbitrary.
    store.add(
        [
            _chunk("WMT-10K-2026", 100, "Operating income was 29,825 million.", "WMT", 2026),
            _chunk("WMT-10K-2024", 100, "Operating income was 27,012 million.", "WMT", 2024),
            _chunk("COST-10K-2025", 100, "Membership fees were 5,323 million.", "COST", 2025),
        ],
        [[1.0, 0.0, 0.0, 0.0], [0.8, 0.6, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
    )
    return store


def _rag(store: ChunkStore, client: FakeLLMClient) -> BaselineRAG:
    return BaselineRAG(
        retriever=Retriever(StubEmbedder(), store),
        client=client,
        model="fake-model-v1",
    )


def test_answer_carries_sources_usage_and_timings(populated_store: ChunkStore):
    client = FakeLLMClient(responses=["Operating income was 29,825 million [1]."])
    answer = _rag(populated_store, client).ask("operating income?", k=2)

    assert answer.text.startswith("Operating income")
    assert len(answer.sources) == 2
    assert answer.usage.input_tokens > 0
    assert answer.retrieval_s >= 0
    assert answer.total_s == answer.retrieval_s + answer.generation_s


def test_retrieved_excerpts_are_numbered_for_citation(populated_store: ChunkStore):
    client = FakeLLMClient(responses=["answer"])
    _rag(populated_store, client).ask("operating income?", k=2)

    sent = client.calls[0].messages[0].content
    assert "[1]" in sent and "[2]" in sent
    assert "Operating income was 29,825 million." in sent


def test_system_prompt_is_sent(populated_store: ChunkStore):
    client = FakeLLMClient(responses=["answer"])
    _rag(populated_store, client).ask("q", k=1)
    assert client.calls[0].system == SYSTEM_PROMPT


def test_empty_retrieval_abstains_without_calling_the_model(tmp_path: Path):
    # Calling the model with no evidence invites exactly the failure the project
    # exists to prevent, and costs money to do it.
    empty = ChunkStore(tmp_path / "chroma", collection_name="empty")
    client = FakeLLMClient(responses=["this must never be returned"])
    answer = _rag(empty, client).ask("anything")

    assert client.call_count == 0
    assert answer.abstained
    assert answer.cost_usd == 0.0


def test_abstention_is_detected_from_the_agreed_phrase(populated_store: ChunkStore):
    client = FakeLLMClient(responses=[f"{ABSTAIN_PHRASE} — the excerpts cover FY2026 only."])
    assert _rag(populated_store, client).ask("2019 revenue?").abstained


def test_a_normal_answer_is_not_read_as_abstention(populated_store: ChunkStore):
    client = FakeLLMClient(responses=["Operating income was 29,825 million [1]."])
    assert not _rag(populated_store, client).ask("operating income?").abstained


def test_metadata_filter_scopes_which_filing_is_searched(populated_store: ChunkStore):
    client = FakeLLMClient(responses=["answer"])
    answer = _rag(populated_store, client).ask(
        "operating income?", k=5, where=build_filter(ticker="WMT", fiscal_year=2024)
    )
    assert len(answer.sources) == 1
    assert answer.sources[0].chunk.doc_id == "WMT-10K-2024"


def test_citations_are_parsed_from_the_answer():
    answer = Answer(question="q", text="Revenue rose [1]. Margin fell [2, 3]. Noise [x].")
    assert answer.cited_indices == {1, 2, 3}


def test_no_citations_parses_to_empty():
    assert Answer(question="q", text="No citation here.").cited_indices == set()


def test_user_message_survives_having_no_excerpts():
    message = build_user_message("what happened?", [])
    assert "No excerpts" in message
    assert "what happened?" in message


def test_sources_are_ranked_best_first(populated_store: ChunkStore):
    client = FakeLLMClient(responses=["answer"])
    answer = _rag(populated_store, client).ask("operating income?", k=3)
    scores = [s.score for s in answer.sources]
    assert scores == sorted(scores, reverse=True)
