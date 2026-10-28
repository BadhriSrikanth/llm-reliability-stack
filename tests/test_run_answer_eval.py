"""The answer-eval runner, offline: fake client, stub embedder, temp store.

What has to be right before any money is spent: every run is a separate call, the
excerpts are saved with their text, router abstentions are marked as such, the cost
cap stops the run, and a saved file reads back into exactly what was graded.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import date
from pathlib import Path

import pytest

from llm_reliability.evals.answer_grading import summarize
from llm_reliability.evals.golden import GoldenQuestion, Span
from llm_reliability.evals.run_answer_eval import (
    SavedAnswer,
    answers_path,
    collect,
    format_review,
    format_summary,
    grade_all,
    select_questions,
)
from llm_reliability.llm import FakeLLMClient
from llm_reliability.rag.documents import Chunk, make_chunk_id
from llm_reliability.rag.pipeline import BaselineRAG
from llm_reliability.rag.prompts import ABSTAIN_PHRASE
from llm_reliability.rag.retrieval import Retriever
from llm_reliability.rag.routing import Filing
from llm_reliability.rag.stack import build_retriever
from llm_reliability.rag.store import ChunkStore, SearchResult

FILINGS = [
    Filing("KR-10K-2026", "KR", "The Kroger Co.", 2026, date(2026, 1, 31)),
    Filing("TGT-10K-2026", "TGT", "TARGET CORP", 2026, date(2026, 1, 31)),
]

LOOKUP = GoldenQuestion(
    id="q001",
    question="What were Kroger's total current assets as of January 31, 2026?",
    category="lookup",
    answerable=True,
    expected_answer="$14,505 million",
    spans=(Span("KR-10K-2026", 0, 60, "14,505", "kr_current_assets"),),
)
WRONG_YEAR = GoldenQuestion(
    id="q036",
    question="What were Kroger's total assets as of February 1, 2020?",
    category="unanswerable",
    answerable=False,
)
CONTAMINATED = GoldenQuestion(
    id="q002",
    question="What were Walmart's net sales?",
    category="lookup",
    answerable=True,
    expected_answer="$1 million",
    spans=(Span("WMT-10K-2026", 0, 10, "1", "wmt"),),
)


class StubEmbedder:
    dimension = 4

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0, 0.0]


class KeepOrder:
    def rerank(self, question: str, results: list[SearchResult], k: int) -> list[SearchResult]:
        return results[:k]


def _chunk(doc_id: str, start: int, text: str) -> Chunk:
    return Chunk(
        chunk_id=make_chunk_id(doc_id, text, start),
        doc_id=doc_id,
        text=f"{doc_id}\n\n{text}",
        source_text=text,
        char_start=start,
        char_end=start + len(text),
        chunk_index=0,
        metadata={"ticker": doc_id.split("-")[0], "fiscal_year": 2026},
    )


@pytest.fixture
def rag_and_client(tmp_path: Path) -> tuple[BaselineRAG, FakeLLMClient]:
    store = ChunkStore(tmp_path / "chroma", collection_name="test")
    store.add(
        [
            _chunk("KR-10K-2026", 0, "Total current assets 14,505"),
            _chunk("KR-10K-2026", 5000, "Store count 2,700"),
        ],
        [[1.0, 0.0, 0.0, 0.0], [0.6, 0.8, 0.0, 0.0]],
    )
    client = FakeLLMClient()
    retriever = build_retriever(Retriever(StubEmbedder(), store), FILINGS, reranker=KeepOrder())
    # A priced model id, so the fake client reports a non-zero cost for the cap to see.
    return BaselineRAG(retriever, client, model="claude-opus-5"), client


def test_every_run_is_its_own_model_call(rag_and_client):
    rag, client = rag_and_client
    client.queue("a [1]", "b [1]", "c [1]")
    out = collect(rag, [LOOKUP], runs=3, echo=lambda _: None)

    assert client.call_count == 3
    assert [a.run for a in out.answers] == [1, 2, 3]
    assert [a.text for a in out.answers] == ["a [1]", "b [1]", "c [1]"]


def test_excerpts_are_saved_with_text_and_citations(rag_and_client):
    rag, client = rag_and_client
    client.queue("Total current assets were $14,505 million [1].")
    saved = collect(rag, [LOOKUP], runs=1, k=2, echo=lambda _: None).answers[0]

    assert len(saved.excerpts) == 2
    first, second = saved.excerpts
    assert first.source_text == "Total current assets 14,505"
    assert (first.doc_id, first.char_start, first.char_end) == ("KR-10K-2026", 0, 27)
    assert first.cited and not second.cited
    assert saved.model_called
    assert saved.stop_reason == "end_turn"


def test_an_empty_route_is_saved_as_no_model_call(rag_and_client):
    rag, client = rag_and_client
    saved = collect(rag, [WRONG_YEAR], runs=1, echo=lambda _: None).answers[0]

    assert client.call_count == 0
    assert not saved.model_called
    assert saved.cost_usd == 0.0
    assert ABSTAIN_PHRASE in saved.text
    assert grade_all([WRONG_YEAR], [saved])[0].outcome == "abstained_router"


def test_the_cost_cap_stops_the_run_and_keeps_what_was_collected(rag_and_client):
    rag, _ = rag_and_client
    out = collect(rag, [LOOKUP], runs=5, max_cost=0.0, echo=lambda _: None)

    assert len(out.answers) == 1
    assert out.aborted and "cap" in out.aborted


def test_runs_must_be_positive(rag_and_client):
    rag, _ = rag_and_client
    with pytest.raises(ValueError):
        collect(rag, [LOOKUP], runs=0, echo=lambda _: None)


def test_a_saved_answer_reads_back_exactly(rag_and_client):
    rag, client = rag_and_client
    client.queue("Total current assets were $14,505 million [1].")
    saved = collect(rag, [LOOKUP], runs=1, echo=lambda _: None).answers[0]

    restored = SavedAnswer.from_dict(json.loads(json.dumps(asdict(saved))))
    assert restored == saved
    assert grade_all([LOOKUP], [restored]) == grade_all([LOOKUP], [saved])


def test_graded_end_to_end_through_the_real_stack(rag_and_client):
    rag, client = rag_and_client
    client.queue("Total current assets were $14,505 million [1].")
    answers = collect(rag, [LOOKUP, WRONG_YEAR], runs=1, echo=lambda _: None).answers
    grades = grade_all([LOOKUP, WRONG_YEAR], answers)

    assert [g.outcome for g in grades] == ["correct", "abstained_router"]
    assert grades[0].evidence == "all"
    text = format_summary(summarize(grades))
    assert "router declined 1" in text
    assert "100.0%" in text


def test_selection_drops_contaminated_questions():
    selected = select_questions([LOOKUP, CONTAMINATED, WRONG_YEAR], excluded={"q002"})
    assert [q.id for q in selected] == ["q001", "q036"]


def test_a_pilot_cannot_ask_for_an_excluded_or_unknown_question():
    questions = [LOOKUP, CONTAMINATED]
    with pytest.raises(ValueError, match="contaminated"):
        select_questions(questions, excluded={"q002"}, only=["q002"])
    with pytest.raises(ValueError, match="unknown"):
        select_questions(questions, excluded=set(), only=["q999"])
    assert [q.id for q in select_questions(questions, set(), only=["q001"])] == ["q001"]


def test_selection_drops_duplicates_and_a_pilot_cannot_ask_for_one():
    duplicate = GoldenQuestion(
        id="q046",
        question=LOOKUP.question,
        category="lookup",
        answerable=True,
        expected_answer=LOOKUP.expected_answer,
        spans=LOOKUP.spans,
        duplicate_of="q001",
    )
    assert [q.id for q in select_questions([LOOKUP, duplicate], excluded=set())] == ["q001"]
    with pytest.raises(ValueError, match="duplicates"):
        select_questions([LOOKUP, duplicate], excluded=set(), only=["q046"])


def test_a_pilot_never_writes_over_the_real_results(tmp_path: Path):
    assert answers_path(tmp_path, "m", pilot=True) != answers_path(tmp_path, "m")


def test_review_listing_includes_answered_unanswerables_with_their_text():
    saved = SavedAnswer(
        question_id="q036",
        run=2,
        text="Kroger's total assets were $48,000 million.",
        stop_reason="end_turn",
        model_called=True,
        model="m",
        input_tokens=1,
        output_tokens=1,
        cost_usd=0.0,
        retrieval_s=0.0,
        generation_s=0.0,
    )
    listing = format_review(grade_all([WRONG_YEAR], [saved]), [saved])
    assert "q036 run 2 -> answered" in listing
    assert "$48,000 million" in listing
