"""The loop runner, offline: rebuilding saved answers, re-using paid verdicts, and the
paired grading that decides whether the critic helped.

The test that matters most for an honest delta: a baseline hand-read must not be laid
over an answer the retry changed. q051's "confirmed decline" on a retry that now
answers correctly would erase exactly the improvement being measured.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import date
from pathlib import Path

import pytest

from llm_reliability.evals.golden import GoldenQuestion, Span
from llm_reliability.evals.run_answer_eval import SavedAnswer
from llm_reliability.evals.run_loop_eval import (
    answer_from_saved,
    carried_overrides,
    check_loop_overrides,
    excerpt_ids,
    for_questions,
    grade_loop,
    needs_paid_critic,
    paired,
    run_loop,
    verdict_from_dict,
)
from llm_reliability.evaluator import Evaluator, Policy, Verdict
from llm_reliability.llm import FakeLLMClient
from llm_reliability.rag.documents import Chunk, make_chunk_id
from llm_reliability.rag.loop import CriticLoop
from llm_reliability.rag.pipeline import BaselineRAG
from llm_reliability.rag.prompts import ABSTAIN_PHRASE
from llm_reliability.rag.retrieval import Retriever
from llm_reliability.rag.routing import Filing
from llm_reliability.rag.stack import build_retriever
from llm_reliability.rag.store import ChunkStore, SearchResult

FILINGS = [Filing("KR-10K-2026", "KR", "The Kroger Co.", 2026, date(2026, 1, 31))]
LOOKUP = GoldenQuestion(
    id="q001",
    question="What were Kroger's total current assets as of January 31, 2026?",
    category="lookup",
    answerable=True,
    expected_answer="$14,505 million",
    spans=(Span("KR-10K-2026", 0, 30, "14,505", "kr_current_assets"),),
)
DECLINE = f"{ABSTAIN_PHRASE}. The excerpts do not show total current assets."
SUFFICIENT = Verdict(Policy.SUFFICIENCY, "model", sufficient=True, cost_usd=0.002)


class StubEmbedder:
    dimension = 4

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0, 0.0]


class KeepOrder:
    def rerank(self, question: str, results: list[SearchResult], k: int) -> list[SearchResult]:
        return results[:k]


def _chunk(index: int) -> Chunk:
    text = f"Kroger passage {index}" if index else "Total current assets 14,505"
    return Chunk(
        chunk_id=make_chunk_id("KR-10K-2026", text, index * 100),
        doc_id="KR-10K-2026",
        text=f"KROGER (KR) - 10-K\n\n{text}",
        source_text=text,
        char_start=index * 100,
        char_end=index * 100 + len(text),
        chunk_index=index,
        metadata={"ticker": "KR", "fiscal_year": 2026},
    )


@pytest.fixture
def world(tmp_path: Path):
    store = ChunkStore(tmp_path / "chroma", collection_name="test")
    chunks = [_chunk(i) for i in range(8)]
    store.add(chunks, [[1.0, 0.05 * i, 0.0, 0.0] for i in range(8)])
    answering, critic = FakeLLMClient(), FakeLLMClient()
    retriever = build_retriever(Retriever(StubEmbedder(), store), FILINGS, reranker=KeepOrder())
    rag = BaselineRAG(retriever, answering, model="claude-opus-5")
    loop = CriticLoop(rag, Evaluator(critic, model="claude-haiku-4-5"))
    return loop, rag, store, answering, critic


def _saved_first(rag: BaselineRAG, store: ChunkStore, text: str, run: int = 1):
    """A first answer as the baseline file would hold it, and rebuilt as the runner does."""
    rag._client.queue(text)
    live = rag.ask(LOOKUP.question)
    saved = SavedAnswer.from_answer(LOOKUP.id, run, live)
    restored = SavedAnswer.from_dict(json.loads(json.dumps(asdict(saved))))
    first = answer_from_saved(LOOKUP.question, restored, store.get(excerpt_ids(restored.excerpts)))
    return restored, first


# --- rebuilding saved state ----------------------------------------------------------


def test_a_saved_answer_rebuilds_with_the_exact_stored_excerpts(world):
    _, rag, store, _, _ = world
    saved, first = _saved_first(rag, store, "Total current assets were $14,505 million [1].")
    assert first.text == saved.text
    assert [r.chunk.text for r in first.sources][0].startswith("KROGER (KR) - 10-K")
    assert first.model_called and first.stop_reason == "end_turn"


def test_a_saved_answer_whose_excerpts_are_gone_is_refused(world):
    _, rag, store, _, _ = world
    saved, _ = _saved_first(rag, store, "x [1]")
    with pytest.raises(ValueError, match="not stored"):
        answer_from_saved(LOOKUP.question, saved, {})


def test_a_saved_verdict_reads_back_exactly():
    verdict = Verdict(Policy.SUFFICIENCY, "model", sufficient=False, missing="m", cost_usd=0.002)
    assert verdict_from_dict(json.loads(json.dumps(asdict(verdict)))) == verdict


def test_only_an_unjudged_non_decline_needs_a_paid_critic(world):
    _, rag, store, _, _ = world
    answered, _ = _saved_first(rag, store, "$14,505 million [1].")
    declined, _ = _saved_first(rag, store, DECLINE)
    assert needs_paid_critic(answered, None)
    assert not needs_paid_critic(answered, SUFFICIENT)
    assert not needs_paid_critic(declined, None)


# --- running -------------------------------------------------------------------------


def test_a_paid_verdict_routes_for_free_and_a_decline_retries(world):
    loop, rag, store, answering, critic = world
    kept, kept_first = _saved_first(rag, store, "$14,505 million [1].", run=1)
    declined, declined_first = _saved_first(rag, store, DECLINE, run=2)
    answering.calls.clear()
    answering.queue("Total current assets were $14,505 million [1].")

    out = run_loop(
        loop,
        [
            (LOOKUP.question, kept, kept_first, SUFFICIENT),
            (LOOKUP.question, declined, declined_first, None),
        ],
        echo=lambda _: None,
    )
    first, second = out.records
    assert (first.path, first.critic_reused, first.added_cost_usd) == ("sufficient", True, 0.0)
    assert (second.path, second.critic_tier, second.strategy) == ("retried", "rule", "deeper")
    assert second.added_cost_usd > 0
    assert (answering.call_count, critic.call_count) == (1, 0)


def test_an_unjudged_answer_stops_the_run_rather_than_spend(world):
    loop, rag, store, _, _ = world
    saved, first = _saved_first(rag, store, "$14,505 million [1].")
    with pytest.raises(ValueError, match="unpriced"):
        run_loop(loop, [(LOOKUP.question, saved, first, None)], echo=lambda _: None)


def test_the_cost_cap_stops_the_run(world):
    loop, rag, store, _, _ = world
    cases = [(LOOKUP.question, *_saved_first(rag, store, DECLINE, run=r), None) for r in (1, 2)]
    out = run_loop(loop, cases, max_cost=0.0, echo=lambda _: None)
    assert len(out.records) == 1 and out.aborted


# --- grading, paired -----------------------------------------------------------------


def test_baseline_overrides_carry_over_only_to_unchanged_runs():
    overrides = [
        {"question_id": "q051", "runs": [1, 2, 3], "outcome": "abstained", "reason": "r"},
        {"question_id": "q014", "runs": [1], "outcome": "correct", "reason": "r"},
    ]
    kept = carried_overrides(overrides, changed={("q051", 1), ("q014", 1)})
    assert kept == [{"question_id": "q051", "runs": [2, 3], "outcome": "abstained", "reason": "r"}]


def test_a_loop_override_must_target_a_retried_run():
    entry = {"question_id": "q051", "runs": [2], "outcome": "correct", "reason": "r"}
    check_loop_overrides([entry], changed={("q051", 2)})
    with pytest.raises(ValueError, match="not retried"):
        check_loop_overrides([entry], changed={("q051", 1)})


def test_a_pilot_keeps_only_its_own_questions_overrides():
    overrides = [{"question_id": "q001"}, {"question_id": "q014"}]
    assert for_questions(overrides, {"q001"}) == [{"question_id": "q001"}]


def test_a_retry_that_fixed_a_decline_is_not_overwritten_by_the_old_read(world):
    loop, rag, store, answering, _ = world
    saved, first = _saved_first(rag, store, DECLINE)
    answering.queue("Total current assets were $14,505 million [1].")
    records = run_loop(loop, [(LOOKUP.question, saved, first, None)], echo=lambda _: None).records

    old_read = [{"question_id": "q001", "runs": [1], "outcome": "abstained", "reason": "confirmed"}]
    grades = grade_loop([LOOKUP], records, old_read, [])
    assert grades[0].outcome == "correct"
    assert grades[0].override_reason is None


def test_paired_counts_flips_both_ways():
    from llm_reliability.evals.answer_grading import Grade

    before = {
        ("a", 1): "abstained",
        ("b", 1): "correct",
        ("c", 1): "correct",
        ("u", 1): "abstained_model",
    }
    after = [
        Grade("a", 1, "lookup", "correct"),
        Grade("b", 1, "lookup", "wrong"),
        Grade("c", 1, "lookup", "correct"),
        Grade("u", 1, "unanswerable", "answered"),
    ]
    result = paired(before, after)
    assert result["improved"] == ["a#1"]
    assert result["regressed"] == ["b#1", "u#1"]
    assert result["unanswerable_answered"] == ["u#1"]
    assert result["flips"] == {
        "abstained -> correct": 1,
        "abstained_model -> answered": 1,
        "correct -> wrong": 1,
    }
    assert result["unchanged"] == 1
