"""The Phase 3 critic loop, offline: scripted answering model, scripted critic, a temp
store, and the real retrieval stack with a stub reranker.

Each test pins one path through the graph. The ones that matter most guard money and
the delta: an undecided critic must not trigger a retry, a retry that finds nothing new
must not call the model, and there is never a second retry.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from llm_reliability.evaluator import Evaluator, Policy, Verdict
from llm_reliability.llm import FakeLLMClient
from llm_reliability.rag.documents import Chunk, make_chunk_id
from llm_reliability.rag.loop import CriticLoop
from llm_reliability.rag.pipeline import BaselineRAG
from llm_reliability.rag.prompts import ABSTAIN_PHRASE
from llm_reliability.rag.retrieval import Retriever
from llm_reliability.rag.retry import plan_retry, question_type
from llm_reliability.rag.routing import Filing
from llm_reliability.rag.stack import build_retriever
from llm_reliability.rag.store import ChunkStore, SearchResult

FILINGS = [
    Filing("KR-10K-2024", "KR", "The Kroger Co.", 2024, date(2024, 2, 3)),
    Filing("KR-10K-2026", "KR", "The Kroger Co.", 2026, date(2026, 1, 31)),
]
LOOKUP = "What were Kroger's total current assets as of January 31, 2026?"
CROSS_YEAR = "How did Kroger's total assets change between February 3, 2024 and January 31, 2026?"
WRONG_YEAR = "What were Kroger's total assets as of February 1, 2020?"

SUFFICIENT = '{"asked": "a", "used": "u", "verdict": "sufficient", "missing": ""}'
INSUFFICIENT = '{"asked": "a", "used": "u", "verdict": "insufficient", "missing": "the total"}'
DECLINE = f"{ABSTAIN_PHRASE}. The excerpts do not show total current assets."


class StubEmbedder:
    dimension = 4

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0, 0.0]


class KeepOrder:
    def rerank(self, question: str, results: list[SearchResult], k: int) -> list[SearchResult]:
        return results[:k]


def _chunk(doc_id: str, index: int) -> Chunk:
    text = f"{doc_id} passage {index}"
    return Chunk(
        chunk_id=make_chunk_id(doc_id, text, index * 100),
        doc_id=doc_id,
        text=f"{doc_id} header\n\n{text}",
        source_text=text,
        char_start=index * 100,
        char_end=index * 100 + len(text),
        chunk_index=index,
        metadata={"ticker": "KR", "fiscal_year": int(doc_id[-4:])},
    )


def _store(tmp_path: Path, per_doc: int) -> ChunkStore:
    store = ChunkStore(tmp_path / "chroma", collection_name="test")
    chunks = [_chunk(d, i) for d in ("KR-10K-2024", "KR-10K-2026") for i in range(per_doc)]
    # Distinct directions, so ranks are stable: earlier index ranks higher.
    vectors = [[1.0, 0.05 * i, 0.0, 0.0] for i in range(per_doc)] * 2
    store.add(chunks, vectors)
    return store


def _loop(store: ChunkStore, answers: list[str], verdicts: list[str]):
    answering = FakeLLMClient(responses=answers)
    critic = FakeLLMClient(responses=verdicts)
    retriever = build_retriever(Retriever(StubEmbedder(), store), FILINGS, reranker=KeepOrder())
    rag = BaselineRAG(retriever, answering, model="claude-opus-5")
    return CriticLoop(rag, Evaluator(critic, model="claude-haiku-4-5")), answering, critic


# --- choosing the retry --------------------------------------------------------------


def test_the_retry_is_chosen_by_the_wording_of_the_question():
    assert question_type(CROSS_YEAR) == "cross_year"
    assert question_type("Which company held more cash, Target or Kroger?") == "cross_company"
    assert question_type(LOOKUP) == "lookup"
    assert plan_retry(CROSS_YEAR).strategy == "decompose"
    assert len(plan_retry(CROSS_YEAR).queries) == 2
    assert plan_retry(LOOKUP).strategy == "deeper"
    assert plan_retry("Which company held more cash, Target or Kroger?").strategy == "deeper"


# --- paths through the graph ---------------------------------------------------------


def test_sufficient_evidence_keeps_the_first_answer(tmp_path: Path):
    loop, answering, critic = _loop(_store(tmp_path, 8), ["first [1]"], [SUFFICIENT])
    result = loop.run(LOOKUP)

    assert result.path == "sufficient"
    assert result.final is result.first
    assert (answering.call_count, critic.call_count) == (1, 1)


def test_a_decline_retries_deeper_and_answers_from_both_passes(tmp_path: Path):
    loop, answering, critic = _loop(_store(tmp_path, 8), [DECLINE, "second [6]"], [])
    result = loop.run(LOOKUP)

    assert result.path == "retried"
    assert result.verdict.tier == "rule"
    assert critic.call_count == 0  # the rule tier decided; no model needed
    assert result.plan.strategy == "deeper"
    assert result.final.text == "second [6]"
    # First pass's five excerpts plus the three this filing has left (ranks 6-8).
    assert len(result.first.sources) == 5
    assert len(result.final.sources) == 8
    first_ids = {r.chunk.chunk_id for r in result.first.sources}
    assert not first_ids & {r.chunk.chunk_id for r in result.new_sources}
    # The second answer is asked with the baseline's prompt, all excerpts numbered.
    assert "[8]" in answering.calls[1].messages[0].content


def test_a_flagged_substitute_retries(tmp_path: Path):
    loop, answering, _ = _loop(_store(tmp_path, 8), ["substitute [1]", "fixed [7]"], [INSUFFICIENT])
    result = loop.run(LOOKUP)
    assert result.path == "retried"
    assert result.verdict.tier == "model"
    assert answering.call_count == 2


def test_cross_year_retries_with_one_query_per_date(tmp_path: Path):
    loop, _, _ = _loop(_store(tmp_path, 8), [DECLINE, "second"], [])
    result = loop.run(CROSS_YEAR)

    assert result.plan.strategy == "decompose"
    # Each sub-query routes to its own filing, so both years are represented.
    assert {r.chunk.doc_id for r in result.new_sources} == {"KR-10K-2024", "KR-10K-2026"}


def test_an_undecided_critic_keeps_the_first_answer(tmp_path: Path):
    loop, answering, _ = _loop(_store(tmp_path, 8), ["first [1]"], ["not json at all"])
    result = loop.run(LOOKUP)

    assert result.path == "undecided"
    assert result.final is result.first
    assert answering.call_count == 1


def test_a_retry_that_finds_nothing_new_does_not_call_the_model(tmp_path: Path):
    # Five chunks per filing: the first pass already has all of them.
    loop, answering, _ = _loop(_store(tmp_path, 5), [DECLINE], [])
    result = loop.run(LOOKUP)

    assert result.path == "retry_found_nothing"
    assert result.final is result.first
    assert answering.call_count == 1


def test_a_year_outside_the_corpus_costs_nothing(tmp_path: Path):
    loop, answering, critic = _loop(_store(tmp_path, 8), [], [])
    result = loop.run(WRONG_YEAR)

    assert not result.first.model_called
    assert result.path == "retry_found_nothing"
    assert (answering.call_count, critic.call_count) == (0, 0)


def test_there_is_never_a_second_retry(tmp_path: Path):
    # The retry's answer declines again; the loop still stops.
    loop, answering, critic = _loop(_store(tmp_path, 8), [DECLINE, DECLINE, "unused"], [])
    result = loop.run(LOOKUP)
    assert result.path == "retried"
    assert answering.call_count == 2
    assert critic.call_count == 0


# --- entering mid-graph --------------------------------------------------------------


def test_a_saved_first_answer_with_a_paid_verdict_skips_both_calls(tmp_path: Path):
    loop, answering, critic = _loop(_store(tmp_path, 8), [], [])
    first = loop._rag.ask(LOOKUP)  # the fake's canned reply stands in for a saved answer
    answering.calls.clear()
    verdict = Verdict(Policy.SUFFICIENCY, "model", sufficient=True)

    result = loop.run_from(LOOKUP, first, verdict)
    assert result.path == "sufficient"
    assert (answering.call_count, critic.call_count) == (0, 0)


@pytest.mark.parametrize(("sufficient", "path"), [(False, "retried"), (None, "undecided")])
def test_a_paid_verdict_routes_without_running_the_critic(tmp_path: Path, sufficient, path):
    loop, answering, critic = _loop(_store(tmp_path, 8), ["second"], [])
    first = loop._rag.ask(LOOKUP)
    answering.calls.clear()
    verdict = Verdict(
        Policy.SUFFICIENCY, "model", sufficient=sufficient, valid=sufficient is not None
    )

    result = loop.run_from(LOOKUP, first, verdict)
    assert result.path == path
    assert critic.call_count == 0


def test_a_saved_first_answer_without_a_verdict_is_checked(tmp_path: Path):
    loop, answering, critic = _loop(_store(tmp_path, 8), [], [SUFFICIENT])
    first = loop._rag.ask(LOOKUP)
    result = loop.run_from(LOOKUP, first)
    assert result.path == "sufficient"
    assert critic.call_count == 1
