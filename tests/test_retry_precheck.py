"""The retry pre-check's pure parts: what a retry would search for, and how a
recovered figure is recognised in excerpt text."""

from __future__ import annotations

import pytest

from llm_reliability.evals.answer_grading import Excerpt, figure_pattern, text_coverage
from llm_reliability.evals.golden import GoldenQuestion, Span
from llm_reliability.evals.retry_precheck import decompose, missing_statement, retry_excerpts
from llm_reliability.rag.documents import Chunk, make_chunk_id
from llm_reliability.rag.prompts import ABSTAIN_PHRASE
from llm_reliability.rag.store import SearchResult


def _result(doc_id: str, index: int) -> SearchResult:
    text = f"{doc_id} passage {index}"
    chunk = Chunk(
        chunk_id=make_chunk_id(doc_id, text, index),
        doc_id=doc_id,
        text=text,
        source_text=text,
        char_start=index,
        char_end=index + len(text),
        chunk_index=index,
        metadata={},
    )
    return SearchResult(chunk=chunk, score=1.0, rank=index)


# --- what a retry searches for -------------------------------------------------------


def test_missing_statement_keeps_what_is_missing_and_drops_the_decline_phrase():
    answer = (
        f"{ABSTAIN_PHRASE}. The excerpts cover the audit report. "
        "Target's consolidated statement of financial position would be needed."
    )
    statement = missing_statement(answer)
    assert ABSTAIN_PHRASE not in statement
    assert "statement of financial position would be needed" in statement
    assert "audit report" not in statement


def test_missing_statement_reads_a_caveat_on_a_wrong_answer():
    answer = (
        "Receivables rose to $4.9 billion [2]. Note: these figures cover receivables from "
        "customers specifically, not total receivables."
    )
    assert "not total receivables" in missing_statement(answer)


def test_change_questions_split_into_one_query_per_date():
    q = "How did Walmart's inventories change between January 31, 2024 and January 31, 2026?"
    assert decompose(q) == [
        "Walmart's inventories as of January 31, 2024",
        "Walmart's inventories as of January 31, 2026",
    ]


def test_comparisons_split_into_one_query_per_company_without_the_comparative():
    q = "Which company held more cash at its January 2026 year end, Target or Kroger?"
    assert decompose(q) == [
        "Target held cash at its January 2026 year end",
        "Kroger held cash at its January 2026 year end",
    ]


def test_a_single_figure_question_does_not_decompose():
    assert decompose("What was Walmart's cost of sales for the year ended January 31, 2026?") == []


def test_retry_takes_new_excerpts_round_robin_within_the_budget():
    a = [_result("A", i) for i in range(4)]
    b = [_result("B", i) for i in range(4)]
    taken = retry_excerpts([a, b], seen={a[0].chunk.chunk_id}, budget=3)
    # A0 was already in the first pass; the rest alternate between the sub-queries.
    assert [r.chunk.doc_id for r in taken] == ["B", "A", "B"]
    assert a[0] not in taken


# --- recognising a recovered figure --------------------------------------------------


@pytest.mark.parametrize(
    ("target", "text", "found"),
    [
        (11172.0, "Receivables, net | 11,172 | 9,975", True),
        (1890.0, "operating profit was $1.9 billion", True),
        (11172.0, "total receivables of $11.17 billion", True),
        # The left guard: the figure inside a longer number is not the figure.
        (1172.0, "Receivables, net | 11,172", False),
        (1890.0, "operating profit was $11.9 billion", False),
        (9000.0, "receivables of $4.9 billion", False),
    ],
)
def test_figure_pattern(target: float, text: str, found: bool):
    assert bool(figure_pattern(target).search(text)) is found


def test_text_coverage_needs_the_figure_from_the_right_company():
    question = GoldenQuestion(
        id="q051",
        question="Which company held more cash, Target or Kroger?",
        category="cross_company",
        answerable=True,
        expected_answer="Target, at $5,488 million versus Kroger's $3,334 million",
        spans=(
            Span("TGT-10K-2026", 0, 10, "5,488", "tgt_cash"),
            Span("KR-10K-2026", 0, 10, "3,334", "kr_cash"),
        ),
    )
    # Kroger's figure in a Kroger excerpt counts; the same digits in Walmart's do not.
    excerpts = (
        Excerpt("KR-10K-2026", 900, 1000, "Cash and temporary cash investments | 3,334"),
        Excerpt("WMT-10K-2026", 900, 1000, "Other | 5,488"),
    )
    assert text_coverage(question, excerpts) == [False, True]
