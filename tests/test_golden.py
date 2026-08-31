"""Verifies the golden set against the corpus it claims to describe.

A wrong offset does not crash anything - it quietly records a retrieval miss for a
question that was mislabelled, and the metric then looks like a retrieval problem.
These tests make a labelling error fail here instead.
"""

from __future__ import annotations

import re

import pytest

from llm_reliability.config import load_settings
from llm_reliability.evals.golden import CATEGORIES, load_questions

# A monetary figure as filings write it, e.g. "535,395" or "24.1%".
FIGURE = re.compile(r"\$?[\d,]+(\.\d+)?%?")

SETTINGS = load_settings()
QUESTIONS_PATH = SETTINGS.data_path / "golden" / "questions.jsonl"
TEXT_DIR = SETTINGS.corpus_path / "text"

pytestmark = pytest.mark.skipif(
    not QUESTIONS_PATH.exists() or not TEXT_DIR.exists(),
    reason="golden set or extracted corpus not present",
)


@pytest.fixture(scope="module")
def questions():
    return load_questions(QUESTIONS_PATH)


def test_the_file_loads(questions):
    assert questions


def test_ids_are_unique(questions):
    ids = [q.id for q in questions]
    assert len(ids) == len(set(ids))


def test_every_span_points_at_a_document_that_exists(questions):
    for question in questions:
        for span in question.spans:
            assert (TEXT_DIR / f"{span.doc_id}.txt").exists(), f"{question.id}: {span.doc_id}"


def test_every_span_contains_what_it_claims(questions):
    # The real guard. Reads the labelled range back out of the source document.
    for question in questions:
        for span in question.spans:
            document = (TEXT_DIR / f"{span.doc_id}.txt").read_text(encoding="utf-8")
            assert span.end <= len(document), f"{question.id}: span runs past end of document"
            excerpt = document[span.start : span.end]
            assert span.contains in excerpt, (
                f"{question.id}: expected {span.contains!r} in {span.doc_id}"
                f"[{span.start}:{span.end}], got {excerpt[:200]!r}"
            )


def test_spans_stay_tight(questions):
    # A wide span inflates recall: almost any nearby chunk overlaps it and scores a
    # hit for retrieval that did not really work.
    for question in questions:
        for span in question.spans:
            assert span.end - span.start <= 800, f"{question.id}: span is too wide to be evidence"


def test_categories_are_known(questions):
    assert {q.category for q in questions} <= set(CATEGORIES)


def test_unanswerable_questions_carry_no_spans(questions):
    for question in questions:
        if not question.answerable:
            assert question.spans == ()


def test_the_multi_document_cases_really_are_multi_document(questions):
    # If these collapse to one document the cross-company category measures nothing.
    assert {q.id for q in questions if q.is_multi_doc} >= {"q004", "q005", "q007", "q008"}


def test_every_span_names_an_evidence_group(questions):
    for question in questions:
        for span in question.spans:
            assert span.group, f"{question.id}: ungrouped span in {span.doc_id}"


def test_alternatives_are_collapsed_into_one_requirement(questions):
    # q008 is labelled in nine places but asks for two things: Kroger's sales and
    # Target's. If groups were ignored, recall_all would demand all nine and the
    # question would look far harder than it is.
    q008 = next(q for q in questions if q.id == "q008")
    assert len(q008.spans) == 9
    assert q008.groups == ["kroger_sales", "target_sales"]
    assert len(q008.alternatives("kroger_sales")) == 5


def test_alternatives_within_a_group_agree_on_the_figure(questions):
    # Alternatives are one fact restated elsewhere, so they may be located by
    # different strings - a table cell in one place, prose in another. What they
    # must not do is name two different *figures*: grouping 77,736 with 77,828
    # would quietly merge two requirements into one and make the question easier.
    for question in questions:
        for group in question.groups:
            figures = {
                s.contains for s in question.alternatives(group) if FIGURE.fullmatch(s.contains)
            }
            assert len(figures) <= 1, f"{question.id}/{group}: disagreeing figures {figures}"


def test_comparison_questions_need_evidence_from_two_groups(questions):
    for question in questions:
        if question.category == "cross_company":
            assert len(question.groups) == 2, f"{question.id}: a comparison needs both sides"
