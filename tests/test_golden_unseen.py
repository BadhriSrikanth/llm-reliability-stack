"""The unseen set, q056 to q100: the rules it was written to, checked against the filings.

The loop's retry rules were designed on the first questions' failures, so these are its
first test on questions it has never seen. They were written and committed before anything
was measured on them, to rules fixed beforehand. These tests hold the questions to the rules.
"""

from __future__ import annotations

import json
import re
from collections import Counter

import pytest

from llm_reliability.config import load_settings
from llm_reliability.evals.golden import distinct_questions, load_questions
from llm_reliability.evals.matching import ROUGH_TOLERANCE, parse_golden_figure
from llm_reliability.rag.retry import question_type

DATA = load_settings().data_path
TEXT = load_settings().corpus_path / "text"
# A consolidated balance sheet row: one label, this year end, the year end before it.
SHEET_ROW = re.compile(r"\| (?P<label>[^|]+) \| (?P<now>[\d,]+) \| (?P<before>[\d,]+) \|")
USABLE_FILINGS = {"WMT-10K-2026", "TGT-10K-2026", "KR-10K-2026"}


def _number(question) -> int:
    return int(question.id[1:])


@pytest.fixture(scope="module")
def every():
    return distinct_questions(load_questions(DATA / "golden" / "questions.jsonl"))


@pytest.fixture(scope="module")
def unseen(every):
    return [q for q in every if _number(q) >= 56]


def _rows(question, group: str, doc_id: str) -> list[tuple[float, float]]:
    """(figure, the year before's) from each balance-sheet row labelled for a group."""
    text = (TEXT / f"{doc_id}.txt").read_text(encoding="utf-8")
    rows = []
    for span in question.alternatives(group):
        if span.doc_id == doc_id and (m := SHEET_ROW.fullmatch(text[span.start : span.end])):
            if m["now"] == span.contains:
                rows.append((parse_golden_figure(m["now"]), parse_golden_figure(m["before"])))
    return rows


def _newest_filing(question, group: str) -> str:
    return max(s.doc_id for s in question.alternatives(group))


def test_there_are_45_in_the_agreed_mix(unseen):
    assert [_number(q) for q in unseen] == list(range(56, 101))
    mix = Counter(q.category for q in unseen)
    assert mix == {"lookup": 18, "cross_year": 16, "cross_company": 11}


def test_each_asks_for_a_january_2026_figure_from_a_usable_filing(unseen):
    for q in unseen:
        assert USABLE_FILINGS & set(q.doc_ids), q.id
        assert not any(d.startswith("COST") for d in q.doc_ids), q.id


def test_no_january_2026_figure_passes_if_last_years_is_quoted(unseen):
    for q in unseen:
        groups = [g for g in q.groups if not g.endswith("_2024")]
        for group in groups:
            rows = _rows(q, group, _newest_filing(q, group))
            assert rows, f"{q.id}/{group}: no balance-sheet row labelled"
            for now, before in rows:
                assert abs(now - before) / before > 0.05, f"{q.id}/{group}: {now} vs {before}"


def test_no_early_2024_figure_passes_if_the_next_years_is_quoted(unseen):
    for q in unseen:
        for group in (g for g in q.groups if g.endswith("_2024")):
            company = q.alternatives(group)[0].doc_id.split("-")[0]
            text = (TEXT / f"{company}-10K-2025.txt").read_text(encoding="utf-8")
            later = [
                parse_golden_figure(m["now"])
                for s in q.alternatives(group)
                if s.doc_id == f"{company}-10K-2025"
                and (m := SHEET_ROW.fullmatch(text[s.start : s.end]))
                and m["before"] == s.contains
            ]
            figure = parse_golden_figure(q.alternatives(group)[0].contains)
            assert later, f"{q.id}/{group}: no 2025 balance-sheet row labelled"
            for value in later:
                assert abs(value - figure) / figure > ROUGH_TOLERANCE, f"{q.id}: {value}"


def test_no_figure_is_asked_for_more_than_twice(every, unseen):
    """Otherwise 45 questions could be 20 facts asked over and over."""
    verdicts = json.loads((DATA / "evals" / "contamination-claude-opus-5.json").read_text("utf-8"))
    known = {v["id"] for v in verdicts["verdicts"] if v["verdict"] == "contaminated"}

    def figures(q):
        return {
            (_newest_filing(q, g), q.alternatives(g)[0].contains)
            for g in q.groups
            if _newest_filing(q, g) in USABLE_FILINGS and not g.endswith("_2024")
        }

    uses = Counter(f for q in every if q.answerable and q.id not in known for f in figures(q))
    for q in unseen:
        for figure in figures(q):
            assert uses[figure] <= 2, f"{q.id}: {figure} used {uses[figure]} times"


def test_the_expected_answer_states_the_labelled_figures(unseen):
    for q in unseen:
        for group in q.groups:
            assert f"${q.alternatives(group)[0].contains} million" in q.expected_answer, q.id


def test_the_loop_reads_each_question_as_its_own_type(unseen):
    # The wording is the loop's own, which the README states as a limit: these do not
    # show how it handles a question phrased some other way.
    for q in unseen:
        assert question_type(q.question) == q.category, q.id
