"""Duplicate questions: marked, validated, and never scored.

A repeated question counts once twice in every metric. q046 repeated q024 word for word
and sat in the usable set through the whole Phase 2b baseline before the Phase 3
pre-check exposed it. Needs only the committed question file, so it runs everywhere.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from llm_reliability.config import load_settings
from llm_reliability.evals.golden import distinct_questions, load_questions

QUESTIONS_PATH = load_settings().data_path / "golden" / "questions.jsonl"


def _write(tmp_path: Path, *records: dict) -> Path:
    path = tmp_path / "questions.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    return path


def _q(qid: str, question: str = "Q?", **extra: str) -> dict:
    base = {"id": qid, "question": question, "category": "unanswerable", "answerable": False}
    return base | extra


# --- the real set --------------------------------------------------------------------


def test_no_two_counted_questions_ask_the_same_thing():
    seen: dict[str, str] = {}
    for question in distinct_questions(load_questions(QUESTIONS_PATH)):
        text = " ".join(question.question.lower().split())
        assert text not in seen, f"{question.id} repeats {seen[text]}"
        seen[text] = question.id


def test_q046_is_marked_as_a_duplicate_of_q024():
    by_id = {q.id: q for q in load_questions(QUESTIONS_PATH)}
    assert by_id["q046"].duplicate_of == "q024"
    assert by_id["q046"].question == by_id["q024"].question


# --- the loader ----------------------------------------------------------------------


def test_duplicates_are_left_out_of_distinct_questions(tmp_path: Path):
    path = _write(tmp_path, _q("q1", "Same?"), _q("q2", "Same?", duplicate_of="q1"))
    assert [q.id for q in distinct_questions(load_questions(path))] == ["q1"]


@pytest.mark.parametrize(
    ("records", "message"),
    [
        ([_q("q1", duplicate_of="q1")], "itself"),
        ([_q("q1"), _q("q2", duplicate_of="q9")], "unknown"),
        (
            [_q("q1"), _q("q2", duplicate_of="q1"), _q("q3", duplicate_of="q2")],
            "itself a duplicate",
        ),
    ],
)
def test_bad_duplicate_references_are_refused(tmp_path: Path, records: list, message: str):
    with pytest.raises(ValueError, match=message):
        load_questions(_write(tmp_path, *records))
