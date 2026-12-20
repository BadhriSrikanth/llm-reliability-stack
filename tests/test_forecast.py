"""The forecast made from search alone, before the unseen questions are paid for."""

from __future__ import annotations

import json

import pytest

from llm_reliability.config import load_settings
from llm_reliability.evals.forecast import FILE, Forecast, check_against, summarize
from llm_reliability.evals.golden import is_unseen

EVALS = load_settings().data_path / "evals"


def _f(expect: str, question_id: str = "q001") -> Forecast:
    return Forecast(question_id, "lookup", expect, "deeper", [True], [True], "all")


@pytest.mark.parametrize(
    ("expect", "grades", "right"),
    [
        ("right first time", ("correct", "correct"), True),
        ("fixed by the loop", ("abstained", "correct"), True),
        ("fixed by the loop", ("wrong", "correct"), True),
        ("not answered", ("abstained", "abstained"), True),
        ("not answered", ("abstained", "wrong"), True),
        ("right first time", ("correct", "abstained"), False),
        ("fixed by the loop", ("abstained", "abstained"), False),
        ("not answered", ("abstained", "correct"), False),
    ],
)
def test_a_forecast_is_judged_on_both_answers(expect, grades, right):
    result = check_against([_f(expect)], {"q001": [grades]})
    assert (result["as_forecast"], len(result["not_as_forecast"])) == ((1, 0) if right else (0, 1))


def test_summary_counts_each_question_once():
    s = summarize([_f("right first time"), _f("fixed by the loop", "q002"), _f("not answered")])
    assert (s["questions"], s["right_first_time"], s["fixed_by_the_loop"], s["not_answered"]) == (
        3,
        1,
        1,
        1,
    )


def test_the_committed_forecast_covers_the_unseen_set_and_adds_up():
    saved = json.loads((EVALS / FILE).read_text(encoding="utf-8"))
    unseen = [q for q in saved["questions"] if is_unseen(q["question_id"])]
    assert len(unseen) == saved["unseen"]["questions"] == 45
    for expect in ("right first time", "fixed by the loop", "not answered"):
        counted = sum(q["expect"] == expect for q in unseen)
        assert counted == saved["unseen"][expect.replace(" ", "_")]


def test_the_method_was_right_on_every_answer_already_known():
    # What makes the forecast worth recording. It was not tuned to this: the rule is
    # "are the figures in the excerpts", taken from the Phase 2b finding.
    check = json.loads((EVALS / FILE).read_text(encoding="utf-8"))["check"]
    assert (check["as_forecast"], check["calls"]) == (87, 87)
