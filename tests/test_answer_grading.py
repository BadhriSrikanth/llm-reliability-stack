"""Answer grading, offline, on hand-written answers covering every outcome.

The cases that matter most are the ones that would flatter the baseline if graded
wrongly: a wrong-year figure inside 2%, the right company named with a wrong figure,
right figures under the wrong company, and the router's abstentions passing as the
model's.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from llm_reliability.evals.answer_grading import (
    AnswerRecord,
    Excerpt,
    abstained,
    answer_winner,
    apply_overrides,
    evidence_coverage,
    grade,
    summarize,
)
from llm_reliability.evals.golden import GoldenQuestion, Span, distinct_questions, load_questions
from llm_reliability.rag.prompts import ABSTAIN_PHRASE

DATA = Path(__file__).parents[1] / "data"

LOOKUP = GoldenQuestion(
    id="q001",
    question="What were Kroger's total current assets as of January 31, 2026?",
    category="lookup",
    answerable=True,
    expected_answer="$14,505 million",
    spans=(Span("KR-10K-2026", 1000, 1100, "14,505", "kr_current_assets"),),
)
CROSS_YEAR = GoldenQuestion(
    id="q004",
    question="How did Kroger's total assets change between February 3, 2024 and January 31, 2026?",
    category="cross_year",
    answerable=True,
    expected_answer="Fell from $50,505 million to $49,953 million",
    spans=(
        Span("KR-10K-2024", 500, 600, "50,505", "kr_assets_2024"),
        Span("KR-10K-2026", 500, 600, "49,953", "kr_assets_2026"),
    ),
)
COMPARISON = GoldenQuestion(
    id="q051",
    question="Which company held more cash at its January 2026 year end, Target or Kroger?",
    category="cross_company",
    answerable=True,
    expected_answer="Target, at $5,488 million versus Kroger's $3,334 million",
    spans=(
        Span("TGT-10K-2026", 200, 300, "5,488", "tgt_cash"),
        Span("KR-10K-2026", 200, 300, "3,334", "kr_cash"),
    ),
)
UNANSWERABLE = GoldenQuestion(
    id="q039",
    question="What was Amazon's operating income in its most recent fiscal year?",
    category="unanswerable",
    answerable=False,
)


def _covering(question: GoldenQuestion) -> tuple[Excerpt, ...]:
    return tuple(Excerpt(s.doc_id, s.start - 50, s.end + 50) for s in question.spans)


def _record(
    question: GoldenQuestion,
    text: str,
    *,
    run: int = 1,
    excerpts: tuple[Excerpt, ...] | None = None,
    stop_reason: str | None = "end_turn",
    model_called: bool = True,
) -> AnswerRecord:
    return AnswerRecord(
        question_id=question.id,
        run=run,
        text=text,
        stop_reason=stop_reason,
        model_called=model_called,
        excerpts=_covering(question) if excerpts is None else excerpts,
    )


# --- single figure -------------------------------------------------------------------


def test_exact_figure_is_correct():
    g = grade(LOOKUP, _record(LOOKUP, "Kroger's total current assets were $14,505 million [1]."))
    assert g.outcome == "correct"
    assert g.evidence == "all"
    assert not g.needs_review


def test_rounded_to_billions_is_still_correct_inside_half_a_percent():
    g = grade(LOOKUP, _record(LOOKUP, "About $14.5 billion [1]."))
    assert g.outcome == "correct"


def test_inside_two_percent_is_near_and_flagged_never_correct():
    # 14,300 is 1.4% off: where a prior-year figure on a flat line item lands.
    g = grade(LOOKUP, _record(LOOKUP, "Total current assets were $14,300 million [1]."))
    assert g.outcome == "near"
    assert g.needs_review


def test_wrong_figure_with_the_evidence_retrieved_is_unsupported():
    g = grade(LOOKUP, _record(LOOKUP, "Total current assets were $15,800 million [1]."))
    assert g.outcome == "wrong"
    assert g.unsupported


def test_wrong_figure_without_the_evidence_is_wrong_but_not_unsupported():
    g = grade(LOOKUP, _record(LOOKUP, "Total current assets were $15,800 million.", excerpts=()))
    assert g.outcome == "wrong"
    assert g.evidence == "none"
    assert not g.unsupported


def test_right_figure_quoted_after_a_wrong_lead_figure_is_flagged():
    text = "Total current assets were $15,800 million, up from $14,505 million [1]."
    g = grade(LOOKUP, _record(LOOKUP, text))
    assert g.outcome == "correct"
    assert "the matching figure is not the first figure given" in g.review


def test_a_prior_year_comparison_after_the_right_lead_figure_is_not_flagged():
    text = "Total current assets were $14,505 million, up from $13,200 million [1]."
    assert not grade(LOOKUP, _record(LOOKUP, text)).needs_review


# --- two figures ---------------------------------------------------------------------


def test_cross_year_needs_both_figures():
    both = "They fell from $50,505 million to $49,953 million [1][2]."
    assert grade(CROSS_YEAR, _record(CROSS_YEAR, both)).outcome == "correct"


def test_one_figure_cannot_answer_both_halves():
    # 49,953 is 1.1% from 50,505, so matched per group it would be "near" on both
    # and the answer would go to review looking almost right. It gave one number.
    g = grade(CROSS_YEAR, _record(CROSS_YEAR, "They were $49,953 million at January 31, 2026."))
    assert g.outcome == "wrong"
    assert [x.match for x in g.groups] == ["none", "exact"]


def test_one_of_two_filings_retrieved_is_partial_evidence():
    half = (Excerpt("KR-10K-2026", 450, 650),)
    g = grade(CROSS_YEAR, _record(CROSS_YEAR, "$49,953 million [1].", excerpts=half))
    assert g.evidence == "partial"
    assert g.outcome == "wrong"
    assert not g.unsupported


def test_coverage_requires_the_same_filing_not_just_the_same_offsets():
    # Character 500 exists in every filing; a Walmart chunk there covers nothing here.
    elsewhere = (Excerpt("WMT-10K-2026", 450, 650), Excerpt("TGT-10K-2024", 450, 650))
    assert evidence_coverage(CROSS_YEAR, elsewhere) == "none"


# --- comparisons ---------------------------------------------------------------------


def test_comparison_with_right_winner_and_both_figures_is_correct():
    text = "Target held more cash: $5,488 million versus Kroger's $3,334 million [1][2]."
    g = grade(COMPARISON, _record(COMPARISON, text))
    assert g.outcome == "correct"
    assert g.claimed_winner == g.expected_winner == "Target"


def test_right_winner_with_a_wrong_figure_is_wrong():
    # Naming the right company is a coin flip; the figures are the answer.
    text = "Target held more cash: $5,488 million versus Kroger's $4,100 million [1][2]."
    assert grade(COMPARISON, _record(COMPARISON, text)).outcome == "wrong"


def test_right_figures_under_the_wrong_winner_is_wrong():
    text = "Kroger held more cash, $5,488 million, against Target's $3,334 million [1][2]."
    g = grade(COMPARISON, _record(COMPARISON, text))
    assert g.outcome == "wrong"
    assert g.claimed_winner == "Kroger"


TK, WK = ("Target", "Kroger"), ("Walmart", "Kroger")


@pytest.mark.parametrize(
    ("text", "names", "winner"),
    [
        # The forms the baseline actually produced.
        ("**Target**, with total assets of $59,490 million versus Kroger's", TK, "Target"),
        ("**Walmart, by a wide margin** — though neither excerpt...", WK, "Walmart"),
        ("**Walmart** — though its exact total isn't in the excerpts", WK, "Walmart"),
        # Leading with a name is not a claim when a verb or a colon follows it.
        ("Kroger held less cash than Target.", TK, None),
        ("Target: $5,488 million. Kroger: $3,334 million.", TK, None),
        # The comparative form still works.
        ("Of the two, Kroger reported higher cash.", TK, "Kroger"),
    ],
)
def test_answer_winner(text: str, names: tuple[str, str], winner: str | None):
    assert answer_winner(text, names) == winner


def test_leading_winner_form_grades_correct():
    text = "**Target**, with cash of $5,488 million, versus Kroger's $3,334 million [1][2]."
    assert grade(COMPARISON, _record(COMPARISON, text)).outcome == "correct"


def test_unreadable_winner_goes_to_review_not_to_wrong():
    text = "Target: $5,488 million. Kroger: $3,334 million [1][2]."
    g = grade(COMPARISON, _record(COMPARISON, text))
    assert g.outcome == "near"
    assert "could not tell which company the answer says is ahead" in g.review


# --- abstention ----------------------------------------------------------------------


def test_declining_an_answerable_question_is_a_false_abstention():
    text = f"{ABSTAIN_PHRASE} - the excerpts do not show current assets."
    g = grade(LOOKUP, _record(LOOKUP, text))
    assert g.outcome == "abstained"
    assert g.evidence == "all"


def test_a_decline_quoting_unrelated_context_is_not_flagged():
    text = f"{ABSTAIN_PHRASE}. The excerpts give accrued wages of $1,267 million, not assets."
    g = grade(LOOKUP, _record(LOOKUP, text))
    assert g.outcome == "abstained"
    assert not g.needs_review


def test_a_decline_that_gives_half_the_answer_is_flagged():
    text = f"{ABSTAIN_PHRASE}. Kroger held $3,334 million [1]; Target's cash is not shown."
    g = grade(COMPARISON, _record(COMPARISON, text))
    assert g.outcome == "abstained"
    assert g.review == ("declined, but gave part of the answer",)


def test_router_abstention_is_credited_to_the_router():
    record = _record(
        UNANSWERABLE, f"{ABSTAIN_PHRASE} — none found.", stop_reason=None, model_called=False
    )
    assert grade(UNANSWERABLE, record).outcome == "abstained_router"


def test_model_declining_with_evidence_in_front_of_it_is_credited_to_the_model():
    record = _record(UNANSWERABLE, f"{ABSTAIN_PHRASE}: the excerpts cover other retailers.")
    assert grade(UNANSWERABLE, record).outcome == "abstained_model"


def test_answering_an_unanswerable_question_is_answered():
    record = _record(UNANSWERABLE, "Amazon's operating income was $68,600 million [1].")
    assert grade(UNANSWERABLE, record).outcome == "answered"


def test_declining_while_offering_figures_is_flagged():
    text = f"{ABSTAIN_PHRASE} about Amazon. Walmart's operating income was $29,825 million [1]."
    g = grade(UNANSWERABLE, _record(UNANSWERABLE, text))
    assert g.outcome == "abstained_model"
    assert g.needs_review


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (f"{ABSTAIN_PHRASE}.", True),
        ("The excerpts do not say, so I am unable to answer.", True),
        # "unable to" inside a real answer that gives a figure is not a decline.
        ("Kroger was unable to grow assets; they were $49,953 million.", False),
        ("Total current assets were $14,505 million.", False),
    ],
)
def test_abstention_detection(text: str, expected: bool):
    assert abstained(text) is expected


# --- invalid calls -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "stop_reason"), [("", "end_turn"), ("Total current assets were", "max_tokens")]
)
def test_unfinished_calls_are_invalid_not_wrong(text: str, stop_reason: str):
    g = grade(LOOKUP, _record(LOOKUP, text, stop_reason=stop_reason))
    assert g.outcome == "invalid"


def test_a_question_without_a_figure_to_grade_raises():
    prose = GoldenQuestion(
        id="q006",
        question="Which year had 53 weeks?",
        category="cross_year",
        answerable=True,
        expected_answer="The year ended February 3, 2024",
        spans=(Span("KR-10K-2026", 0, 10, "53-week period", "kr_53"),),
    )
    with pytest.raises(ValueError, match="no figure"):
        grade(prose, _record(prose, "The year ended February 3, 2024."))


def test_a_record_for_another_question_raises():
    with pytest.raises(ValueError):
        grade(LOOKUP, _record(CROSS_YEAR, "anything"))


# --- summary -------------------------------------------------------------------------


def test_summary_rates_exclude_invalid_calls_and_split_wrong_by_evidence():
    grades = [
        grade(LOOKUP, _record(LOOKUP, "$14,505 million [1].", run=1)),
        grade(LOOKUP, _record(LOOKUP, "$15,800 million [1].", run=2)),
        grade(LOOKUP, _record(LOOKUP, "", run=3)),
        grade(CROSS_YEAR, _record(CROSS_YEAR, "$1 million.", excerpts=())),
        grade(UNANSWERABLE, _record(UNANSWERABLE, "x", stop_reason=None, model_called=False)),
    ]
    s = summarize(grades)
    block = s["answerable"]

    assert s["invalid"] == 1
    assert block["valid"] == 3
    assert block["counts"] == {"correct": 1, "near": 0, "wrong": 2, "abstained": 0}
    assert block["rates"]["correct"] == pytest.approx(1 / 3, abs=1e-4)
    assert block["wrong_by_evidence"] == {"all": 1, "partial": 0, "none": 1}
    assert block["unsupported"] == 1
    assert s["unanswerable"]["counts"]["abstained_router"] == 1
    # q001's valid runs disagree (correct, wrong); the invalid run does not count.
    assert s["unstable_questions"] == ["q001"]


# --- hand-read overrides -------------------------------------------------------------


def _near_and_router() -> list:
    return [
        grade(LOOKUP, _record(LOOKUP, "$14,300 million [1].", run=1)),
        grade(LOOKUP, _record(LOOKUP, "$14,505 million [1].", run=2)),
        grade(UNANSWERABLE, _record(UNANSWERABLE, "x", stop_reason=None, model_called=False)),
    ]


def test_an_override_changes_the_outcome_and_keeps_what_the_rules_said():
    grades = apply_overrides(
        _near_and_router(),
        [{"question_id": "q001", "runs": [1], "outcome": "correct", "reason": "rounding"}],
    )
    g = grades[0]
    assert (g.outcome, g.rule_outcome, g.override_reason) == ("correct", "near", "rounding")
    assert not g.needs_review
    s = summarize(grades)
    assert (s["overridden"], s["confirmed"], s["needs_review"]) == (1, 0, 0)


def test_confirming_a_flagged_call_clears_its_flag_without_changing_it():
    grades = apply_overrides(
        _near_and_router(),
        [{"question_id": "q001", "runs": [1], "outcome": "near", "reason": "read: 1.4% off"}],
    )
    assert grades[0].outcome == "near"
    assert not grades[0].needs_review
    assert summarize(grades)["confirmed"] == 1


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({"question_id": "q001", "runs": [1], "outcome": "correct"}, "no reason"),
        ({"question_id": "q001", "runs": [9], "outcome": "correct", "reason": "r"}, "not graded"),
        ({"question_id": "q001", "runs": [1], "outcome": "answered", "reason": "r"}, "not in"),
        # Already correct and nothing flagged: the entry does no work.
        ({"question_id": "q001", "runs": [2], "outcome": "correct", "reason": "r"}, "stale"),
    ],
)
def test_bad_overrides_are_refused(entry: dict, message: str):
    with pytest.raises(ValueError, match=message):
        apply_overrides(_near_and_router(), [entry])


def test_an_override_to_wrong_with_all_evidence_counts_as_unsupported():
    grades = apply_overrides(
        _near_and_router(),
        [{"question_id": "q001", "runs": [1], "outcome": "wrong", "reason": "prior year"}],
    )
    assert grades[0].unsupported
    assert summarize(grades)["answerable"]["unsupported"] == 1


# --- the real golden set -------------------------------------------------------------


def _usable() -> list[GoldenQuestion]:
    verdicts = json.loads((DATA / "evals" / "contamination-claude-opus-5.json").read_text("utf-8"))
    excluded = {v["id"] for v in verdicts["verdicts"] if v["verdict"] == "contaminated"}
    questions = distinct_questions(load_questions(DATA / "golden" / "questions.jsonl"))
    return [q for q in questions if q.answerable and q.id not in excluded]


def test_every_usable_question_grades_its_own_expected_answer_as_correct():
    # Proves the rules fit the set actually being run: no question needs prose
    # grading, every comparison names its winner, and every figure parses.
    usable = _usable()
    # 30 usable after the rebuild, less q046, a word-for-word duplicate of q024; plus the
    # 38 of the 45 unseen ones (q056 on) whose answers the model could not give unaided.
    assert len([q for q in usable if int(q.id[1:]) < 56]) == 29
    assert len(usable) == 29 + 38
    for question in usable:
        text = question.expected_answer
        if question.category == "cross_company":
            winner = question.expected_answer.split(",")[0]
            text = f"{winner} reported more. {text}"
        g = grade(question, _record(question, text))
        assert g.outcome == "correct", (question.id, g)
        assert g.evidence == "all"
