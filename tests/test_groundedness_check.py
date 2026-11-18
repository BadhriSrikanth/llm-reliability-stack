"""Building the altered answers, and scoring the groundedness check against them."""

from __future__ import annotations

from llm_reliability.evals.golden import GoldenQuestion, Span
from llm_reliability.evals.groundedness_check import (
    FABRICATED,
    Judged,
    build_cases,
    change_first_figure,
    question_company,
    summarize,
    swap_company,
)
from llm_reliability.evaluator import Policy, Verdict
from llm_reliability.rag.prompts import ABSTAIN_PHRASE


def test_the_first_figure_is_raised_twelve_percent_in_the_same_style():
    text, note = change_first_figure("Assets were $14,505 million, up from $13,000 million.", [])
    assert text == "Assets were $16,246 million, up from $13,000 million."
    assert note == "$14,505 -> $16,246"
    text, _ = change_first_figure("Profit was $1.9 billion [1].", [])
    assert text == "Profit was $2.1 billion [1]."


def test_a_raised_figure_that_happens_to_be_in_the_excerpts_is_not_a_defect():
    # 14,505 x 1.12 = 16,246: if the excerpt already says 16,246, the change is supported.
    assert change_first_figure("Assets were $14,505 million.", ["Total | 16,246 |"]) is None


def test_no_dollar_figure_means_nothing_to_change():
    assert change_first_figure("Kroger operates supermarkets.", []) is None


def test_the_company_is_swapped_everywhere_or_not_at_all():
    text, note = swap_company("Walmart's cash rose; Walmart reported more.", "Walmart")
    assert text == "Target's cash rose; Target reported more."
    assert note == "Walmart -> Target"
    assert swap_company("Cash rose.", "Walmart") is None


def test_only_single_company_questions_have_a_company_to_swap():
    assert question_company("What were Kroger's total assets?") == "Kroger"
    assert question_company("Which company held more cash, Target or Kroger?") is None
    assert question_company("What was a good savings target?") is None


def _loop(*records):
    return {
        "records": [
            {"question_id": q, "run": r, "final": {"text": t, "model_called": True, "excerpts": []}}
            for q, r, t, _ in records
        ],
        "grades": [{"question_id": q, "run": r, "outcome": o} for q, r, _, o in records],
    }


def _question(qid: str, text: str, category: str = "lookup") -> GoldenQuestion:
    return GoldenQuestion(qid, text, category, True, "x", (Span("KR-10K-2026", 0, 5, "1", "g"),))


def test_build_cases_alters_the_first_correct_run_once_and_skips_declines():
    questions = {"q1": _question("q1", "What were Kroger's total assets?")}
    loop = _loop(
        ("q1", 1, "Kroger's assets were $49,953 million [1].", "correct"),
        ("q1", 2, "Kroger's assets were $49,953 million [1].", "correct"),
        ("q1", 3, f"{ABSTAIN_PHRASE}.", "abstained"),
    )
    cases = build_cases(loop, questions, {"q1#1": [], "q1#2": [], "q1#3": []})
    kinds = [(c.question_id, c.run, c.kind) for c in cases]
    assert kinds == [
        ("q1", 1, "real"),
        ("q1", 1, "figure_changed"),
        ("q1", 1, "fabricated_claim"),
        ("q1", 1, "company_swapped"),
        ("q1", 2, "real"),  # second correct run: real only, not altered again
    ]
    fabricated = next(c for c in cases if c.kind == "fabricated_claim")
    assert fabricated.text.endswith(FABRICATED)
    assert all(not c.expected_grounded for c in cases if c.kind != "real")


def test_a_comparison_is_never_company_swapped():
    questions = {
        "q1": _question("q1", "Which company held more cash, Target or Kroger?", "cross_company")
    }
    loop = _loop(("q1", 1, "Target held $5,488 million [1].", "correct"))
    assert "company_swapped" not in {c.kind for c in build_cases(loop, questions, {"q1#1": []})}


def _judged(kind: str, expected: bool, grounded: bool | None) -> Judged:
    verdict = Verdict(Policy.GROUNDEDNESS, "model", grounded=grounded, valid=grounded is not None)
    return Judged(f"x:{kind}", kind, expected, verdict)


def test_summary_separates_false_alarms_from_catches():
    judged = [
        _judged("real", True, True),
        _judged("real", True, False),
        _judged("figure_changed", False, False),
        _judged("figure_changed", False, True),
        _judged("fabricated_claim", False, False),
        _judged("company_swapped", False, None),
    ]
    s = summarize(judged)
    assert s["real"] == {"answers": 2, "false_alarms": 1, "invalid": 0}
    assert s["altered"] == {
        "company_swapped": "0/1",
        "fabricated_claim": "1/1",
        "figure_changed": "1/2",
    }
    assert s["altered_catch_rate"] == 0.5
    assert s["invalid"] == ["x:company_swapped"]
