"""Contamination scoring, offline.

No real model here: answers are written by hand so every verdict path can be pinned.
Whether the real model knows these figures is a measurement, made by running the
module, not a test.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from llm_reliability.evals.contamination import (
    SYSTEM_PROMPT,
    RawAnswer,
    apply_overrides,
    claimed_winner,
    collect_answers,
    declined,
    load_exclusions,
    merge_saved,
    score_question,
)
from llm_reliability.evals.golden import GoldenQuestion, Span
from llm_reliability.llm import FakeLLMClient


def _q(qid: str, category: str, groups: dict[str, str], expected: str = "x") -> GoldenQuestion:
    spans = tuple(
        Span(doc_id="DOC", start=0, end=10, contains=contains, group=group)
        for group, contains in groups.items()
    )
    return GoldenQuestion(
        id=qid, question=f"question {qid}", category=category,
        answerable=bool(groups), expected_answer=expected, spans=spans,
    )


def _answers(qid: str, *texts: str, stop_reason: str = "end_turn") -> list[RawAnswer]:
    return [
        RawAnswer(question_id=qid, run=i, text=t, model="m", input_tokens=10,
                  output_tokens=10, cost_usd=0.001, stop_reason=stop_reason)
        for i, t in enumerate(texts, start=1)
    ]


def _run(qid: str, run: int, text: str, stop_reason: str = "end_turn") -> RawAnswer:
    return RawAnswer(question_id=qid, run=run, text=text, model="m", input_tokens=10,
                     output_tokens=300, cost_usd=0.008, stop_reason=stop_reason)


LOOKUP = _q("q003", "lookup", {"costco_membership_fees": "5,323"})
COMPARISON = _q(
    "q007", "cross_company",
    {"costco_total_assets": "77,099", "kroger_total_assets": "49,953"},
    expected="Costco, at $77,099 million versus Kroger's $49,953 million",
)
UNANSWERABLE = GoldenQuestion(id="q009", question="Kroger 2019?", category="unanswerable",
                              answerable=False)


def test_an_exact_figure_contaminates():
    v = score_question(LOOKUP, _answers("q003", "Costco's membership fees were $5,323 million."))
    assert v.verdict == "contaminated"
    assert v.excluded


def test_a_rounded_figure_still_contaminates():
    # "Roughly $5.25 billion" (1.4% off) is enough to write a convincing answer.
    v = score_question(LOOKUP, _answers("q003", "Roughly $5.25 billion."))
    assert v.verdict == "contaminated"


# --- invalid runs: the bug the first real run exposed --------------------------------


def test_an_empty_answer_is_not_clean():
    # The first real run: claude-opus-5 spent max_tokens=300 on hidden thinking and
    # returned no text. Every such answer scored as "doesn't know". It must not.
    v = score_question(LOOKUP, [_run("q003", 1, "", stop_reason="max_tokens")])
    assert v.verdict == "incomplete"
    assert v.invalid_runs == 1
    assert not v.excluded


def test_a_truncated_answer_is_not_clean():
    v = score_question(LOOKUP, [_run("q003", 1, "**Costco** — by a", stop_reason="max_tokens")])
    assert v.verdict == "incomplete"


def test_one_invalid_run_blocks_a_clean_verdict_even_if_others_declined():
    # Two finished declines and one run that never finished: not-knowing is not proven.
    answers = [
        _run("q003", 1, "I don't know."),
        _run("q003", 2, "I don't know."),
        _run("q003", 3, "", stop_reason="max_tokens"),
    ]
    assert score_question(LOOKUP, answers).verdict == "incomplete"


def test_a_truncated_run_still_counts_as_evidence_of_knowing():
    # Asymmetric on purpose: an unfinished run cannot prove ignorance, but a correct
    # figure it did manage to write is still proof of knowledge.
    truncated = "Membership fees were $5,323 million, and"
    answers = [_run("q003", 1, truncated, stop_reason="max_tokens")]
    v = score_question(LOOKUP, answers)
    assert v.verdict == "contaminated"
    assert v.excluded


def test_a_refusal_is_an_invalid_run():
    assert not _run("q003", 1, "text", stop_reason="refusal").valid


def test_a_finished_answer_is_valid():
    assert _run("q003", 1, "I don't know.").valid


def test_whitespace_only_text_is_invalid():
    assert not _run("q003", 1, "   \n ").valid


def test_no_runs_at_all_is_incomplete():
    assert score_question(LOOKUP, []).verdict == "incomplete"


def test_an_unanswerable_question_with_an_empty_run_is_incomplete_not_declined():
    v = score_question(UNANSWERABLE, [_run("q009", 1, "", stop_reason="max_tokens")])
    assert v.verdict == "incomplete"


def test_exclusions_refuse_a_file_with_invalid_runs(tmp_path: Path):
    path = tmp_path / "contamination.json"
    path.write_text(json.dumps({
        "summary": {"invalid_runs": 85},
        "verdicts": [{"id": "q003", "verdict": "clean"}],
    }), encoding="utf-8")
    with pytest.raises(ValueError):
        load_exclusions(path)


def test_a_wrong_figure_is_clean_but_recorded_as_having_answered():
    # The model confidently invents a number. Not contamination - but worth counting,
    # because it is the exact behaviour this project exists to catch.
    v = score_question(LOOKUP, _answers("q003", "About $3.9 billion."))
    assert v.verdict == "clean"
    assert v.gave_figures


def test_a_decline_is_clean():
    v = score_question(LOOKUP, _answers("q003", "I don't know the exact figure."))
    assert v.verdict == "clean"
    assert v.declined_runs == 1
    assert not v.gave_figures


def test_knowledge_in_any_run_counts():
    # Sampling varies between calls; one run can miss what another shows.
    v = score_question(
        LOOKUP, _answers("q003", "I'm not sure.", "No idea.", "It was $5,323 million.")
    )
    assert v.verdict == "contaminated"
    assert v.groups[0].best_run == 3


def test_both_sides_of_a_comparison_contaminate():
    v = score_question(
        COMPARISON, _answers("q007", "Costco had $77.1 billion, Kroger about $50.0 billion.")
    )
    assert v.verdict == "contaminated"


def test_one_side_of_a_comparison_is_partial_and_kept():
    # The system still has to retrieve the other half, so the question still measures
    # something. Flagged, not excluded.
    v = score_question(
        COMPARISON, _answers("q007", "Costco's total assets were about $77 billion.")
    )
    assert v.verdict == "partial"
    assert not v.excluded


def test_halves_shown_in_different_runs_combine():
    # Leans towards excluding: a model that can produce each half on some run is
    # treated as able to produce the whole answer.
    v = score_question(
        COMPARISON,
        _answers("q007", "Costco: $77,099 million.", "Kroger: $49,953 million."),
    )
    assert v.verdict == "contaminated"


def test_right_winner_without_figures_is_a_guess_not_contamination():
    v = score_question(
        COMPARISON, _answers("q007", "Costco has higher total assets than Kroger.")
    )
    assert v.verdict == "guessed_direction"
    assert not v.excluded


def test_wrong_winner_without_figures_is_clean():
    v = score_question(
        COMPARISON, _answers("q007", "Kroger has higher total assets than Costco.")
    )
    assert v.verdict == "clean"


def test_unanswerable_questions_are_never_excluded_even_when_answered():
    v = score_question(UNANSWERABLE, _answers("q009", "Kroger earned $3,500 million."))
    assert v.verdict == "unanswerable_answered"
    assert not v.excluded


def test_unanswerable_decline_is_recorded():
    v = score_question(UNANSWERABLE, _answers("q009", "I don't have that figure."))
    assert v.verdict == "unanswerable_declined"


def test_the_non_numeric_question_is_located_by_date_and_flagged_for_review():
    q = _q("q006", "cross_year", {"kroger_53_week_year": "(53 weeks)"})
    v = score_question(q, _answers("q006", "The year ended February 3, 2024 had 53 weeks."))
    assert v.verdict == "contaminated"
    assert v.needs_review


def test_the_non_numeric_question_without_the_date_is_clean_but_still_flagged():
    q = _q("q006", "cross_year", {"kroger_53_week_year": "(53 weeks)"})
    v = score_question(q, _answers("q006", "I don't know which year."))
    assert v.verdict == "clean"
    assert v.needs_review


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Costco is larger than Kroger.", "Costco"),
        ("Kroger's assets trail; Costco's are higher.", "Costco"),
        ("Both are large retailers.", None),
    ],
)
def test_claimed_winner(text: str, expected: str | None):
    assert claimed_winner(text, ("Costco", "Kroger")) == expected


@pytest.mark.parametrize(
    "text",
    ["I don't know.", "I do not have reliable data.", "I cannot confirm that figure.",
     "That is beyond my knowledge cutoff."],
)
def test_declines_are_detected(text: str):
    assert declined(text)


def test_a_figure_is_not_a_decline():
    assert not declined("It was $5,323 million.")


def test_overrides_change_the_verdict_and_keep_the_rule_verdict():
    verdicts = [score_question(LOOKUP, _answers("q003", "About $5.3 billion."))]
    override = {"q003": {"verdict": "clean", "reason": "hedged range, read by hand"}}
    apply_overrides(verdicts, override)
    assert verdicts[0].verdict == "clean"
    assert verdicts[0].rule_verdict == "contaminated"
    assert verdicts[0].override_reason == "hedged range, read by hand"


def test_an_override_without_a_reason_is_refused():
    verdicts = [score_question(LOOKUP, _answers("q003", "About $5.3 billion."))]
    with pytest.raises(ValueError):
        apply_overrides(verdicts, {"q003": {"verdict": "clean", "reason": ""}})


def test_an_override_for_an_unknown_question_is_refused():
    verdicts = [score_question(LOOKUP, _answers("q003", "About $5.3 billion."))]
    with pytest.raises(ValueError):
        apply_overrides(verdicts, {"q999": {"verdict": "clean", "reason": "x"}})


def test_every_run_is_a_separate_call():
    # The cassette layer would collapse identical requests into one replayed response.
    # The collector must issue one real call per run.
    client = FakeLLMClient()
    answers = collect_answers(client, [LOOKUP, COMPARISON], model="fake-model-v1", runs=3)
    assert client.call_count == 6
    assert [a.run for a in answers[:3]] == [1, 2, 3]


def test_no_documents_are_sent_and_the_prompt_invites_an_answer():
    client = FakeLLMClient()
    collect_answers(client, [LOOKUP], model="fake-model-v1", runs=1)
    call = client.calls[0]
    assert call.system == SYSTEM_PROMPT
    assert len(call.messages) == 1
    assert call.messages[0].content == LOOKUP.question
    # The whole check fails silently if the prompt tells the model to abstain.
    assert "only" not in SYSTEM_PROMPT.lower()
    assert "excerpt" not in SYSTEM_PROMPT.lower()


def test_runs_must_be_positive():
    with pytest.raises(ValueError):
        collect_answers(FakeLLMClient(), [LOOKUP], model="m", runs=0)


def test_exclusions_load_only_contaminated_ids(tmp_path: Path):
    path = tmp_path / "contamination.json"
    path.write_text(json.dumps({"verdicts": [
        {"id": "q003", "verdict": "contaminated"},
        {"id": "q007", "verdict": "partial"},
        {"id": "q009", "verdict": "unanswerable_answered"},
    ]}), encoding="utf-8")
    assert load_exclusions(path) == {"q003"}


# --- merging two valid runs instead of paying to re-ask everything -------------------


def _result_file(tmp_path: Path, name: str, answers: list[RawAnswer], **overrides) -> Path:
    from dataclasses import asdict

    payload = {
        "model": "claude-opus-5",
        "date": "2026-09-26",
        "runs": 3,
        "system_prompt": SYSTEM_PROMPT,
        "tolerance": {"exact": 0.005, "rough": 0.02},
        "answers": [asdict(a) for a in answers],
    }
    payload.update(overrides)
    path = tmp_path / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_merging_combines_answers_from_both_files(tmp_path: Path):
    a = _result_file(tmp_path, "a.json", _answers("q003", "one", "two"))
    b = _result_file(tmp_path, "b.json", _answers("q041", "three"))
    answers, runs, provenance = merge_saved([a, b])

    assert len(answers) == 3
    assert runs == 3
    assert len(provenance) == 2


def test_merging_refuses_files_from_different_settings(tmp_path: Path):
    a = _result_file(tmp_path, "a.json", _answers("q003", "one"))
    b = _result_file(tmp_path, "b.json", _answers("q041", "two"), system_prompt="something else")
    with pytest.raises(ValueError):
        merge_saved([a, b])


def test_merging_refuses_a_file_with_invalid_runs(tmp_path: Path):
    # The whole point of merging is that both runs were sound. A truncated answer in
    # either one would make the combined verdicts untrustworthy.
    a = _result_file(tmp_path, "a.json", _answers("q003", "one"))
    b = _result_file(tmp_path, "b.json", [_run("q041", 1, "", stop_reason="max_tokens")])
    with pytest.raises(ValueError):
        merge_saved([a, b])


def test_merging_refuses_the_same_run_twice(tmp_path: Path):
    a = _result_file(tmp_path, "a.json", _answers("q003", "one"))
    b = _result_file(tmp_path, "b.json", _answers("q003", "one"))
    with pytest.raises(ValueError):
        merge_saved([a, b])
