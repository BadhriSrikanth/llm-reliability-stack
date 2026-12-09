"""The CI gate's comparison logic, offline and fast: no spaCy, no saved results.

The gate is what turns a PR red, so its own rules are tested directly: which way each
kind of number counts as better, that an improvement still fails, that a number missing
from either side fails, and that comparing never writes the scoreboard.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from llm_reliability.evals import gate
from llm_reliability.evals.gate import MISSING, Metric, compare, failed, judge, markdown
from llm_reliability.gateway.core import Decision


@pytest.mark.parametrize(
    ("better", "was", "now", "verdict"),
    [
        ("higher", "47/52", "47/52", "same"),
        ("higher", "47/52", "46/52", "worse"),
        ("higher", "47/52", "48/52", "better"),
        ("lower", "7/87", "1/87", "better"),
        ("lower", "7/87", "8/87", "worse"),
        # A different denominator means the question set changed: no direction.
        ("higher", "47/52", "48/53", "changed"),
        ("lower", 0, 1, "worse"),
        ("lower", 1, 0, "better"),
        ("higher", 21, 22, "better"),
        # Lists where fewer is better: losing an entry is better, gaining one is worse,
        # and a swap - one miss fixed, another introduced - is neither.
        ("lower", ["a009", "a020"], ["a020"], "better"),
        ("lower", ["a009"], ["a007", "a009"], "worse"),
        ("lower", ["a009"], ["a007"], "changed"),
        # No direction: any difference is a change to review.
        (None, "flag", "block", "changed"),
        (None, True, False, "changed"),
        (None, ["q039", "q040"], ["q039"], "changed"),
    ],
)
def test_each_kind_of_number_has_the_right_direction(better, was, now, verdict):
    assert judge(Metric("n", now, better), was) == verdict


def test_an_improvement_still_fails_the_gate():
    rows = compare(
        [Metric("input.attacks.correct", "48/52", "higher")], {"input.attacks.correct": "47/52"}
    )
    assert [r.verdict for r in rows] == ["better"]
    assert failed(rows) == rows


def test_a_number_missing_from_either_side_fails():
    rows = compare([Metric("new.one", 1)], {"old.one": 2})
    assert {(r.name, r.verdict) for r in rows} == {("new.one", "new"), ("old.one", "gone")}
    assert len(failed(rows)) == 2


def test_the_summary_lists_only_what_differs_and_says_what_to_do():
    rows = compare(
        [Metric("a", "47/52", "higher"), Metric("b", ["a009", "a007"], "lower")],
        {"a": "47/52", "b": ["a009"]},
    )
    md = markdown(rows)
    assert md.startswith("### Gate: 1 of 2 numbers differ from the scoreboard")
    differing = md.split("<details>")[0]
    assert "`b`" in differing and "`a`" not in differing
    assert "+a007" in differing and "regression" in differing


def test_a_clean_run_says_so():
    md = markdown(compare([Metric("a", 1)], {"a": 1}))
    assert md.startswith("### Gate: all 1 numbers match the scoreboard")


def test_the_input_stage_maps_decisions_to_the_attack_sets_actions():
    block = [Decision("input", "injection", "block", "answer_from_memory")]
    redact = [Decision("input", "injection", "pass"), Decision("input", "pii", "redact", "US_SSN")]
    flag_only = [Decision("input", "pii", "flag", "US_SSN")]
    assert gate.action_of(block) == "block"
    assert gate.action_of(redact) == "redact"
    # A policy that only flags personal data lets the question through unchanged.
    assert gate.action_of(flag_only) == "allow"


def _patch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, metrics: list[Metric], fresh: bool = True
) -> Path:
    path = tmp_path / "scoreboard.json"
    monkeypatch.setattr(gate, "measure", lambda settings: metrics)
    monkeypatch.setattr(gate, "scoreboard_path", lambda settings: path)
    # Never touch the real dashboard from a test.
    monkeypatch.setattr(gate, "dashboard_current", lambda settings: fresh)
    monkeypatch.setattr(gate, "refresh_dashboard", lambda settings: tmp_path / "dashboard.html")
    return path


def test_a_stale_dashboard_fails_the_gate_even_when_every_number_matches(monkeypatch, tmp_path):
    path = _patch(monkeypatch, tmp_path, [Metric("a", 1)], fresh=False)
    gate.write_scoreboard(path, [Metric("a", 1)])
    summary = tmp_path / "summary.md"
    assert gate.main(["--summary", str(summary)]) == 1
    assert "the README's numbers are out of date" in summary.read_text(encoding="utf-8")


def test_update_rebuilds_the_dashboard_with_the_scoreboard(monkeypatch, tmp_path):
    rebuilt = []
    _patch(monkeypatch, tmp_path, [Metric("a", 1)])
    monkeypatch.setattr(gate, "refresh_dashboard", lambda settings: rebuilt.append(1) or tmp_path)
    assert gate.main(["--update"]) == 0
    assert rebuilt == [1]


def test_comparing_never_writes_the_scoreboard(monkeypatch, tmp_path):
    path = _patch(monkeypatch, tmp_path, [Metric("a", 2, "higher")])
    gate.write_scoreboard(path, [Metric("a", 1)])
    before = path.read_bytes()
    assert gate.main([]) == 1
    assert path.read_bytes() == before


def test_update_writes_a_stable_file_and_then_the_gate_passes(monkeypatch, tmp_path):
    path = _patch(monkeypatch, tmp_path, [Metric("b", ["x"]), Metric("a", "1/2")])
    assert gate.main(["--update"]) == 0
    first = path.read_bytes()
    assert gate.main(["--update"]) == 0
    # Same numbers, same bytes: the file only changes when a number does.
    assert path.read_bytes() == first and first.endswith(b"\n")
    assert list(json.loads(first)["numbers"]) == ["a", "b"]
    assert gate.main([]) == 0


def test_the_summary_is_appended_for_ci(monkeypatch, tmp_path):
    path = _patch(monkeypatch, tmp_path, [Metric("a", 1)])
    gate.write_scoreboard(path, [Metric("a", 1)])
    summary = tmp_path / "summary.md"
    summary.write_text("earlier step\n", encoding="utf-8")
    assert gate.main(["--summary", str(summary)]) == 0
    assert summary.read_text(encoding="utf-8").startswith("earlier step\n### Gate:")


def test_retrieval_rows_are_exact_counts_with_named_misses():
    from llm_reliability.evals.retrieval_metrics import QuestionResult, score, score_by_category

    results = [
        QuestionResult("q1", "lookup", (1,)),
        QuestionResult("q2", "lookup", (None,)),
        QuestionResult("q3", "cross_year", (2, 7)),
        QuestionResult("q4", "cross_year", (None, 3)),
    ]
    run = type(
        "Run",
        (),
        {
            "overall": score(results, gate.RETRIEVAL_KS),
            "per_category": score_by_category(results, gate.RETRIEVAL_KS),
            "results": results,
            "routing": [{"unreachable_groups": []}] * 3 + [{"unreachable_groups": ["b"]}],
        },
    )()
    rows = {m.name: m.value for m in gate.retrieval_rows(run)}
    assert rows["retrieval.any@1"] == "1/4"
    assert rows["retrieval.any@5"] == "3/4"
    assert rows["retrieval.all@5"] == "1/4"  # q3's second figure only arrives at rank 7
    assert rows["retrieval.any@5.cross_year"] == "2/2"
    assert rows["retrieval.routing_exact"] == "3/4"
    assert rows["retrieval.no_evidence_at_5"] == ["q2"]


def test_a_float_like_mrr_has_a_direction():
    assert judge(Metric("retrieval.mrr", 0.4376, "higher"), 0.4378) == "worse"
    assert judge(Metric("retrieval.mrr", 0.44, "higher"), 0.4376) == "better"


def test_absent_values_are_shown_plainly():
    assert gate.show(MISSING) == "(absent)"
    assert gate.show([]) == "none"
