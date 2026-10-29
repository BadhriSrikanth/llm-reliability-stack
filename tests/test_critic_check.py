"""Scoring the critic against known answers: the labels and the two rates."""

from __future__ import annotations

from llm_reliability.evals.critic_check import Check, summarize
from llm_reliability.evaluator import Policy, Verdict


def _check(qid: str, complete: bool, sufficient: bool | None, valid: bool = True) -> Check:
    verdict = Verdict(Policy.SUFFICIENCY, "model", sufficient=sufficient, valid=valid)
    return Check(qid, 1, "lookup", "correct" if complete else "wrong", complete, verdict)


def test_each_verdict_gets_one_label():
    assert _check("a", complete=False, sufficient=False).label == "caught"
    assert _check("b", complete=False, sufficient=True).label == "missed"
    assert _check("c", complete=True, sufficient=False).label == "false_alarm"
    assert _check("d", complete=True, sufficient=True).label == "passed"
    assert _check("e", complete=True, sufficient=None, valid=False).label == "invalid"


def test_rates_use_their_own_denominators():
    checks = [
        _check("w1", False, False),
        _check("w2", False, True),
        _check("r1", True, True),
        _check("r2", True, True),
        _check("r3", True, True),
        _check("r4", True, False),
        _check("x", True, None, valid=False),
    ]
    s = summarize(checks)
    # Catch rate over answers whose evidence was missing; false alarms over complete ones.
    assert s["catch_rate"] == 0.5
    assert s["false_alarm_rate"] == 0.25
    assert s["false_alarms"] == ["r4#1"]
    assert s["missed"] == ["w2#1"]
    assert s["labels"]["invalid"] == 1
