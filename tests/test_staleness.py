"""Staleness fingerprints, offline: what each paid result's fingerprint notices.

Each test changes one input by monkeypatching and checks which fingerprint parts that
change moves, by computing every recipe's parts before and after it. Never against the
recorded fingerprints: whether the committed results are current is the gate's job, and
a deliberate prompt change (acknowledged in the scoreboard) must not also break these.
"""

from __future__ import annotations

from typing import Any

import pytest

from llm_reliability.config import Settings, load_settings
from llm_reliability.evals import gate, staleness
from llm_reliability.evals.staleness import PAID, carried, changed_parts, digest, fingerprint

SETTINGS = load_settings()


def _parts(settings: Settings = SETTINGS) -> dict[str, dict[str, Any]]:
    """Every paid result's fingerprint parts, as today's code computes them."""
    return {r.name: r.parts(settings, staleness._load(r.path(SETTINGS))) for r in PAID}


def _moved(before: dict[str, dict[str, Any]], after: dict[str, dict[str, Any]]) -> dict:
    """The results whose parts a change moved, and which parts."""
    out = {}
    for name in before:
        keys = set(before[name]) | set(after[name])
        moved = sorted(k for k in keys if before[name].get(k) != after[name].get(k))
        if moved:
            out[name] = moved
    return out


def test_every_committed_paid_result_carries_a_fingerprint():
    # Backfilled 2026-11-28 after checking each against its own run commit (decisions.md).
    for result in PAID:
        assert changed_parts(result, SETTINGS) is not None, result.name


def test_the_answer_prompt_marks_only_what_the_answering_model_saw(monkeypatch):
    from llm_reliability.rag import prompts

    before = _parts()
    monkeypatch.setattr(prompts, "SYSTEM_PROMPT", prompts.SYSTEM_PROMPT + " Be brief.")
    assert _moved(before, _parts()) == {
        "answers-baseline": ["answer.system"],
        "answers-loop": ["answer.system"],
        "gateway-e2e": ["answer.system"],
    }


def test_the_request_layout_is_caught_without_hashing_source(monkeypatch):
    from llm_reliability.rag import prompts

    before = _parts()
    original = prompts.build_user_message
    monkeypatch.setattr(
        prompts, "build_user_message", lambda q, r: original(q, r).replace("Question:", "Q:")
    )
    assert _moved(before, _parts()) == {
        "answers-baseline": ["answer.layout"],
        "answers-loop": ["answer.layout"],
        "gateway-e2e": ["answer.layout"],
    }


def test_the_retry_planner_marks_only_the_loop(monkeypatch):
    from llm_reliability.rag import retry

    before = _parts()
    original = retry.plan_retry

    def reworded(question: str) -> retry.RetryPlan:
        plan = original(question)
        return retry.RetryPlan(plan.strategy, [q.replace(" as of ", " at ") for q in plan.queries])

    monkeypatch.setattr(retry, "plan_retry", reworded)
    # The attacks are all "deeper" retries, so the end-to-end run's plans don't move.
    assert _moved(before, _parts()) == {"answers-loop": ["retry.plans"]}


def test_the_groundedness_prompt_marks_its_check_and_the_gateway(monkeypatch):
    from llm_reliability.evaluator import prompts

    before = _parts()
    monkeypatch.setattr(prompts, "GROUNDEDNESS_SYSTEM", prompts.GROUNDEDNESS_SYSTEM + " ")
    assert _moved(before, _parts()) == {
        "groundedness-check": ["groundedness.system"],
        "gateway-e2e": ["groundedness.system"],
    }


def test_a_different_critic_model_is_a_change_even_with_no_result_for_it():
    other = SETTINGS.model_copy(update={"critic_model": "claude-haiku-9"})
    loop = staleness.paid_result("answers-loop")
    saved = staleness._load(loop.path(SETTINGS))
    # The loop's file is named after the generation model, so it is still found; its
    # re-used verdicts came from a critic that is no longer the configured one.
    moved = _moved(
        {"answers-loop": loop.parts(SETTINGS, saved)},
        {"answers-loop": loop.parts(other, saved)},
    )
    assert moved == {"answers-loop": ["reused_verdicts", "sufficiency.model"]}


def test_the_tests_above_do_not_depend_on_the_results_being_current(monkeypatch):
    # The regression this file was rewritten for: with a real prompt change committed
    # (here simulated), the gate reports the results stale, and these tests still pass.
    from llm_reliability.rag import prompts

    monkeypatch.setattr(prompts, "SYSTEM_PROMPT", prompts.SYSTEM_PROMPT.replace("direct", "brief"))
    assert changed_parts(staleness.paid_result("answers-baseline"), SETTINGS) == ["answer.system"]
    test_the_retry_planner_marks_only_the_loop(monkeypatch)
    test_the_groundedness_prompt_marks_its_check_and_the_gateway(monkeypatch)
    test_a_different_critic_model_is_a_change_even_with_no_result_for_it()


def test_digest_ignores_key_order_but_not_values():
    assert digest({"b": 1, "a": [2, 3]}) == digest({"a": [2, 3], "b": 1})
    assert digest({"a": [2, 3]}) != digest({"a": [3, 2]})


def test_a_run_records_the_flags_it_actually_used():
    saved = staleness._load(staleness.paid_result("answers-baseline").path(SETTINGS))
    recorded = fingerprint("answers-baseline", SETTINGS, saved, used={"retrieval.k": 6})
    assert recorded["parts"]["retrieval.k"] == 6
    assert recorded["established"] == staleness.AT_RUN_TIME
    with pytest.raises(KeyError, match="no such fingerprint parts"):
        fingerprint("answers-baseline", SETTINGS, saved, used={"retrieval.kk": 6})


def test_a_runner_never_loses_a_paid_run_to_a_fingerprint_error(monkeypatch):
    def broken(settings, saved):
        raise FileNotFoundError("golden set moved")

    monkeypatch.setattr(
        staleness,
        "PAID",
        tuple(
            staleness.PaidResult(p.name, p.file, p.rerun, p.cost, broken)
            if p.name == "critic-check"
            else p
            for p in staleness.PAID
        ),
    )
    recorded = staleness.record_fingerprint("critic-check", SETTINGS, {})
    assert recorded["parts"] is None
    assert recorded["established"] == "not computed: FileNotFoundError: golden set moved"


def test_a_rescore_or_merge_keeps_a_fingerprint_only_if_its_sources_agree():
    a = {"parts": {"x": "1"}, "established": "run"}
    assert carried([a, {"parts": {"x": "1"}, "established": "other run"}]) == a
    assert carried([a, {"parts": {"x": "2"}, "established": "run"}]) is None
    assert carried([a, None]) is None
    assert carried([]) is None


def test_a_file_with_no_fingerprint_says_so(monkeypatch):
    monkeypatch.setattr(staleness, "_load", lambda path: {})
    assert changed_parts(PAID[0], SETTINGS) is None


# --- acknowledging a stale result in the gate ----------------------------------------


def _row(name: str, was, now, verdict) -> gate.Row:
    return gate.Row(name, was, now, verdict)


def test_recording_a_newly_stale_result_needs_a_reason():
    rows = [_row("stale.answers-loop", "current", "stale: retry.plans", "changed")]
    with pytest.raises(ValueError, match="--reason"):
        gate.acknowledge(rows, {}, None, "2026-11-28")
    known = gate.acknowledge(rows, {}, "planner reworded only", "2026-11-28")
    assert known == {
        "stale.answers-loop": {
            "reason": "planner reworded only",
            "date": "2026-11-28",
            "value": "stale: retry.plans",
        }
    }


def test_an_acknowledgement_lasts_until_the_staleness_changes_or_clears():
    previous = {"stale.answers-loop": {"reason": "r", "date": "d", "value": "stale: retry.plans"}}
    unchanged = [_row("stale.answers-loop", "stale: retry.plans", "stale: retry.plans", "same")]
    assert gate.acknowledge(unchanged, previous, None, "later") == previous
    # Stale in a new way: the old reason does not cover it.
    worse = [
        _row(
            "stale.answers-loop",
            "stale: retry.plans",
            "stale: answer.system, retry.plans",
            "changed",
        )
    ]
    with pytest.raises(ValueError):
        gate.acknowledge(worse, previous, None, "later")
    # Re-run and current again: the acknowledgement drops out.
    cleared = [_row("stale.answers-loop", "stale: retry.plans", "current", "changed")]
    assert gate.acknowledge(cleared, previous, None, "later") == {}


def test_known_stale_results_are_shown_on_every_run():
    rows = [_row("stale.answers-loop", "stale: retry.plans", "stale: retry.plans", "same")]
    known = {"stale.answers-loop": {"reason": "planner reworded only", "date": "2026-11-28"}}
    assert gate.failed(rows) == []
    assert "planner reworded only" in gate.markdown(rows, known)
    assert "known stale: stale.answers-loop - planner reworded only" in gate.text(rows, known)
