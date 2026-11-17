"""The shared evaluator's sufficiency policy, offline.

The rule tier must decide declines without spending anything; the model tier must
turn a reply into a verdict, and must refuse to decide - rather than guess - when the
reply did not finish or does not parse.
"""

from __future__ import annotations

import pytest

from llm_reliability.evaluator import Evaluator, Policy, parse_groundedness, parse_sufficiency
from llm_reliability.llm import FakeLLMClient
from llm_reliability.llm.base import LLMResponse, Message, Usage
from llm_reliability.rag.prompts import ABSTAIN_PHRASE

QUESTION = "What were Walmart's net receivables as of January 31, 2026?"
EVIDENCE = ["WALMART INC. (WMT) - 10-K\n\nReceivables from customers were $4.9 billion."]
SUBSTITUTE = "Receivables from customers were $4.9 billion [1], not total receivables."


class TruncatingClient:
    """Stops mid-reply, the way a low max_tokens does."""

    def complete(self, messages: list[Message], *, model: str, system=None, max_tokens=4096):
        return LLMResponse(text='{"verdict": "suffi', model=model, stop_reason="max_tokens")


def _evaluator(*replies: str) -> tuple[Evaluator, FakeLLMClient]:
    client = FakeLLMClient(responses=list(replies))
    return Evaluator(client, model="claude-haiku-4-5"), client


def test_a_decline_is_insufficient_by_rule_without_a_model_call():
    evaluator, client = _evaluator()
    verdict = evaluator.evaluate(
        f"{ABSTAIN_PHRASE}. No receivables total.", EVIDENCE, question=QUESTION
    )

    assert (verdict.tier, verdict.sufficient, verdict.valid) == ("rule", False, True)
    assert client.call_count == 0
    assert verdict.cost_usd == 0.0


def test_the_model_tier_catches_a_substitute_figure():
    evaluator, client = _evaluator(
        '{"verdict": "insufficient", "missing": "Walmart total receivables, net, January 31, 2026"}'
    )
    verdict = evaluator.evaluate(SUBSTITUTE, EVIDENCE, Policy.SUFFICIENCY, question=QUESTION)

    assert (verdict.tier, verdict.sufficient, verdict.valid) == ("model", False, True)
    assert "total receivables" in verdict.missing
    assert verdict.model == "claude-haiku-4-5"
    assert verdict.cost_usd > 0
    # The critic sees the question, every excerpt numbered, and the answer.
    sent = client.calls[0].messages[0].content
    assert QUESTION in sent and "[1] WALMART" in sent and SUBSTITUTE in sent


def test_the_model_tier_passes_complete_evidence():
    evaluator, _ = _evaluator('{"verdict": "sufficient", "missing": ""}')
    verdict = evaluator.evaluate(
        "Receivables were $11,172 million [1].", EVIDENCE, question=QUESTION
    )
    assert verdict.sufficient is True


def test_an_unparseable_reply_decides_nothing():
    evaluator, _ = _evaluator("I think it is probably fine.")
    verdict = evaluator.evaluate(SUBSTITUTE, EVIDENCE, question=QUESTION)
    assert (verdict.valid, verdict.sufficient) == (False, None)


def test_an_unfinished_reply_decides_nothing():
    verdict = Evaluator(TruncatingClient(), model="m").evaluate(
        SUBSTITUTE, EVIDENCE, question=QUESTION
    )
    assert (verdict.valid, verdict.sufficient) == (False, None)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"verdict": "sufficient", "missing": ""}', (True, "")),
        # The reasoning fields come first, so the verdict is decided after the comparison.
        (
            '{"asked": "WMT net receivables", "used": "receivables from customers", '
            '"verdict": "insufficient", "missing": "WMT receivables, net"}',
            (False, "WMT receivables, net"),
        ),
        ('```json\n{"verdict": "Insufficient", "missing": "x"}\n```', (False, "x")),
        ('Here: {"verdict": "insufficient", "missing": "y"} done', (False, "y")),
        ('{"verdict": "maybe"}', None),
        ("no json at all", None),
    ],
)
def test_parse_sufficiency(text: str, expected):
    assert parse_sufficiency(text) == expected


# --- groundedness --------------------------------------------------------------------


def test_a_decline_is_grounded_by_rule_without_a_model_call():
    evaluator, client = _evaluator()
    verdict = evaluator.evaluate(
        f"{ABSTAIN_PHRASE}. No total.", EVIDENCE, Policy.GROUNDEDNESS, question=QUESTION
    )
    assert (verdict.tier, verdict.grounded, verdict.passed) == ("rule", True, True)
    assert verdict.sufficient is None
    assert client.call_count == 0


def test_the_model_tier_flags_an_unsupported_figure():
    evaluator, client = _evaluator(
        '{"unsupported": "\\"$6.2 billion\\" - the excerpt says $4.9 billion", '
        '"verdict": "ungrounded"}'
    )
    verdict = evaluator.evaluate(
        "Receivables were $6.2 billion [1].", EVIDENCE, Policy.GROUNDEDNESS, question=QUESTION
    )
    assert (verdict.tier, verdict.grounded, verdict.passed, verdict.valid) == (
        "model",
        False,
        False,
        True,
    )
    assert "$6.2 billion" in verdict.unsupported
    assert verdict.sufficient is None and verdict.missing == ""
    # The groundedness prompt, not the sufficiency one, was sent.
    assert "is everything the answer states supported" in client.calls[0].system


def test_an_unparseable_groundedness_reply_decides_nothing():
    evaluator, _ = _evaluator('{"verdict": "sufficient"}')  # the wrong policy's vocabulary
    verdict = evaluator.evaluate("x [1]", EVIDENCE, Policy.GROUNDEDNESS, question=QUESTION)
    assert (verdict.valid, verdict.grounded, verdict.passed) == (False, None, None)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"unsupported": "", "verdict": "grounded"}', (True, "")),
        ('```json\n{"unsupported": "a", "verdict": "Ungrounded"}\n```', (False, "a")),
        ('{"verdict": "insufficient"}', None),
        ("nothing", None),
    ],
)
def test_parse_groundedness(text: str, expected):
    assert parse_groundedness(text) == expected


def test_a_sufficiency_verdict_passes_on_sufficient():
    evaluator, _ = _evaluator('{"verdict": "sufficient", "missing": ""}')
    verdict = evaluator.evaluate("ok [1]", EVIDENCE, question=QUESTION)
    assert verdict.passed is True and verdict.grounded is None


def test_usage_is_carried_from_the_call():
    evaluator, _ = _evaluator('{"verdict": "sufficient", "missing": ""}')
    verdict = evaluator.evaluate("ok [1]", EVIDENCE, question=QUESTION)
    assert verdict.input_tokens > 0 and verdict.output_tokens > 0
    assert isinstance(Usage(), Usage)
