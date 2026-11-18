"""`evaluate(claim, evidence, policy)`: one interface, three modes.

The critic in the Phase 3 loop (corrective), the groundedness check in the Phase 4
gateway (blocking) and the faithfulness metric in the eval harness (offline scoring)
are the same evaluator called from three places. A policy says what is being checked.

**Sufficiency** is the first policy, and the one the baseline asked for. The baseline
produced no unsupported answers: every failure lacked the evidence (decisions.md #28).
So the question that matters is not "is this grounded?" but "does the evidence contain
exactly what was asked?" Two tiers:

* **Rule, free.** An answer that declined with the prompt's phrase says outright that
  the evidence is insufficient. No model is needed to agree with it.
* **Model, cheap.** An answer that did not decline may still have substituted a nearby
  figure - a customer-receivables sub-line for total receivables - with a caveat. Only
  a reading of the question, the excerpts and the answer together catches that.

A model verdict that did not finish, or did not parse, is `valid=False` with no
decision, never a guess either way. The caller decides what an undecided check means.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from llm_reliability.evaluator.prompts import (
    GROUNDEDNESS_SYSTEM,
    SUFFICIENCY_SYSTEM,
    groundedness_message,
    sufficiency_message,
)
from llm_reliability.llm.base import LLMClient, Message
from llm_reliability.rag.prompts import ABSTAIN_PHRASE

# A verdict is a short JSON object; the ceiling leaves room for any hidden reasoning
# without paying for it, since only generated tokens are billed.
DEFAULT_MAX_TOKENS = 1024

_JSON_OBJECT = re.compile(r"\{.*?\}", re.DOTALL)


class Policy(StrEnum):
    SUFFICIENCY = "sufficiency"
    GROUNDEDNESS = "groundedness"


@dataclass(frozen=True)
class Verdict:
    """One check's outcome. Each policy reports in its own field - `sufficient` or
    `grounded` - so a saved verdict says what was asked; `passed` reads whichever applies.
    Both are None when the check did not reach a decision (`valid` is False)."""

    policy: Policy
    tier: Literal["rule", "model"]
    sufficient: bool | None = None
    missing: str = ""
    valid: bool = True
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    raw: str = ""
    grounded: bool | None = None
    unsupported: str = ""

    @property
    def passed(self) -> bool | None:
        return self.grounded if self.policy is Policy.GROUNDEDNESS else self.sufficient


def parse_sufficiency(text: str) -> tuple[bool, str] | None:
    """(sufficient, missing) from a model reply, or None if it holds no usable verdict."""
    for candidate in _JSON_OBJECT.findall(text):
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        verdict = str(data.get("verdict", "")).strip().lower()
        if verdict in ("sufficient", "insufficient"):
            return verdict == "sufficient", str(data.get("missing", "")).strip()
    return None


def parse_groundedness(text: str) -> tuple[bool, str] | None:
    """(grounded, unsupported) from a model reply, or None if it holds no usable verdict."""
    for candidate in _JSON_OBJECT.findall(text):
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        verdict = str(data.get("verdict", "")).strip().lower()
        if verdict in ("grounded", "ungrounded"):
            return verdict == "grounded", str(data.get("unsupported", "")).strip()
    return None


class Evaluator:
    def __init__(self, client: LLMClient, model: str, max_tokens: int = DEFAULT_MAX_TOKENS) -> None:
        self._client = client
        self._model = model
        self._max_tokens = max_tokens

    def evaluate(
        self,
        claim: str,
        evidence: Sequence[str],
        policy: Policy = Policy.SUFFICIENCY,
        *,
        question: str,
    ) -> Verdict:
        declined = ABSTAIN_PHRASE.lower() in claim.lower()
        if policy is Policy.SUFFICIENCY:
            if declined:
                return Verdict(policy, "rule", sufficient=False, missing=claim.strip())
            system, message, parse = SUFFICIENCY_SYSTEM, sufficiency_message, parse_sufficiency
        elif policy is Policy.GROUNDEDNESS:
            # A decline asserts nothing that needs support; it says the evidence is short.
            # Passed by rule, so the blocking check never pays to re-read a refusal.
            if declined:
                return Verdict(policy, "rule", grounded=True)
            system, message, parse = GROUNDEDNESS_SYSTEM, groundedness_message, parse_groundedness
        else:  # pragma: no cover - the enum is exhaustive
            raise NotImplementedError(f"policy {policy!r} is not built yet")

        response = self._client.complete(
            [Message(role="user", content=message(question, evidence, claim))],
            model=self._model,
            system=system,
            max_tokens=self._max_tokens,
        )
        parsed = parse(response.text) if response.stop_reason == "end_turn" else None
        passed, note = parsed if parsed else (None, "")
        outcome = (
            {"grounded": passed, "unsupported": note}
            if policy is Policy.GROUNDEDNESS
            else {"sufficient": passed, "missing": note}
        )
        return Verdict(
            policy,
            "model",
            valid=parsed is not None,
            model=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            cost_usd=response.cost_usd,
            raw=response.text,
            **outcome,
        )
