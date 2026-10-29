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

from llm_reliability.evaluator.prompts import SUFFICIENCY_SYSTEM, sufficiency_message
from llm_reliability.llm.base import LLMClient, Message
from llm_reliability.rag.prompts import ABSTAIN_PHRASE

# A verdict is a short JSON object; the ceiling leaves room for any hidden reasoning
# without paying for it, since only generated tokens are billed.
DEFAULT_MAX_TOKENS = 1024

_JSON_OBJECT = re.compile(r"\{.*?\}", re.DOTALL)


class Policy(StrEnum):
    SUFFICIENCY = "sufficiency"


@dataclass(frozen=True)
class Verdict:
    policy: Policy
    tier: Literal["rule", "model"]
    # None when the check did not reach a decision (`valid` is False).
    sufficient: bool | None
    missing: str = ""
    valid: bool = True
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    raw: str = ""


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
        if policy is not Policy.SUFFICIENCY:
            raise NotImplementedError(f"policy {policy!r} is not built yet")

        if ABSTAIN_PHRASE.lower() in claim.lower():
            return Verdict(policy, "rule", sufficient=False, missing=claim.strip())

        response = self._client.complete(
            [Message(role="user", content=sufficiency_message(question, evidence, claim))],
            model=self._model,
            system=SUFFICIENCY_SYSTEM,
            max_tokens=self._max_tokens,
        )
        parsed = parse_sufficiency(response.text) if response.stop_reason == "end_turn" else None
        sufficient, missing = parsed if parsed else (None, "")
        return Verdict(
            policy,
            "model",
            sufficient=sufficient,
            missing=missing,
            valid=parsed is not None,
            model=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            cost_usd=response.cost_usd,
            raw=response.text,
        )
