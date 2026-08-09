"""A deterministic offline client.

Two modes, both useful:

* **Canned** — the default. The reply is derived from a hash of the request, so it
  is stable across runs but different for different inputs. Enough to exercise
  plumbing without a network call.
* **Scripted** — hand it a list of replies and it returns them in order. This is
  how the Phase 3 retry/abstain logic gets tested: a critic that returns
  "ungrounded, ungrounded, grounded" makes the loop deterministic in a way a real
  model never could be.

Every call is recorded on `.calls`, so tests can assert on what was actually asked.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from .base import LLMResponse, Message, Usage, estimate_cost

FAKE_MODEL = "fake-model-v1"


@dataclass
class RecordedCall:
    messages: list[Message]
    model: str
    system: str | None
    max_tokens: int


def _approx_tokens(text: str) -> int:
    """Rough token estimate. Good enough for a fake; never used for real billing."""
    return max(1, len(text) // 4)


class FakeLLMClient:
    """Offline `LLMClient`. No network, no cost, no API key."""

    def __init__(self, responses: list[str] | None = None) -> None:
        self._scripted: list[str] = list(responses or [])
        self.calls: list[RecordedCall] = []

    @property
    def call_count(self) -> int:
        return len(self.calls)

    def queue(self, *responses: str) -> None:
        """Append scripted replies, consumed in order before falling back to canned."""
        self._scripted.extend(responses)

    def complete(
        self,
        messages: list[Message],
        *,
        model: str = FAKE_MODEL,
        system: str | None = None,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        self.calls.append(
            RecordedCall(messages=list(messages), model=model, system=system, max_tokens=max_tokens)
        )

        if self._scripted:
            text = self._scripted.pop(0)
        else:
            text = self._canned(messages, system)

        prompt_text = (system or "") + "".join(m.content for m in messages)
        usage = Usage(
            input_tokens=_approx_tokens(prompt_text),
            output_tokens=_approx_tokens(text),
        )

        return LLMResponse(
            text=text,
            model=model,
            usage=usage,
            cost_usd=estimate_cost(model, usage),
            stop_reason="end_turn",
            latency_s=0.0,
        )

    @staticmethod
    def _canned(messages: list[Message], system: str | None) -> str:
        payload = "\n".join([system or "", *(f"{m.role}:{m.content}" for m in messages)])
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
        last_user = next(
            (m.content for m in reversed(messages) if m.role == "user"), "(no user message)"
        )
        preview = last_user[:80].replace("\n", " ")
        return f"[fake:{digest}] canned response to: {preview}"
