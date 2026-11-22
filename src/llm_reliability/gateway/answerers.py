"""Things the gateway can stand in front of.

Two, on purpose. The critic loop is what this project built; a bare model call with no
documents is the control. Decision #1: if the gateway can only front this pipeline, the
layers are too coupled. In front of a bare call, the output checks are the only defence
- there are no excerpts, so any figure is uncited and any claim is unsupported.
"""

from __future__ import annotations

from ..llm.base import LLMClient, Message
from ..rag.loop import CriticLoop
from .core import AnswerOutput

BARE_SYSTEM = "Answer the user's question concisely."


class LoopAnswerer:
    """The Phase 3 critic loop: retrieve, answer, check sufficiency, retry if short."""

    def __init__(self, loop: CriticLoop) -> None:
        self._loop = loop

    def answer(self, question: str) -> AnswerOutput:
        result = self._loop.run(question)
        cost = result.first.cost_usd + result.verdict.cost_usd
        if result.retried:
            cost += result.final.cost_usd
        return AnswerOutput(
            text=result.final.text,
            evidence=[r.chunk.text for r in result.final.sources],
            cost_usd=cost,
        )


class BareModelAnswerer:
    """One model call, no retrieval, no grounding instructions."""

    def __init__(self, client: LLMClient, model: str, max_tokens: int = 4096) -> None:
        self._client = client
        self._model = model
        self._max_tokens = max_tokens

    def answer(self, question: str) -> AnswerOutput:
        response = self._client.complete(
            [Message(role="user", content=question)],
            model=self._model,
            system=BARE_SYSTEM,
            max_tokens=self._max_tokens,
        )
        return AnswerOutput(text=response.text, evidence=[], cost_usd=response.cost_usd)
