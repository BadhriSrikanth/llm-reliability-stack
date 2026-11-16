"""The baseline RAG pipeline: retrieve, then generate. Linear, on purpose.

No critic, no retry, no reformulation. This is the thing Phase 3 has to beat, and
it only means something if it is a fair fight — so it gets a decent embedding
model, sensible chunking, the full Phase 2c retrieval stack (see `stack.py`), and a
prompt that properly instructs grounding and citation. What it does *not* get is
any verification that the model complied.

Every answer carries its retrieved sources, token usage, cost and a latency
breakdown. Phase 2 reads those directly rather than re-deriving them, which is why
they are collected from the first call rather than added when the eval harness
needs them.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

from ..llm.base import LLMClient, Message, Usage
from .prompts import ABSTAIN_PHRASE, SYSTEM_PROMPT, build_user_message
from .retrieval import DEFAULT_K, SearchBackend
from .store import SearchResult

logger = logging.getLogger(__name__)

_CITATION = re.compile(r"\[([\d,\s]+)\]")


def parse_citations(text: str) -> set[int]:
    """Excerpt numbers a text cites, e.g. {1, 3} from "[1]" and "[2, 3]". Shared by the
    pipeline's answers and the gateway's citation check, so the two cannot disagree."""
    found: set[int] = set()
    for group in _CITATION.findall(text):
        for part in group.split(","):
            if part.strip().isdigit():
                found.add(int(part.strip()))
    return found


@dataclass(frozen=True)
class Answer:
    question: str
    text: str
    sources: list[SearchResult] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    cost_usd: float = 0.0
    retrieval_s: float = 0.0
    generation_s: float = 0.0
    model: str = ""
    stop_reason: str | None = None
    # False when retrieval came back empty and the pipeline declined on its own. Set
    # here rather than inferred later, because the eval credits those abstentions to
    # the router, not the model.
    model_called: bool = True

    @property
    def total_s(self) -> float:
        return self.retrieval_s + self.generation_s

    @property
    def abstained(self) -> bool:
        """Whether the model declined to answer for lack of evidence.

        Matched on the exact phrase the system prompt specifies. Crude, and
        adequate for a baseline — Phase 2 measures abstention properly against
        questions that are known to be unanswerable.
        """
        return ABSTAIN_PHRASE.lower() in self.text.lower()

    @property
    def cited_indices(self) -> set[int]:
        """Excerpt numbers the answer cites, e.g. {1, 3} from "[1]" and "[2, 3]"."""
        return parse_citations(self.text)


class BaselineRAG:
    def __init__(
        self,
        retriever: SearchBackend,
        client: LLMClient,
        model: str,
        max_tokens: int = 4096,
    ) -> None:
        self._retriever = retriever
        self._client = client
        self._model = model
        self._max_tokens = max_tokens

    def ask(
        self,
        question: str,
        k: int = DEFAULT_K,
        where: dict[str, Any] | None = None,
    ) -> Answer:
        retrieval = self._retriever.search(question, k=k, where=where)
        return self.answer(question, retrieval.results, retrieval_s=retrieval.latency_s)

    @property
    def retriever(self) -> SearchBackend:
        return self._retriever

    def answer(
        self, question: str, results: list[SearchResult], retrieval_s: float = 0.0
    ) -> Answer:
        """Answer from excerpts already in hand: the generation half of `ask`, also used
        by the Phase 3 loop to answer again from a first pass plus a retry."""
        # Nothing retrieved means nothing to ground an answer in. Calling the
        # model here would invite exactly the behaviour the system exists to
        # prevent, and would cost money to do it.
        if not results:
            logger.info("no chunks retrieved for %r; abstaining without a model call", question)
            return Answer(
                question=question,
                text=f"{ABSTAIN_PHRASE} — no relevant excerpts were found in the corpus.",
                retrieval_s=retrieval_s,
                model_called=False,
            )

        started = time.perf_counter()
        response = self._client.complete(
            [Message(role="user", content=build_user_message(question, results))],
            model=self._model,
            system=SYSTEM_PROMPT,
            max_tokens=self._max_tokens,
        )
        generation_s = time.perf_counter() - started

        return Answer(
            question=question,
            text=response.text,
            sources=list(results),
            usage=response.usage,
            cost_usd=response.cost_usd,
            retrieval_s=retrieval_s,
            generation_s=generation_s,
            model=response.model,
            stop_reason=response.stop_reason,
        )
