"""The single interface every model call in this project goes through.

Three implementations sit behind it: a real Anthropic client, a deterministic fake
for offline development and tests, and a record/replay cassette wrapper. See
decisions.md #7 for why the indirection exists before there is anything to point
it at.

Every response carries token counts *and* a computed cost, so cost-per-query is
collected from the first call rather than retrofitted onto the eval harness later.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

logger = logging.getLogger(__name__)

Role = Literal["user", "assistant"]

# USD per million tokens. Cache reads bill at ~0.1x input, 5-minute cache writes
# at ~1.25x. Keep this table honest — the cost metric in the eval harness is only
# as trustworthy as these numbers.
PRICING: dict[str, tuple[float, float]] = {
    "claude-opus-5": (5.00, 25.00),
    "claude-opus-4-8": (5.00, 25.00),
    "claude-sonnet-5": (3.00, 15.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-fable-5": (10.00, 50.00),
    # The fake client is free; listed so it does not trigger the unknown-model warning.
    "fake-model-v1": (0.00, 0.00),
}

# The Message Batches API bills input and output at half the normal rate.
BATCH_DISCOUNT = 0.5

CACHE_READ_MULTIPLIER = 0.1
CACHE_WRITE_MULTIPLIER = 1.25


@dataclass(frozen=True)
class Message:
    role: Role
    content: str

    def as_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_read_input_tokens
            + self.cache_creation_input_tokens
        )


@dataclass(frozen=True)
class LLMResponse:
    """One completed model call.

    `stop_reason == "refusal"` means safety classifiers declined the request; `text`
    is then empty or partial. Callers must check `stop_reason` before trusting `text`.
    """

    text: str
    model: str
    usage: Usage = field(default_factory=Usage)
    cost_usd: float = 0.0
    stop_reason: str | None = None
    latency_s: float = 0.0

    @property
    def refused(self) -> bool:
        return self.stop_reason == "refusal"


def price_for(model: str) -> tuple[float, float] | None:
    """Pricing for a model id, including a dated snapshot of a listed alias.

    The API reports the model that served the call, which can be a snapshot such as
    "claude-haiku-4-5-20251001" for a request made to "claude-haiku-4-5". An exact
    lookup would miss it and the call would be costed at 0.0 - a budget leak that
    looks like a free call. So the longest listed alias the id starts with counts.
    """
    if model in PRICING:
        return PRICING[model]
    aliases = [alias for alias in PRICING if model.startswith(alias + "-")]
    return PRICING[max(aliases, key=len)] if aliases else None


def estimate_cost(model: str, usage: Usage) -> float:
    """Cost in USD for one call. Unknown models cost 0.0 and log a warning."""
    pricing = price_for(model)
    if pricing is None:
        logger.warning(
            "No pricing entry for model %r — cost reported as 0.0. Add it to PRICING.", model
        )
        return 0.0

    input_rate, output_rate = pricing
    per_token_in = input_rate / 1_000_000
    per_token_out = output_rate / 1_000_000

    return (
        usage.input_tokens * per_token_in
        + usage.output_tokens * per_token_out
        + usage.cache_read_input_tokens * per_token_in * CACHE_READ_MULTIPLIER
        + usage.cache_creation_input_tokens * per_token_in * CACHE_WRITE_MULTIPLIER
    )


@dataclass(frozen=True)
class BatchRequest:
    """One request in a batch. `custom_id` is how its answer is found again: results come
    back in any order. Letters, digits, hyphens and underscores only, 64 at most."""

    custom_id: str
    messages: list[Message]
    model: str
    system: str | None = None
    max_tokens: int = 4096


@runtime_checkable
class BatchLLMClient(Protocol):
    """Half-price calls for work that can wait. Submitting and collecting are separate so
    that the id can be saved in between: a batch already paid for must never be lost."""

    def submit_batch(self, requests: list[BatchRequest]) -> str: ...

    def batch_results(self, batch_id: str) -> dict[str, LLMResponse]: ...


@runtime_checkable
class LLMClient(Protocol):
    """What every layer of this project depends on, and nothing more."""

    def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        system: str | None = None,
        max_tokens: int = 4096,
    ) -> LLMResponse: ...
