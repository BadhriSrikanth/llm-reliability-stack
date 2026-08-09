"""The real client. Everything else in this project talks to the interface, not to this."""

from __future__ import annotations

import logging
import time

import anthropic

from .base import LLMResponse, Message, Usage, estimate_cost

logger = logging.getLogger(__name__)

# Safety classifiers can decline a request on the current Opus generation. Opting in
# to server-side fallbacks means a declined request is re-served by a fallback model
# inside the same call instead of coming back empty. Routed by refusal category, so
# no fallback model list to maintain.
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicClient:
    """`LLMClient` backed by the Anthropic API."""

    def __init__(
        self,
        api_key: str,
        *,
        enable_refusal_fallbacks: bool = True,
    ) -> None:
        self._client = anthropic.Anthropic(api_key=api_key)
        self._fallbacks_enabled = enable_refusal_fallbacks

    def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        system: str | None = None,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        kwargs: dict[str, object] = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": [m.as_dict() for m in messages],
        }
        if system is not None:
            kwargs["system"] = system

        started = time.perf_counter()
        if self._fallbacks_enabled:
            try:
                raw = self._client.beta.messages.create(
                    betas=[FALLBACK_BETA],
                    extra_body={"fallbacks": "default"},
                    **kwargs,  # type: ignore[arg-type]
                )
            except anthropic.BadRequestError as exc:
                # If this account or SDK version does not accept the fallbacks beta,
                # degrade to the plain endpoint rather than failing every call.
                logger.warning(
                    "Refusal fallbacks rejected (%s) — retrying without them. "
                    "Set enable_refusal_fallbacks=False to silence this.",
                    exc,
                )
                self._fallbacks_enabled = False
                raw = self._client.messages.create(**kwargs)  # type: ignore[arg-type]
        else:
            raw = self._client.messages.create(**kwargs)  # type: ignore[arg-type]
        latency = time.perf_counter() - started

        text = "".join(
            block.text for block in raw.content if getattr(block, "type", None) == "text"
        )

        raw_usage = raw.usage
        usage = Usage(
            input_tokens=getattr(raw_usage, "input_tokens", 0) or 0,
            output_tokens=getattr(raw_usage, "output_tokens", 0) or 0,
            cache_read_input_tokens=getattr(raw_usage, "cache_read_input_tokens", 0) or 0,
            cache_creation_input_tokens=getattr(raw_usage, "cache_creation_input_tokens", 0) or 0,
        )

        if raw.stop_reason == "refusal":
            logger.warning("Request declined by safety classifiers (model=%s).", model)

        return LLMResponse(
            text=text,
            model=raw.model,
            usage=usage,
            cost_usd=estimate_cost(raw.model, usage),
            stop_reason=raw.stop_reason,
            latency_s=latency,
        )
