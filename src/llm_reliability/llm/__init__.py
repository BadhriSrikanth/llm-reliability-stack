"""Model access. One interface, three implementations, one factory."""

from __future__ import annotations

from ..config import Settings, load_settings
from .base import (
    PRICING,
    LLMClient,
    LLMResponse,
    Message,
    Usage,
    estimate_cost,
)
from .cassette import CassetteClient, CassetteMiss, cassette_key
from .fake import FakeLLMClient

__all__ = [
    "PRICING",
    "CassetteClient",
    "CassetteMiss",
    "FakeLLMClient",
    "LLMClient",
    "LLMResponse",
    "Message",
    "Usage",
    "build_client",
    "cassette_key",
    "estimate_cost",
]


def build_client(settings: Settings | None = None) -> LLMClient:
    """Return the client the current configuration asks for.

    `LLM_MODE=fake` is the default, so a fresh checkout runs — and its tests pass —
    with no API key and no spend.
    """
    settings = settings or load_settings()

    if settings.llm_mode == "fake":
        return FakeLLMClient()

    if settings.llm_mode == "real":
        from .anthropic_client import AnthropicClient

        return AnthropicClient(settings.require_api_key())

    if settings.llm_mode == "cassette":
        inner: LLMClient | None = None
        if settings.anthropic_api_key:
            from .anthropic_client import AnthropicClient

            inner = AnthropicClient(settings.anthropic_api_key)
        return CassetteClient(inner, settings.cassette_path, mode="auto")

    raise ValueError(f"Unknown LLM_MODE: {settings.llm_mode!r}")
