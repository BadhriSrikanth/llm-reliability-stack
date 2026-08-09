"""Typed settings, loaded from the environment or a local .env file."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

LLMMode = Literal["fake", "cassette", "real"]

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application settings.

    Model IDs live here rather than in call sites so that swapping models for an
    experiment is a config change, and so the generation/critic split is visible
    as configuration rather than buried in code.
    """

    anthropic_api_key: str | None = None

    # Defaults to "fake" on purpose: nothing spends money unless it was asked to.
    llm_mode: LLMMode = "fake"

    generation_model: str = "claude-opus-5"
    critic_model: str = "claude-haiku-4-5"
    judge_model: str = "claude-haiku-4-5"

    max_tokens: int = 4096
    cassette_dir: Path = Path("tests/cassettes")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def cassette_path(self) -> Path:
        """Cassette directory, resolved against the repo root when relative."""
        if self.cassette_dir.is_absolute():
            return self.cassette_dir
        return REPO_ROOT / self.cassette_dir

    def require_api_key(self) -> str:
        """Return the API key, or explain clearly why the call cannot be made."""
        if not self.anthropic_api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add a key, "
                "or set LLM_MODE=fake to run without one."
            )
        return self.anthropic_api_key


def load_settings(**overrides: object) -> Settings:
    """Build settings, with optional explicit overrides (used by tests)."""
    return Settings(**overrides)  # type: ignore[arg-type]
