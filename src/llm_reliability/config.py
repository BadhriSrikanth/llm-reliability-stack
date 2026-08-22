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

    # Corpus. SEC requires a User-Agent naming the requester and a contact email;
    # requests without one are refused.
    edgar_user_agent: str = ""
    corpus_tickers: str = "WMT,TGT,COST,KR"
    corpus_years: int = 3
    data_dir: Path = Path("data")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @staticmethod
    def _resolve(path: Path) -> Path:
        return path if path.is_absolute() else REPO_ROOT / path

    @property
    def cassette_path(self) -> Path:
        """Cassette directory, resolved against the repo root when relative."""
        return self._resolve(self.cassette_dir)

    @property
    def data_path(self) -> Path:
        return self._resolve(self.data_dir)

    @property
    def raw_path(self) -> Path:
        """Cached filing HTML. Gitignored — reproduced by `rag.fetch`."""
        return self.data_path / "raw"

    @property
    def corpus_path(self) -> Path:
        """Extracted text plus the manifest that pins which filings are in use."""
        return self.data_path / "corpus"

    @property
    def chroma_path(self) -> Path:
        """Local vector database. Gitignored — rebuilt by `rag.ingest`."""
        return self.data_path / "chroma"

    @property
    def tickers(self) -> list[str]:
        return [t.strip().upper() for t in self.corpus_tickers.split(",") if t.strip()]

    def require_edgar_user_agent(self) -> str:
        if not self.edgar_user_agent or "@" not in self.edgar_user_agent:
            raise RuntimeError(
                "EDGAR_USER_AGENT must name you and a contact email, "
                'e.g. "Jane Doe jane@example.com". SEC refuses requests without it. '
                "Set it in .env."
            )
        return self.edgar_user_agent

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
