from __future__ import annotations

import pytest

from llm_reliability.config import Settings, load_settings


def test_defaults_are_safe_and_offline():
    settings = Settings(_env_file=None)
    # Nothing spends money unless explicitly asked to.
    assert settings.llm_mode == "fake"
    assert settings.anthropic_api_key is None


def test_model_split_defaults():
    settings = Settings(_env_file=None)
    assert settings.generation_model == "claude-opus-5"
    assert settings.critic_model == "claude-haiku-4-5"
    assert settings.judge_model == settings.critic_model


def test_env_overrides_defaults(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GENERATION_MODEL", "claude-sonnet-5")
    monkeypatch.setenv("LLM_MODE", "cassette")
    settings = Settings(_env_file=None)
    assert settings.generation_model == "claude-sonnet-5"
    assert settings.llm_mode == "cassette"


def test_explicit_overrides_win():
    settings = load_settings(critic_model="claude-sonnet-5")
    assert settings.critic_model == "claude-sonnet-5"


def test_require_api_key_explains_itself():
    settings = Settings(_env_file=None)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        settings.require_api_key()


def test_relative_cassette_dir_resolves_against_repo_root():
    settings = Settings(_env_file=None)
    assert settings.cassette_path.is_absolute()
    assert settings.cassette_path.name == "cassettes"
