from __future__ import annotations

from pathlib import Path

import pytest

from llm_reliability.llm import CassetteClient, CassetteMiss, FakeLLMClient, cassette_key
from llm_reliability.llm.base import Message

MESSAGES = [Message(role="user", content="what was operating income in FY2023?")]


def _client(tmp_path: Path, inner=None, mode="auto") -> CassetteClient:
    return CassetteClient(inner, tmp_path / "cassettes", mode=mode)


def test_records_on_miss_then_replays_without_calling_through(tmp_path: Path):
    inner = FakeLLMClient()
    client = _client(tmp_path, inner)

    first = client.complete(MESSAGES, model="fake-model-v1")
    assert inner.call_count == 1
    assert client.misses == 1

    second = client.complete(MESSAGES, model="fake-model-v1")
    assert inner.call_count == 1, "replay must not reach the inner client"
    assert client.hits == 1
    assert second.text == first.text


def test_replayed_response_preserves_usage_and_cost(tmp_path: Path):
    client = _client(tmp_path, FakeLLMClient())
    original = client.complete(MESSAGES, model="fake-model-v1")
    replayed = _client(tmp_path).complete(MESSAGES, model="fake-model-v1")

    assert replayed.usage == original.usage
    assert replayed.cost_usd == original.cost_usd
    assert replayed.model == original.model


def test_replay_mode_raises_on_miss(tmp_path: Path):
    client = _client(tmp_path, FakeLLMClient(), mode="replay")
    with pytest.raises(CassetteMiss, match="No cassette"):
        client.complete(MESSAGES, model="fake-model-v1")


def test_miss_without_inner_client_raises(tmp_path: Path):
    with pytest.raises(CassetteMiss, match="no inner client"):
        _client(tmp_path).complete(MESSAGES, model="fake-model-v1")


def test_record_mode_always_calls_through(tmp_path: Path):
    inner = FakeLLMClient()
    client = _client(tmp_path, inner, mode="record")
    client.complete(MESSAGES, model="fake-model-v1")
    client.complete(MESSAGES, model="fake-model-v1")
    assert inner.call_count == 2


def test_hit_rate_is_tracked(tmp_path: Path):
    client = _client(tmp_path, FakeLLMClient())
    client.complete(MESSAGES, model="fake-model-v1")  # miss
    client.complete(MESSAGES, model="fake-model-v1")  # hit
    assert client.hit_rate == 0.5


def test_key_changes_when_the_prompt_changes():
    base = {"model": "m", "system": None, "messages": MESSAGES, "max_tokens": 100}
    assert cassette_key(**base) == cassette_key(**base)
    assert cassette_key(**{**base, "system": "be terse"}) != cassette_key(**base)
    assert cassette_key(**{**base, "model": "other"}) != cassette_key(**base)
    assert cassette_key(**{**base, "max_tokens": 200}) != cassette_key(**base)


def test_changed_prompt_records_fresh_rather_than_replaying_stale(tmp_path: Path):
    inner = FakeLLMClient()
    client = _client(tmp_path, inner)
    client.complete(MESSAGES, model="fake-model-v1")
    client.complete(MESSAGES, model="fake-model-v1", system="now with a system prompt")
    assert inner.call_count == 2
    assert client.misses == 2
