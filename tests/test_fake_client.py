from __future__ import annotations

from llm_reliability.config import Settings
from llm_reliability.llm import FakeLLMClient, build_client
from llm_reliability.llm.base import Message, Usage, estimate_cost


def _ask(client: FakeLLMClient, text: str):
    return client.complete([Message(role="user", content=text)])


def test_canned_response_is_deterministic():
    a = _ask(FakeLLMClient(), "what is the revenue?")
    b = _ask(FakeLLMClient(), "what is the revenue?")
    assert a.text == b.text


def test_different_inputs_give_different_responses():
    a = _ask(FakeLLMClient(), "question one")
    b = _ask(FakeLLMClient(), "question two")
    assert a.text != b.text


def test_scripted_responses_are_returned_in_order():
    # This is the shape the Phase 3 retry loop gets tested with: a critic that
    # rejects twice and then accepts makes the loop deterministic.
    client = FakeLLMClient(responses=["ungrounded", "ungrounded", "grounded"])
    assert _ask(client, "q").text == "ungrounded"
    assert _ask(client, "q").text == "ungrounded"
    assert _ask(client, "q").text == "grounded"
    # Falls back to canned once the script is exhausted.
    assert _ask(client, "q").text.startswith("[fake:")


def test_calls_are_recorded_for_assertions():
    client = FakeLLMClient()
    client.complete([Message(role="user", content="hello")], system="be terse")
    assert client.call_count == 1
    assert client.calls[0].system == "be terse"
    assert client.calls[0].messages[0].content == "hello"


def test_usage_and_cost_are_populated():
    response = _ask(FakeLLMClient(), "a reasonably long question about something")
    assert response.usage.input_tokens > 0
    assert response.usage.output_tokens > 0
    assert response.cost_usd == 0.0  # the fake model is free
    assert not response.refused


def test_cost_estimation_uses_the_pricing_table():
    usage = Usage(input_tokens=1_000_000, output_tokens=1_000_000)
    assert estimate_cost("claude-opus-5", usage) == 30.00
    assert estimate_cost("claude-haiku-4-5", usage) == 6.00


def test_cache_reads_are_cheaper_than_fresh_input():
    fresh = estimate_cost("claude-opus-5", Usage(input_tokens=1_000_000))
    cached = estimate_cost("claude-opus-5", Usage(cache_read_input_tokens=1_000_000))
    assert cached < fresh


def test_a_dated_snapshot_is_priced_as_its_alias():
    # The API reports the snapshot that served the call; an exact lookup would cost
    # every critic call at 0.0 and the budget would leak without a sign.
    usage = Usage(input_tokens=1_000_000, output_tokens=1_000_000)
    assert estimate_cost("claude-haiku-4-5-20251001", usage) == 6.00
    assert estimate_cost("claude-opus-5-20260115", usage) == 30.00
    # A prefix must end at a dash: "claude-opus-50" is not a snapshot of "claude-opus-5".
    assert estimate_cost("claude-opus-50", usage) == 0.0


def test_unknown_model_costs_zero_rather_than_crashing():
    assert estimate_cost("not-a-real-model", Usage(input_tokens=1000)) == 0.0


def test_factory_returns_fake_client_by_default():
    client = build_client(Settings(_env_file=None))
    assert isinstance(client, FakeLLMClient)
