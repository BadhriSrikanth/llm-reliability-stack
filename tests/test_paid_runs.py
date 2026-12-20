"""Guards on runs that cost money: half-price batches, journals, parts and merges.

Each test is a way to lose money or results: paying twice after a crash, sending a batch
past the cap, writing over the frozen files, or merging runs that aren't comparable.
"""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest

from llm_reliability.config import load_settings
from llm_reliability.evals import contamination, merge_parts, staleness
from llm_reliability.evals.contamination import RawAnswer, collect_batched
from llm_reliability.evals.golden import GoldenQuestion
from llm_reliability.evals.paid import Journal, part_path, refuse_overwrite
from llm_reliability.evals.run_answer_eval import take_part
from llm_reliability.llm import FakeLLMClient
from llm_reliability.llm.anthropic_client import AnthropicClient
from llm_reliability.llm.base import BatchRequest, Message, Usage, estimate_cost

MODEL = "claude-opus-5"
QUESTIONS = [
    GoldenQuestion(id=f"q{n:03d}", question=f"Question {n}?", category="lookup", answerable=False)
    for n in (56, 57)
]


# --- the Batch API call --------------------------------------------------------------


def _client(entries, statuses=("ended",)) -> tuple[AnthropicClient, list]:
    """The real client with its SDK object replaced: no key is used, no network touched."""
    sent: list = []
    states = iter(statuses)

    def create(requests):
        sent.extend(requests)
        return SimpleNamespace(id="batch_1")

    client = AnthropicClient("not-a-key")
    client._client = SimpleNamespace(
        messages=SimpleNamespace(
            batches=SimpleNamespace(
                create=create,
                retrieve=lambda _id: SimpleNamespace(processing_status=next(states)),
                results=lambda _id: iter(entries),
            )
        )
    )
    return client, sent


def _succeeded(custom_id: str):
    message = SimpleNamespace(
        content=[SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text="Hello")],
        usage=SimpleNamespace(input_tokens=1000, output_tokens=200),
        model=MODEL,
        stop_reason="end_turn",
    )
    return SimpleNamespace(
        custom_id=custom_id, result=SimpleNamespace(type="succeeded", message=message)
    )


def test_a_batched_answer_is_costed_at_half_price():
    client, sent = _client([_succeeded("q056-1")], statuses=("in_progress", "ended"))
    batch = client.submit_batch(
        [BatchRequest("q056-1", [Message("user", "Hi")], MODEL, "Be brief")]
    )
    answer = client.batch_results(batch, poll_s=0)["q056-1"]
    assert answer.text == "Hello" and answer.stop_reason == "end_turn"
    assert answer.cost_usd == estimate_cost(MODEL, Usage(1000, 200)) / 2 > 0
    assert sent[0]["params"]["system"] == "Be brief"
    assert "fallbacks" not in sent[0]["params"]


def test_a_request_that_never_ran_is_not_an_answer():
    entry = SimpleNamespace(custom_id="q056-1", result=SimpleNamespace(type="expired"))
    client, _ = _client([entry])
    answer = client.batch_results("batch_1")["q056-1"]
    assert (answer.text, answer.stop_reason, answer.cost_usd) == ("", "batch_expired", 0.0)
    assert not contamination._raw("q056", 1, answer).valid


# --- never paying twice --------------------------------------------------------------


def _ask(client, journal, done=(), cap=10.0, per_call=0.01):
    return collect_batched(client, QUESTIONS, MODEL, 3, 16_000, list(done), journal, cap, per_call)


def test_every_question_and_run_comes_back_in_order(tmp_path):
    answers = _ask(FakeLLMClient(), Journal(tmp_path / "out.json"))
    assert [(a.question_id, a.run) for a in answers] == [
        (q, r) for q in ("q056", "q057") for r in (1, 2, 3)
    ]


def test_a_crash_while_waiting_collects_the_same_batch(tmp_path):
    journal, client = Journal(tmp_path / "out.json"), FakeLLMClient()
    working = client.batch_results

    def dies(_batch_id):
        raise ConnectionError("network down")

    client.batch_results = dies
    with pytest.raises(ConnectionError):
        _ask(client, journal)
    client.batch_results = working
    assert len(_ask(client, journal)) == 6
    assert len(client.batches) == 1  # nothing was sent, or paid for, a second time


def test_a_pilots_answers_are_not_bought_again(tmp_path):
    journal, client = Journal(tmp_path / "out.json"), FakeLLMClient()
    pilot = collect_batched(client, QUESTIONS[:1], MODEL, 3, 16_000, [], journal, 10.0, 0.01)
    _ask(client, journal, done=pilot)
    second = client.batches["fake-batch-2"]
    assert [r.custom_id for r in second] == ["q057-1", "q057-2", "q057-3"]


def test_a_batch_that_should_pass_the_cap_is_not_sent(tmp_path):
    client = FakeLLMClient()
    with pytest.raises(SystemExit, match="stopped before sending"):
        _ask(client, Journal(tmp_path / "out.json"), cap=0.05, per_call=0.01)
    assert not client.batches


def test_a_half_written_last_line_is_dropped_and_written_over(tmp_path):
    journal = Journal(tmp_path / "out.json")
    journal.add({"n": 1})
    with journal.path.open("ab") as f:
        f.write(b'{"n": 2, "te')
    assert journal.load() == [{"n": 1}]
    journal.add({"n": 3})
    assert journal.load() == [{"n": 1}, {"n": 3}]


def test_damage_anywhere_else_is_an_error(tmp_path):
    journal = Journal(tmp_path / "out.json")
    journal.path.write_text('{"n": 1\n{"n": 2}\n', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        journal.load()


# --- never writing over results ------------------------------------------------------


def test_a_part_has_its_own_file_and_a_paid_file_is_not_replaced(tmp_path):
    main = tmp_path / "answers-baseline-x.json"
    assert part_path(main, "unseen").name == "answers-baseline-x-unseen.json"
    assert part_path(main, None) == main
    refuse_overwrite(main)
    main.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="already holds paid results"):
        refuse_overwrite(main)


def test_a_question_not_through_the_knowledge_check_is_not_asked(tmp_path):
    checked = tmp_path / "contamination.json"
    checked.write_text(json.dumps({"verdicts": [{"id": "q056"}]}), encoding="utf-8")
    assert take_part(QUESTIONS, None, checked) == QUESTIONS
    assert take_part(QUESTIONS[:1], "unseen", checked) == QUESTIONS[:1]
    with pytest.raises(SystemExit, match="q057"):
        take_part(QUESTIONS, "unseen", checked)


# --- merging -------------------------------------------------------------------------


SETTINGS = load_settings()


@pytest.fixture(scope="module")
def baseline():
    path = staleness.paid_result("answers-baseline").path(SETTINGS)
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def halves(baseline, monkeypatch):
    """The committed baseline cut in two, as if its questions had been run on two days."""
    monkeypatch.setattr(merge_parts, "out_of_date", lambda *_: [])
    ids = baseline["question_ids"]
    first = set(ids[: len(ids) // 2])

    def half(keep):
        return copy.deepcopy(
            baseline
            | {
                "question_ids": [i for i in ids if (i in first) is keep],
                "answers": [a for a in baseline["answers"] if (a["question_id"] in first) is keep],
            }
        )

    return half(True), half(False)


def test_two_halves_merge_back_into_the_whole(baseline, halves):
    assert merge_parts.problems("answers-baseline", SETTINGS, *halves) == []
    merged = merge_parts.merge_baseline(*halves)
    assert sorted(merged["question_ids"]) == sorted(baseline["question_ids"])
    assert len(merged["answers"]) == len(baseline["answers"])
    assert merged["cost"] == pytest.approx(baseline["cost"], rel=1e-4)


@pytest.mark.parametrize(
    ("change", "complaint"),
    [
        (lambda p: p.update(model="claude-opus-9"), "model differs"),
        (lambda p: p.update(system_prompt="Guess."), "system_prompt differs"),
        (lambda p: p.update(aborted="spend passed the cap"), "stopped early"),
        (lambda p: p["answers"][0].update(stop_reason="max_tokens"), "did not finish"),
    ],
)
def test_runs_that_are_not_comparable_are_refused(halves, change, complaint):
    main, part = halves
    called = next(a for a in part["answers"] if a["model_called"])
    part["answers"].remove(called)
    part["answers"].insert(0, called)
    change(part)
    assert any(
        complaint in p for p in merge_parts.problems("answers-baseline", SETTINGS, main, part)
    )


def test_the_same_answer_twice_is_refused(halves):
    main, _ = halves
    found = merge_parts.problems("answers-baseline", SETTINGS, main, copy.deepcopy(main))
    assert any("in both files" in p for p in found)


def test_a_merge_gets_no_fingerprint_if_a_source_is_stale(monkeypatch):
    path = staleness.paid_result("contamination").path(SETTINGS)
    saved = json.loads(path.read_text(encoding="utf-8"))
    stale = copy.deepcopy(saved)
    stale["fingerprint"]["parts"]["answer.system"] = "another prompt"
    merged = staleness.merged_fingerprint
    assert merged("contamination", SETTINGS, [saved, stale], saved) is None
    assert merged("contamination", SETTINGS, [saved, saved], saved)["parts"]


def test_raw_answers_survive_the_journal(tmp_path):
    from dataclasses import asdict

    journal = Journal(tmp_path / "out.json")
    answer = RawAnswer("q056", 1, "Résumé — $1", MODEL, 1, 2, 0.1, "end_turn")
    journal.add({"answer": asdict(answer)})
    assert RawAnswer(**journal.load()[0]["answer"]) == answer
