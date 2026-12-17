"""The replay's data: every recorded answer joined to its story, checked against the files."""

from __future__ import annotations

import pytest

from llm_reliability.evals import replay


@pytest.mark.parametrize(
    ("answerable", "before", "after", "expected"),
    [
        (True, "abstained", "correct", "fixed"),
        (True, "wrong", "correct", "fixed"),
        (True, "near", "correct", "fixed"),
        (True, "abstained", "wrong", "worse"),
        (True, "correct", "abstained", "worse"),
        (True, "correct", "correct", "right_first_time"),
        (True, "abstained", "abstained", "still_failing"),
        (True, "wrong", "abstained", "still_failing"),
        (False, "abstained_model", "abstained_model", "unanswerable"),
        (False, "abstained_model", "answered", "unanswerable"),
    ],
)
def test_each_answer_lands_in_one_section(answerable, before, after, expected):
    assert replay.section(answerable, before, after) == expected


def test_the_critics_own_words_come_from_its_reply():
    raw = '```json\n{"asked": "total assets", "used": "$1 [2]", "verdict": "sufficient"}\n```'
    assert replay._reply_fields(raw) == {"asked": "total assets", "used": "$1 [2]"}
    assert replay._reply_fields("no json { here") == {"asked": "", "used": ""}


def test_an_excerpt_is_stored_once_and_must_not_disagree_with_itself():
    chunks = replay.Chunks()
    e = {"doc_id": "WMT-10K-2026", "char_start": 10, "char_end": 20, "source_text": "abc"}
    first = chunks.add([{**e, "cited": True}])
    second = chunks.add([e])
    assert first == [{"id": "WMT-10K-2026:10", "cited": True}]
    assert second == [{"id": "WMT-10K-2026:10", "cited": False}]
    assert len(chunks.by_id) == 1
    with pytest.raises(ValueError, match="two different texts"):
        chunks.add([{**e, "source_text": "abd"}])


@pytest.fixture(scope="module")
def committed():
    from llm_reliability.config import load_settings

    return replay.collect(load_settings())


def test_the_committed_results_replay_in_full(committed):
    """The counts the README and the dashboard quote, reached by a different road."""
    c = replay.counts(committed)
    assert c["answers"] == 117
    assert c["sections"] == {
        "fixed": 21,
        "worse": 1,
        "right_first_time": 57,
        "still_failing": 8,
        "unanswerable": 30,
    }
    assert c["retried"] == 44
    assert c["output_check_flags"] == 0
    assert c["groundedness_recorded"] == 79
    assert c["attacks"] == 52
    assert c["end_to_end"] == 6


def test_an_unretried_answer_is_shown_once(committed):
    for r in committed["records"]:
        assert (r["retry"] is None) == (r["final"] is None) == (r["path"] != "retried")


def test_every_excerpt_an_answer_refers_to_is_stored(committed):
    for r in committed["records"]:
        for answer in (r["first"], r["final"]):
            for ref in (answer or {}).get("excerpts", []):
                assert ref["id"] in committed["chunks"]


def test_a_rule_verdict_is_never_shown_as_a_model_judgement(committed):
    for r in committed["records"]:
        critic = r["critic"]
        assert (critic["tier"] == "model") == bool(critic["model"])
        if critic["tier"] == "rule":
            assert critic["sufficient"] is False and not (critic["asked"] or critic["missing"])
    rules = [r["critic"]["rule"] for r in committed["records"] if r["critic"]["tier"] == "rule"]
    # The 18 the router turned away never reached a model; the other 35 declined.
    assert (rules.count("no_filing"), rules.count("declined")) == (18, 35)


def test_the_answer_made_worse_shows_the_graders_working(committed):
    """q031#3 names the right company but bounds Kroger by operating profit; the page has
    to show why that is graded wrong, or it reads as a grading error."""
    (worse,) = [r for r in committed["records"] if r["section"] == "worse"]
    assert worse["id"] == "q031#3"
    figures = {f["group"]: f for f in worse["grade_after"]["figures"]}
    assert figures["target_net_earnings"]["match"] == "exact"
    assert figures["kroger_net_earnings"]["match"] == "none"
    assert worse["groundedness"]["grounded"] is False
    assert worse["groundedness"]["hand_read"]["correct_flag"] is True


def test_haikus_flags_carry_their_hand_read(committed):
    flagged = [
        r for r in committed["records"] if r["groundedness"] and not r["groundedness"]["grounded"]
    ]
    assert len(flagged) == 7
    assert all(r["groundedness"]["hand_read"] for r in flagged)
