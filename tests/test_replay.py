"""The replay's data: every recorded answer joined to its story, checked against the files."""

from __future__ import annotations

import re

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
    assert c["answers"] == 231
    assert c["sections"] == {
        "fixed": 51,
        "worse": 7,
        "right_first_time": 96,
        "still_failing": 47,
        "unanswerable": 30,
    }
    assert c["retried"] == 122
    assert c["searched_again"] == 140  # the 122, plus 18 searches that found nothing new
    assert c["output_check_flags"] == 0
    assert c["groundedness_recorded"] == 79
    assert c["attacks"] == 52
    assert c["end_to_end"] == 6


def test_an_unretried_answer_is_shown_once(committed):
    for r in committed["records"]:
        assert (r["final"] is None) == (r["path"] != "retried")
        # A retry that found nothing is still shown: the search happened.
        assert (r["retry"] is None) == (r["path"] == "sufficient")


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
    # The 18 the router turned away never reached a model; the other 97 declined.
    assert (rules.count("no_filing"), rules.count("declined")) == (18, 97)


def test_an_answer_made_worse_shows_the_graders_working(committed):
    """q031#3 names the right company but bounds Kroger by operating profit; the page has
    to show why that is graded wrong, or it reads as a grading error."""
    all_worse = [r for r in committed["records"] if r["section"] == "worse"]
    assert {r["question_id"] for r in all_worse} == {"q031", "q094", "q095"}
    for r in all_worse:  # each names the right company, with a neighbouring figure for one side
        assert r["grade_after"]["claimed_winner"] in ("", r["grade_after"]["expected_winner"])
        assert {f["match"] for f in r["grade_after"]["figures"]} == {"exact", "none"}
    worse = next(r for r in all_worse if r["id"] == "q031#3")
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


# --- the page -----------------------------------------------------------------------------


def test_an_answer_is_escaped_with_bold_kept_and_citations_linked():
    html = replay._text("<script>x</script> **$1 million** [2, 3] and [4]", "q1-1-final")
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert "<strong>$1 million</strong>" in html
    for n in (2, 3, 4):
        assert f'<a href="#q1-1-final-{n}">{n}</a>' in html


def test_an_answer_holding_a_table_keeps_its_layout():
    assert 'class="answer table"' in replay._text("| a | b |\n| 1 | 2 |")
    assert 'class="answer"' in replay._text("no table here")


@pytest.fixture(scope="module")
def page(committed):
    return replay.render(committed)


def test_excerpt_text_is_escaped(committed):
    first = next(iter(committed["chunks"]))
    hostile = {**committed["chunks"][first], "text": "</div><script>alert(1)</script>"}
    html = replay.render({**committed, "chunks": {**committed["chunks"], first: hostile}})
    assert "<script>alert" not in html
    assert "&lt;/div&gt;&lt;script&gt;alert(1)&lt;/script&gt;" in html


def test_every_link_on_the_page_lands_somewhere(page):
    ids = set(re.findall(r' id="([^"]+)"', page))
    targets = set(re.findall(r'href="#([^"]+)"', page))
    assert targets and not targets - ids


def test_every_answer_has_its_own_link_and_one_is_open(page):
    assert len(re.findall(r'<details class="case" id="q\d+-\d"', page)) == 231
    assert re.findall(r'<details class="case" id="([^"]+)" open>', page) == ["q002-1"]


def test_the_page_quotes_the_counts_it_was_built_from(page):
    for title, n in (
        ("Fixed by the loop", 51),
        ("Made worse by the loop", 7),
        ("Right the first time", 96),
        ("Still failing", 47),
        ("Unanswerable, and declined", 30),
    ):
        assert f"<h2>{title} ({n})</h2>" in page
    assert "got 47 right" in page


def test_unseen_questions_are_marked(page):
    assert page.count(", unseen question</span>") == 114


def test_the_page_never_claims_a_person_read_anything(page):
    """The hand-reads were done during development, not by the repository owner. Only the
    page's own words are checked: filing text says "Human Capital", and that's fine."""
    quoted = r'<div class="(?:excerpt|answer[^"]*)">.*?</div>|<td class="atext">.*?</td>'
    own_words = re.sub(quoted, "", page, flags=re.DOTALL)
    assert "Human Capital" in page and "Human Capital" not in own_words
    assert not re.search(r"\b(a person|human)\b", own_words, re.IGNORECASE)


def test_the_committed_page_is_what_the_files_produce(page):
    assert replay.PAGE.read_text(encoding="utf-8").replace("\r\n", "\n") == page


def test_a_changed_or_missing_page_is_stale(monkeypatch, tmp_path):
    monkeypatch.setattr(replay, "build", lambda settings: "<p>page</p>")
    target = tmp_path / "replay.html"
    assert not replay.is_current(None, target)
    replay.write(None, target)
    assert replay.is_current(None, target)
    target.write_text("<p>page, edited</p>", encoding="utf-8")
    assert not replay.is_current(None, target)
