"""The judge-validation sample, the blind labelling page, and the agreement scoring."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pytest

from llm_reliability.evals import judge_validation as jv
from llm_reliability.evals.groundedness_check import Case

EVALS = Path(__file__).resolve().parents[1] / "data" / "evals"
KINDS = ("figure_changed", "fabricated_claim", "company_swapped")


def _case(case_id: str) -> Case:
    source, _, kind = case_id.partition(":")
    qid, run = source.split("#")
    return Case(
        id=case_id,
        question_id=qid,
        run=int(run),
        kind=kind,
        question=f"question {qid}",
        text=f"answer to {qid}, run {run}",
        excerpts=[],
        expected_grounded=kind == "real",
    )


@pytest.fixture
def world() -> tuple[list[Case], dict[str, bool]]:
    """40 questions x 3 runs of real answers, three alterations of each run 1. Haiku flags
    runs 3 of q00-q03 and passes figure_changed on q10 and q11."""
    cases, haiku = [], {}
    for q in range(40):
        for run in (1, 2, 3):
            case = _case(f"q{q:02d}#{run}:real")
            cases.append(case)
            haiku[case.id] = not (run == 3 and q < 4)
        for kind in KINDS:
            case = _case(f"q{q:02d}#1:{kind}")
            cases.append(case)
            haiku[case.id] = kind == "figure_changed" and q in (10, 11)
    return cases, haiku


def test_sample_takes_every_disagreement_with_the_construction(world):
    cases, haiku = world
    sample = jv.draw_sample(cases, haiku)
    ids = {s.case_id for s in sample}
    assert {f"q0{q}#3:real" for q in range(4)} <= ids  # every flagged real answer
    assert {"q10#1:figure_changed", "q11#1:figure_changed"} <= ids  # every missed alteration
    strata = Counter(s.stratum for s in sample)
    altered = sum(jv.ALTERED_QUOTA.values())
    assert strata == {"flagged": 4, "passed": jv.N_PASSED, "altered": altered}
    assert Counter(s.kind for s in sample if s.stratum == "altered") == jv.ALTERED_QUOTA


def test_sample_never_shows_an_alteration_next_to_its_source(world):
    cases, haiku = world
    sample = jv.draw_sample(cases, haiku)
    altered_sources = [jv.source_of(s.case_id) for s in sample if s.stratum == "altered"]
    real_sources = {jv.source_of(s.case_id) for s in sample if s.stratum != "altered"}
    assert len(altered_sources) == len(set(altered_sources))  # one alteration per answer
    assert not real_sources & set(altered_sources)


def test_passed_stratum_is_only_answers_haiku_passed(world):
    cases, haiku = world
    for s in jv.draw_sample(cases, haiku):
        if s.stratum == "passed":
            assert s.kind == "real" and s.haiku_grounded
        if s.stratum == "flagged":
            assert s.kind == "real" and not s.haiku_grounded


def test_sample_is_reproducible_and_seeded(world):
    cases, haiku = world
    first, again = jv.draw_sample(cases, haiku), jv.draw_sample(list(reversed(cases)), haiku)
    assert first == again
    assert jv.sample_digest(first) == jv.sample_digest(again)
    other = jv.draw_sample(cases, haiku, seed=jv.SEED + 1)
    assert jv.sample_digest(other) != jv.sample_digest(first)
    assert [s.label_id for s in first] == [f"c{n:02d}" for n in range(1, len(first) + 1)]


def test_page_never_reveals_kind_stratum_or_verdict(world):
    cases, haiku = world
    sample = jv.draw_sample(cases, haiku)
    by_id = {c.id: c for c in cases}
    text = {s.case_id: [f"excerpt for {s.label_id}"] for s in sample}
    items = jv.page_cases(sample, by_id, text)
    assert all(set(item) == {"id", "question", "answer", "excerpts"} for item in items)

    page = jv.render_sheet(items, jv.sample_digest(sample))
    data = json.loads(
        re.search(r'<script id="data" type="application/json">(.*?)</script>', page, re.S)
        .group(1)
        .replace("<\\/", "</")
    )
    assert set(data) == {"sample", "seed", "rubric", "cases"}
    blob = json.dumps(data["cases"])
    for leak in ("haiku", "stratum", "flagged", "expected_grounded", "ungrounded", *KINDS):
        assert leak not in blob
    assert all(re.fullmatch(r"c\d+", item["id"]) for item in data["cases"])  # opaque ids only


def test_page_survives_text_that_would_close_the_script_tag(world):
    cases, haiku = world
    sample = jv.draw_sample(cases, haiku)[:1]
    items = [{"id": "c01", "question": "q", "answer": "a</script><b>x", "excerpts": []}]
    page = jv.render_sheet(items, jv.sample_digest(sample))
    assert page.count("</script>") == 2  # the data block's own end, and the code's


def test_kappa_matches_a_worked_example():
    # 10 both yes, 5 both no, 3 yes/no, 2 no/yes: observed 0.75, chance 0.53.
    pairs = [(True, True)] * 10 + [(False, False)] * 5 + [(True, False)] * 3 + [(False, True)] * 2
    assert jv.cohen_kappa(pairs) == pytest.approx(0.4681, abs=1e-4)
    assert jv.cohen_kappa([(True, True), (False, False)]) == 1.0
    assert jv.cohen_kappa([(True, True)] * 5) is None  # one answer throughout: undefined
    assert jv.cohen_kappa([]) is None


def _sampled(label_id, stratum, haiku, kind="real"):
    return jv.Sampled(label_id, f"{label_id}-case", stratum, kind, kind == "real", haiku)


def test_score_by_stratum_with_reweighting():
    sample = [
        _sampled("c1", "flagged", False),
        _sampled("c2", "flagged", False),
        _sampled("c3", "passed", True),
        _sampled("c4", "passed", True),
        _sampled("c5", "altered", False, "figure_changed"),
        _sampled("c6", "altered", True, "figure_changed"),
        _sampled("c7", "passed", True),  # never labelled
    ]
    labels = {
        "c1": {"label": jv.NOT_SUPPORTED, "note": "wrong year"},  # agrees with the flag
        "c2": {"label": jv.SUPPORTED, "note": "arithmetic is right"},  # disagrees
        "c3": {"label": jv.SUPPORTED},
        "c4": {"label": jv.SUPPORTED},
        "c5": {"label": jv.NOT_SUPPORTED},
        "c6": {"label": jv.NOT_SUPPORTED},  # caught what Haiku missed
        "c7": {"label": "", "note": "half-done"},
    }
    result = jv.score(sample, labels, population={"flagged": 7, "passed": 72})
    assert result["labelled"] == 6 and result["sample"] == 7
    assert result["per_stratum"]["flagged"] == {"agree": 1, "of": 2, "rate": 0.5}
    assert result["per_stratum"]["passed"] == {"agree": 2, "of": 2, "rate": 1.0}
    assert result["per_stratum"]["altered"] == {"agree": 1, "of": 2, "rate": 0.5}
    # Real answers: flagged stands for 7, passed for 72.
    assert result["real"]["agreement_reweighted"] == round((0.5 * 7 + 1.0 * 72) / 79, 4)
    assert result["real"]["agreement"] == {"agree": 3, "of": 4, "rate": 0.75}
    assert result["altered_you_caught"] == {
        "caught": 2,
        "of": 2,
        "haiku_caught": 1,
        "by_kind": {"figure_changed": "2/2"},
    }
    assert result["with_earlier_reading"] == {"agree": 0, "of": 0, "differ": []}  # none given
    assert result["table"] == {
        "both_supported": 2,
        "you_supported_haiku_not": 1,
        "you_not_haiku_supported": 1,
        "both_not": 2,
    }
    assert [d["label_id"] for d in result["disagreements"]] == ["c2", "c6"]
    assert result["disagreements"][0]["your_note"] == "arithmetic is right"


def test_the_committed_sample_is_pinned():
    """Labels are tied to this exact sample. If the cases, Haiku's verdicts or the seed
    change, a finished labels file no longer scores; this fails first, before labelling."""
    cases = [
        Case(**c)
        for c in json.loads((EVALS / "groundedness-cases.json").read_text("utf-8"))["cases"]
    ]
    check = json.loads((EVALS / "groundedness-check-claude-haiku-4-5.json").read_text("utf-8"))
    haiku = {j["case_id"]: j["verdict"]["grounded"] is not False for j in check["judged"]}
    sample = jv.draw_sample(cases, haiku)
    assert Counter(s.stratum for s in sample) == {"flagged": 7, "passed": 33, "altered": 20}
    assert jv.sample_digest(sample) == "60f4f4fbc60702a7"


def test_labels_are_compared_with_the_earlier_reading_where_it_exists():
    sample = [_sampled("c1", "flagged", False), _sampled("c2", "flagged", False)]
    sample.append(_sampled("c3", "passed", True))
    labels = {
        "c1": {"label": jv.SUPPORTED},
        "c2": {"label": jv.SUPPORTED},
        "c3": {"label": jv.SUPPORTED},
    }
    reference = {"c1-case": True, "c2-case": False}  # c3 was never read
    result = jv.score(sample, labels, {"flagged": 2, "passed": 1}, reference)
    assert result["with_earlier_reading"] == {"agree": 1, "of": 2, "differ": ["c2-case"]}


def test_the_hand_read_becomes_a_reference():
    hand_read = {
        "flagged_real_answers": [
            {"case": "q031#3", "correct_flag": True},
            {"case": "q019#2", "correct_flag": False},
        ],
        "missed_altered_answers": [{"case": "q020#1:figure_changed"}],
    }
    assert jv.hand_read_reference(hand_read) == {
        "q031#3:real": False,  # a correct flag: not supported
        "q019#2:real": True,  # a false alarm: supported
        "q020#1:figure_changed": False,
    }


def test_the_committed_result_follows_from_the_committed_labels():
    """judge-validation.json is written by --score --write. If the labels, the inputs or
    the scoring change without it being rewritten, the dashboard would quote stale figures."""
    from llm_reliability.config import load_settings

    committed = json.loads((EVALS / jv.RESULT).read_text("utf-8"))
    assert jv.scored(load_settings()) == committed
    assert committed["labeller"] and committed["date"]
