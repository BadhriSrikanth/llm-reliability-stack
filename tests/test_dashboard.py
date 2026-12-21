"""The dashboard, offline: built from the committed result files, deterministic, and
checked against the committed page the way the gate checks it."""

from __future__ import annotations

from pathlib import Path

from llm_reliability.config import load_settings
from llm_reliability.evals import dashboard

SETTINGS = load_settings()


def test_the_page_is_deterministic():
    # The gate compares bytes, so two builds from the same files must be identical:
    # no generation time, no unordered iteration.
    assert dashboard.build(SETTINGS) == dashboard.build(SETTINGS)


def test_the_headline_numbers_come_from_the_result_files():
    data = dashboard.collect(SETTINGS)
    *_, (label, bn, bd, an, ad) = data["quality"]
    assert (label, bn, bd, an, ad) == ("All answerable", 96, 201, 147, 201)
    assert data["unanswerable"] == (0, 30)
    assert (data["improved"], data["regressed"], data["declined_to_wrong"]) == (51, 0, 7)
    assert data["unsupported"] == (0, 0, 201)
    # Every answerable call is one of these, so the README's table adds up.
    (declined_b, declined_a, n), wrong, near = data["false_abstention"], data["wrong"], data["near"]
    assert bn + declined_b + wrong[0] + near[0] == an + declined_a + wrong[1] + near[1] == n
    base, loop, graded = data["cost"]
    assert graded == 231 and 0 < base < loop
    page = dashboard.render(data)
    for figure in ("73.1%", "47.8%", "47/52", f"${loop:.4f}"):
        assert figure in page


def test_the_result_is_shown_three_ways_and_the_parts_make_the_whole():
    """Combined is the headline, fixed before the result existed (decision #48), with the
    questions the loop was designed on and the ones it had never seen beside it."""
    data = dashboard.collect(SETTINGS)
    sets = data["sets"]
    assert sets["first"] == {"questions": 29, "before": 57, "after": 78, "calls": 87}
    assert sets["unseen"] == {"questions": 38, "before": 39, "after": 69, "calls": 114}
    for key in ("questions", "before", "after", "calls"):
        assert sets["first"][key] + sets["unseen"][key] == sets["all"][key]
    *_, (_, bn, bd, an, ad) = data["quality"]
    assert (sets["all"]["before"], sets["all"]["after"], sets["all"]["calls"]) == (bn, an, ad)
    assert bd == ad
    for text in (dashboard.render(data), dashboard.readme_block(data)):
        assert "89.7%" in text and "60.5%" in text and "73.1%" in text


def test_the_forecast_is_scored_against_what_happened():
    seen_as = dashboard.collect(SETTINGS)["sets"]["forecast"]
    assert seen_as == {
        "before": 14,
        "after": 22,
        "questions": 38,
        "as_forecast": 102,
        "calls": 114,
    }


def test_the_support_claim_follows_the_numbers():
    assert dashboard.supported({"unsupported": (0, 0, 201)}).startswith("No answer was ever")
    assert "2 before the loop, 1 after" in dashboard.supported({"unsupported": (2, 1, 201)})


def test_the_second_opinion_comes_from_the_judge_validation_file():
    judge = dashboard.collect(SETTINGS)["judge"]
    assert judge["agree"] == (51, 60)
    assert judge["passes_confirmed"] == (33, 33)
    assert judge["flags_upheld"] == (1, 7)
    assert (judge["planted_caught"], judge["haiku_caught"]) == ((20, 20), 17)
    assert judge["earlier_reading"] == (10, 10)
    page = dashboard.render(dashboard.collect(SETTINGS))
    assert "A second opinion on Haiku" in page and "Google Gemini" in page
    block = dashboard.readme_block(dashboard.collect(SETTINGS))
    assert "agreed with Haiku on 51/60 answers" in block and "Google Gemini" in block


def test_a_number_change_makes_the_committed_page_stale(tmp_path: Path, monkeypatch):
    page = tmp_path / "dashboard.html"
    dashboard.write(SETTINGS, page)
    assert dashboard.is_current(SETTINGS, page)
    # The same page with Windows line endings is still current.
    page.write_bytes(page.read_bytes().replace(b"\n", b"\r\n"))
    assert dashboard.is_current(SETTINGS, page)
    original = dashboard.collect
    monkeypatch.setattr(
        dashboard, "collect", lambda settings: original(settings) | {"improved": 22}
    )
    assert not dashboard.is_current(SETTINGS, page)


def test_a_missing_page_is_not_current(tmp_path: Path):
    assert not dashboard.is_current(SETTINGS, tmp_path / "absent.html")


def test_the_readme_block_quotes_the_same_numbers_as_the_page():
    data = dashboard.collect(SETTINGS)
    block = dashboard.readme_block(data)
    assert block == dashboard.readme_block(dashboard.collect(SETTINGS))  # deterministic
    for figure in (
        "**73.1%** (147/201)",
        "47.8% (96/201)",
        "67 questions × 3 runs",
        "47/52",
        "$0.0316 (2.02×)",
        "9.2 s / 14.3 s | 12.9 s / 27.4 s",
    ):
        assert figure in block
    # 17 and 16 of 201: rounded once, from the counts (the notes once rounded twice).
    assert "| Wrong | 8.5% | 8.0% |" in block


def test_only_the_marked_block_is_rewritten(tmp_path: Path):
    readme = tmp_path / "README.md"
    readme.write_text(
        "# Title — prose stays\n\n<!-- numbers:start -->\nstale\n<!-- numbers:end -->\n\nAfter ✓\n",
        encoding="utf-8",
    )
    assert not dashboard.readme_is_current(SETTINGS, readme)
    dashboard.write_readme(SETTINGS, readme)
    text = readme.read_text(encoding="utf-8")
    assert text.startswith("# Title — prose stays\n\n<!-- numbers:start -->\n")
    assert text.endswith("<!-- numbers:end -->\n\nAfter ✓\n") and "stale" not in text
    assert dashboard.readme_is_current(SETTINGS, readme)
    # Windows line endings on checkout don't make it stale.
    readme.write_bytes(readme.read_bytes().replace(b"\n", b"\r\n"))
    assert dashboard.readme_is_current(SETTINGS, readme)


def test_a_readme_without_markers_is_never_current(tmp_path: Path):
    readme = tmp_path / "README.md"
    readme.write_text("# No markers here\n", encoding="utf-8")
    assert not dashboard.readme_is_current(SETTINGS, readme)


def test_the_retrieval_text_counts_the_questions_it_was_measured_on():
    board = dashboard.collect(SETTINGS)["board"]
    _, n = board["retrieval.any@5"].split("/")
    assert f"today's {n} questions" in dashboard.build(SETTINGS)


def test_the_page_fetches_nothing():
    # One self-contained file: it must open offline and pass a strict CSP.
    page = dashboard.build(SETTINGS)
    for remote in ("http://", "https://", "<script", "<link"):
        assert remote not in page
