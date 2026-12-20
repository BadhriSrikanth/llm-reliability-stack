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
    assert (label, bn, bd, an, ad) == ("All answerable", 57, 87, 78, 87)
    assert data["unanswerable"] == (0, 30)
    assert (data["improved"], data["regressed"], data["declined_to_wrong"]) == (21, 0, 1)
    base, loop, graded = data["cost"]
    assert (round(base, 4), round(loop, 4), graded) == (0.0138, 0.0246, 117)
    (b50, b95), (l50, l95) = data["latency"]
    assert (round(b95, 1), round(l95, 1)) == (13.7, 25.8)
    page = dashboard.render(data)
    for figure in ("89.7%", "65.5%", "47/52", "$0.0246", "25.8 s"):
        assert figure in page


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
        "**89.7%** (78/87)",
        "65.5% (57/87)",
        "29 questions × 3 runs",
        "47/52",
        "$0.0246 (1.79×)",
        "8.9 s / 13.7 s | 10.0 s / 25.8 s",
    ):
        assert figure in block
    # 7 of 87 wrong is 8.05%: one rounding, not two (the notes once said 8.1%).
    assert "| Wrong | 8.0% | 1.1% |" in block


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
