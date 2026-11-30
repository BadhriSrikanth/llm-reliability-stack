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
    assert (data["improved"], data["regressed"]) == (21, 0)
    base, loop, graded = data["cost"]
    assert (round(base, 4), round(loop, 4), graded) == (0.0138, 0.0246, 117)
    (b50, b95), (l50, l95) = data["latency"]
    assert (round(b95, 1), round(l95, 1)) == (13.7, 25.8)
    page = dashboard.render(data)
    for figure in ("89.7%", "65.5%", "47/52", "$0.0246", "25.8 s"):
        assert figure in page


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


def test_the_page_fetches_nothing():
    # One self-contained file: it must open offline and pass a strict CSP.
    page = dashboard.build(SETTINGS)
    for remote in ("http://", "https://", "<script", "<link"):
        assert remote not in page
