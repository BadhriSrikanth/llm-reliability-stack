"""The public pages and the README point at each other; none of those links may break."""

from __future__ import annotations

import re

import pytest

from llm_reliability.config import REPO_ROOT

DOCS = REPO_ROOT / "docs"
SITE = "https://badhrisrikanth.github.io/llm-reliability-stack/"


def _read(path) -> str:
    return path.read_text(encoding="utf-8")


def _lands(target: str) -> bool:
    """Whether "replay.html#q002-1" names a page in docs/ and, if given, an id on it."""
    name, _, anchor = target.partition("#")
    page = DOCS / (name or "index.html")
    return page.is_file() and (not anchor or f'id="{anchor}"' in _read(page))


@pytest.mark.parametrize("name", ["index.html", "dashboard.html", "replay.html"])
def test_links_between_the_pages_land(name):
    targets = re.findall(r'href="((?!https?:|#)[^"]+)"', _read(DOCS / name))
    assert targets and all(_lands(t) for t in targets)


def test_the_readmes_links_to_the_site_land():
    targets = re.findall(re.escape(SITE) + r"([^)\s]*)", _read(REPO_ROOT / "README.md"))
    assert {"dashboard.html", "replay.html", "replay.html#q002-1"} <= set(targets)
    assert all(_lands(t) for t in targets)


def test_the_readme_links_an_answer_from_the_section_it_claims():
    page = _read(DOCS / "replay.html")
    fixed, worse = page.index('<section id="fixed">'), page.index('<section id="worse">')
    assert fixed < page.index('id="q002-1"') < worse < page.index('id="q031-3"')


def test_the_landing_page_reaches_both_pages_and_carries_no_results():
    """It is written by hand and no gate checks it, so a number here could go stale."""
    body = _read(DOCS / "index.html").split("<body>")[1]
    assert 'href="replay.html"' in body and 'href="dashboard.html"' in body
    assert not re.search(r"\d+(\.\d+)?%|\d+/\d+|\$\d", body)


def test_the_pages_agree_on_how_many_answers_the_loop_made_worse():
    said = "7 that had declined became wrong answers"
    assert said in _read(DOCS / "dashboard.html")
    assert said in _read(REPO_ROOT / "README.md")
    assert "Made worse by the loop (7)" in _read(DOCS / "replay.html")
