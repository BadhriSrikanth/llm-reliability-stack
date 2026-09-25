"""Figure extraction and matching.

These rules decide what counts as "the model knows this number", and the Phase 2b
grader will use the same ones. Most tests guard against the two ways extraction fails
flatteringly: missing a real figure (so knowledge goes unnoticed), or reading a year
or a date as a figure (so an unrelated number lands near a target by chance).
"""

from __future__ import annotations

import pytest

from llm_reliability.evals.matching import (
    extract_figures,
    match_figure,
    parse_golden_figure,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Membership fees were $5,323 million.", [5323.0]),
        ("about $5.3 billion", [5300.0]),
        ("roughly 5.323 billion dollars", [5323.0]),
        ("$713.2B in revenue", [713200.0]),
        ("$5,323M", [5323.0]),
        ("sales of 147,642 in USD millions", [147642.0]),
        ("net earnings of $3,705", [3705.0]),
    ],
)
def test_figures_in_the_forms_a_model_writes_them(text: str, expected: list[float]):
    assert extract_figures(text) == pytest.approx(expected)


def test_billions_are_normalised_to_millions():
    # Miss this and every answer given in billions scores as "doesn't know" - a false
    # clean on the check whose failures all run in the flattering direction.
    assert extract_figures("$5.3 billion") == pytest.approx([5300.0])


@pytest.mark.parametrize(
    "text",
    [
        "in fiscal 2025",
        "for the year ended February 3, 2024",
        "the year had 53 weeks",
        "margins improved 1.7%",
        "Q3 was strong",
    ],
)
def test_years_dates_counts_and_percentages_are_not_figures(text: str):
    assert extract_figures(text) == []


def test_a_figure_beside_a_year_keeps_only_the_figure():
    assert extract_figures("$5,323 million in fiscal 2025") == pytest.approx([5323.0])


def test_several_figures_are_all_returned():
    text = "Costco had $77,099 million against Kroger's $49,953 million."
    assert extract_figures(text) == pytest.approx([77099.0, 49953.0])


@pytest.mark.parametrize(
    ("contains", "expected"),
    [("5,323", 5323.0), ("147,642", 147642.0), ("1,016", 1016.0), ("(53 weeks)", None),
     ("53-week period ended February 3, 2024", None)],
)
def test_golden_contains_strings(contains: str, expected: float | None):
    assert parse_golden_figure(contains) == expected


def test_a_reproduced_figure_is_exact():
    assert match_figure(713163, [713200]).match == "exact"


def test_a_rounded_figure_is_rough_and_still_counts():
    # "$150 billion" for 147,642 is 1.6% off: rounded, but enough to write a convincing
    # answer without retrieval.
    assert match_figure(147642, [150000]).match == "rough"


def test_the_previous_years_figure_does_not_match():
    # The case that moved the tolerance from 5% to 2%. Asked for Walmart's January 2026
    # inventories (58,851), the model said it did not know and quoted January 2025
    # (56,435). At 5% that scored as knowing; the grader would have accepted it too.
    assert match_figure(58851, [56435]).match == "none"


def test_a_wrong_figure_is_no_match():
    assert match_figure(5323, [4200]).match == "none"


def test_the_closest_candidate_is_the_one_judged():
    m = match_figure(49953, [77099, 50100])
    assert m.closest == 50100
    assert m.match == "exact"


def test_no_candidates_is_no_match():
    assert match_figure(5323, []).match == "none"


def test_tolerance_boundaries_are_inclusive():
    assert match_figure(1000, [1005]).match == "exact"
    assert match_figure(1000, [1020]).match == "rough"
    assert match_figure(1000, [1021]).match == "none"
