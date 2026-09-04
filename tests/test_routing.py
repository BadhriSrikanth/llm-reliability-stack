"""Routing tests.

The cases here are drawn from the phrasings the golden set actually uses, plus the
two hazards the metric cannot see: "Target" as an ordinary word, and the fiscal-year
labels that run a year behind our doc_ids for Target and Kroger.
"""

from __future__ import annotations

from datetime import date

import pytest

from llm_reliability.rag.routing import Filing, MetadataRouter

FILINGS = [
    Filing("WMT-10K-2026", "WMT", "Walmart Inc.", 2026, date(2026, 1, 31)),
    Filing("WMT-10K-2025", "WMT", "Walmart Inc.", 2025, date(2025, 1, 31)),
    Filing("WMT-10K-2024", "WMT", "Walmart Inc.", 2024, date(2024, 1, 31)),
    Filing("TGT-10K-2026", "TGT", "TARGET CORP", 2026, date(2026, 1, 31)),
    Filing("TGT-10K-2025", "TGT", "TARGET CORP", 2025, date(2025, 2, 1)),
    Filing("TGT-10K-2024", "TGT", "TARGET CORP", 2024, date(2024, 2, 3)),
    Filing("COST-10K-2025", "COST", "COSTCO WHOLESALE CORP", 2025, date(2025, 8, 31)),
    Filing("COST-10K-2024", "COST", "COSTCO WHOLESALE CORP", 2024, date(2024, 9, 1)),
    Filing("COST-10K-2023", "COST", "COSTCO WHOLESALE CORP", 2023, date(2023, 9, 3)),
    Filing("KR-10K-2026", "KR", "The Kroger Co.", 2026, date(2026, 1, 31)),
    Filing("KR-10K-2025", "KR", "The Kroger Co.", 2025, date(2025, 2, 1)),
    Filing("KR-10K-2024", "KR", "The Kroger Co.", 2024, date(2024, 2, 3)),
]


@pytest.fixture
def router() -> MetadataRouter:
    return MetadataRouter(FILINGS)


def test_company_and_explicit_date_resolve_to_one_filing(router: MetadataRouter):
    route = router.route(
        "What was Walmart's cost of sales for the fiscal year ended January 31, 2026?"
    )
    assert route.doc_ids == ["WMT-10K-2026"]


def test_two_dates_resolve_to_two_filings(router: MetadataRouter):
    # The cross-year shape: balance sheets carry two years each, so the question
    # genuinely needs both filings.
    route = router.route(
        "How did Kroger's total assets change between February 3, 2024 and January 31, 2026?"
    )
    assert route.doc_ids == ["KR-10K-2024", "KR-10K-2026"]


def test_two_companies_resolve_to_one_filing_each(router: MetadataRouter):
    route = router.route(
        "For the fiscal year ending in early 2026, which company had higher sales, "
        "Kroger or Target?"
    )
    assert route.doc_ids == ["KR-10K-2026", "TGT-10K-2026"]


def test_most_recent_picks_the_latest_filing_per_company(router: MetadataRouter):
    route = router.route(
        "Which company reported higher total assets in its most recent fiscal year, "
        "Kroger or Costco?"
    )
    assert route.doc_ids == ["COST-10K-2025", "KR-10K-2026"]


def test_a_year_outside_the_corpus_routes_to_nothing(router: MetadataRouter):
    # Correct behaviour, not a failure: the pipeline abstains on empty retrieval,
    # which is the right answer for a wrong-year question.
    route = router.route("What was Kroger's operating profit in fiscal 2019?")
    assert route.doc_ids == []
    assert route.is_empty


def test_a_company_with_no_period_routes_to_all_its_filings(router: MetadataRouter):
    route = router.route("How many warehouses does Costco operate?")
    assert route.doc_ids == ["COST-10K-2023", "COST-10K-2024", "COST-10K-2025"]


def test_no_signal_at_all_routes_to_everything(router: MetadataRouter):
    # Better to search the whole corpus than to search nothing on a question we
    # could not parse.
    route = router.route("What were the results?")
    assert len(route.doc_ids) == len(FILINGS)


def test_kroger_fiscal_year_labels_run_a_year_behind_our_doc_ids(router: MetadataRouter):
    # Kroger's "fiscal 2025" ended 2026-01-31, which our manifest calls 2026. Getting
    # this wrong retrieves confidently from the wrong filing and returns a plausible
    # wrong number.
    route = router.route("What was Kroger's operating profit in fiscal 2025?")
    assert "KR-10K-2026" in route.doc_ids


def test_walmart_fiscal_year_labels_match_our_doc_ids(router: MetadataRouter):
    # Walmart and Costco name a year after the year it ended, so no offset applies.
    route = router.route("What was Walmart's operating income in fiscal 2026?")
    assert route.doc_ids == ["WMT-10K-2026"]


def test_target_the_common_noun_does_not_route_to_target_corp(router: MetadataRouter):
    # The hazard the golden set cannot catch, because it never phrases a question
    # this way. Lower-case "target" must not name a company.
    route = router.route("What was Walmart's capital spending target for fiscal 2026?")
    assert route.tickers == ["WMT"]
    assert not any(d.startswith("TGT") for d in route.doc_ids)


def test_target_the_company_still_routes(router: MetadataRouter):
    route = router.route("What was Target's operating income for the year ended January 31, 2026?")
    assert route.doc_ids == ["TGT-10K-2026"]


def test_a_period_end_a_few_days_off_still_matches(router: MetadataRouter):
    # Fiscal years end on the nearest Saturday, so the same year end is written
    # January 31 or February 1 depending on the company.
    route = router.route("What were Target's total assets as of February 1, 2025?")
    assert route.doc_ids == ["TGT-10K-2025"]


def test_the_route_explains_itself(router: MetadataRouter):
    route = router.route("Costco membership fees for the 52 weeks ended August 31, 2025")
    assert route.reason == "explicit period end"
    assert route.tickers == ["COST"]
    assert route.dates == [date(2025, 8, 31)]


def test_the_adverb_form_of_most_recent_is_matched(router: MetadataRouter):
    # "reported higher total assets most recently" is the natural phrasing, and
    # \bmost recent\b does not match it. Missing this widened two comparison
    # questions from two filings to six.
    route = router.route(
        "Which company reported higher total assets most recently, Target or Kroger?"
    )
    assert route.doc_ids == ["KR-10K-2026", "TGT-10K-2026"]
    assert route.reason == "most recent per company"
