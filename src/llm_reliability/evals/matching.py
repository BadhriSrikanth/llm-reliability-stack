"""Deciding whether a model's answer contains the right figure.

Lives on its own, rather than inside the contamination check, because two things
must use exactly the same rules: the contamination check (does the model already know
this figure?) and the Phase 2b answer grader (did the pipeline get this figure right?).
If they disagree the error runs one of two ways, and both are bad:

* contamination tolerance looser than grading - questions get excluded here that the
  grader would have marked wrong anyway, so the set shrinks for nothing;
* contamination tolerance stricter than grading - a model that "roughly knows" a
  figure passes the check, then the grader accepts that same rough figure as correct,
  and memorised answers leak into the hallucination rate as if retrieval produced them.

So there is one set of thresholds, and both callers import it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

# Within 0.5%: the model reproduced the figure. "$713.2 billion" for 713,163.
EXACT_TOLERANCE = 0.005
# Within 2%: close enough to write a convincing answer. "$150 billion" for 147,642.
#
# Not 5%, which was the first choice and was wrong. Many balance-sheet lines move by
# less than 5% a year - Walmart inventories 56,435 -> 58,851 is 4.3%, Target total
# assets 57,769 -> 59,490 is 2.9% - so at 5% the *previous year's* figure matches the
# asked-for year. The contamination check then excluded a question the model had
# explicitly said it did not know, and the answer grader would have scored a
# wrong-year answer as correct.
ROUGH_TOLERANCE = 0.02

Match = Literal["exact", "rough", "none"]

# A figure is a number that is *financial by construction*: it carries a dollar sign,
# a scale word, or a thousands separator. That excludes years ("fiscal 2025"), dates
# ("February 3, 2024"), week counts ("53 weeks") and percentages, all of which would
# otherwise be extracted as candidates and occasionally land near a target by chance.
_FIGURE = re.compile(
    r"(?P<dollar>\$)?\s?"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s?(?P<unit>billion|bn|million|mn|mm|b|m)\b)?",
    re.IGNORECASE,
)
_BILLIONS = {"billion", "bn", "b"}

# A bare golden-set figure such as "5,323" or "77,099". Golden figures are in millions.
GOLDEN_FIGURE = re.compile(r"\$?\d{1,3}(?:,\d{3})+(?:\.\d+)?|\$?\d+(?:\.\d+)?")


@dataclass(frozen=True)
class FigureMatch:
    target: float
    closest: float | None
    relative_error: float | None
    match: Match


def extract_figures(text: str) -> list[float]:
    """Every financial figure in `text`, normalised to USD millions.

    A dollar amount with no scale word is read as millions, because both the golden
    set and the prompts that produce these answers work in millions.
    """
    figures: list[float] = []
    for m in _FIGURE.finditer(text):
        num, dollar, unit = m.group("num"), m.group("dollar"), (m.group("unit") or "").lower()
        # Guard against the tail of a longer token, e.g. the "3" in "Q3".
        start = m.start("num")
        if start > 0 and text[start - 1].isalpha():
            continue
        if not (dollar or unit or "," in num):
            continue
        value = float(num.replace(",", ""))
        if unit in _BILLIONS:
            value *= 1_000
        figures.append(value)
    return figures


def parse_golden_figure(text: str) -> float | None:
    """A golden `contains` string as a number of millions, or None if it is not a
    figure at all (the 53-week question locates its answer with prose)."""
    stripped = text.strip()
    if not GOLDEN_FIGURE.fullmatch(stripped):
        return None
    return float(stripped.replace("$", "").replace(",", ""))


def match_figure(target: float, candidates: list[float]) -> FigureMatch:
    """How close the nearest candidate comes to `target`."""
    if not candidates or target == 0:
        return FigureMatch(target=target, closest=None, relative_error=None, match="none")

    closest = min(candidates, key=lambda c: abs(c - target))
    error = abs(closest - target) / abs(target)
    if error <= EXACT_TOLERANCE:
        match: Match = "exact"
    elif error <= ROUGH_TOLERANCE:
        match = "rough"
    else:
        match = "none"
    return FigureMatch(target=target, closest=closest, relative_error=error, match=match)
