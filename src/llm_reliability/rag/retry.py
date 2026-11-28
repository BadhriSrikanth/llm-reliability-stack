"""What a second retrieval searches for, chosen by the shape of the question.

Measured before it was built (decisions.md #29): over the 33 failed baseline calls,
each retry given five new excerpts,

    deeper     ranks 6-10 of the same question     recovers comparisons and lookups
    decompose  one query per figure needed         the only thing that recovers cross-year

and one combined retry sharing the budget did worse than either alone. So the retry
is chosen by question type - 21/33 recovered, every call any strategy reached.

The type is read off the question's wording, never a golden label a real system would
not have: "How did X change between D1 and D2?" is cross-year, "Which company ..., A
or B?" is a comparison, anything else a lookup.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from .store import SearchResult

QuestionType = Literal["lookup", "cross_year", "cross_company"]
Strategy = Literal["deeper", "decompose"]

RETRY_BUDGET = 5
# Each retry query searches this many times its budget, so excerpts the first pass
# already had cannot crowd out the new ones.
SEARCH_DEPTH = 2

_CHANGE = re.compile(r"^How did (?P<item>.+?) change between (?P<d1>.+?) and (?P<d2>.+?)\?$")
_COMPARISON = re.compile(r"^Which company (?P<pred>.+?),\s*(?P<a>[A-Z]\w+) or (?P<b>[A-Z]\w+)\?$")
_COMPARATIVE = re.compile(r"\b(higher|more|larger|greater|bigger)\s+", re.IGNORECASE)


def question_type(question: str) -> QuestionType:
    if _CHANGE.match(question):
        return "cross_year"
    if _COMPARISON.match(question):
        return "cross_company"
    return "lookup"


def decompose(question: str) -> list[str]:
    """One query per figure the question needs, or [] when it needs only one."""
    if m := _CHANGE.match(question):
        return [f"{m['item']} as of {m['d1']}", f"{m['item']} as of {m['d2']}"]
    if m := _COMPARISON.match(question):
        predicate = _COMPARATIVE.sub("", m["pred"])
        return [f"{company} {predicate}" for company in (m["a"], m["b"])]
    return []


@dataclass(frozen=True)
class RetryPlan:
    strategy: Strategy
    queries: list[str]


def plan_retry(question: str) -> RetryPlan:
    """Cross-year questions search each figure separately; everything else goes deeper
    on the question itself."""
    if question_type(question) == "cross_year":
        return RetryPlan("decompose", decompose(question))
    return RetryPlan("deeper", [question])


def retry_excerpts(
    lists: list[list[SearchResult]], seen: set[str], budget: int = RETRY_BUDGET
) -> list[SearchResult]:
    """Up to `budget` excerpts the first pass did not already have, taken round-robin
    across the retry's result lists so every sub-query is represented."""
    taken: list[SearchResult] = []
    used = set(seen)
    for position in range(max((len(results) for results in lists), default=0)):
        for results in lists:
            if position < len(results) and results[position].chunk.chunk_id not in used:
                used.add(results[position].chunk.chunk_id)
                taken.append(results[position])
                if len(taken) == budget:
                    return taken
    return taken
