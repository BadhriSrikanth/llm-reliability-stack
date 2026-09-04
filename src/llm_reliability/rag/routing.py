"""Which filings does this question touch?

Narrower than it sounds, and narrower than the "routing" originally scoped for this
phase. The depth pre-check killed routing as a *recall* lever: unfiltered
`recall_any@30` is 0.90, the same number perfect routing reaches at k=10, so routing
buys nothing depth gives for free - and routing can be wrong where depth cannot.

It comes back for one reason only. Decomposition has to search each relevant filing
*separately*, and something has to say which those are. That is this module's whole
job. For a lookup it can be wrong at little cost, because depth already covers those;
for a comparison it is load-bearing.

No model. Company names and date expressions matched against the manifest, which
already pins every filing's `period_end`.

Two hazards live here rather than in the caller:

* "Target" is an ordinary English word, so its alias is matched case-sensitively.
  The golden set never says "target" in the common-noun sense, which means the
  metric cannot catch this class of error and the guard has to be deliberate.
* Target and Kroger name a fiscal year after its *starting* calendar year, so
  Kroger's "fiscal 2025" is our `KR-10K-2026`. A bare year in a question is
  therefore matched against `fiscal_year` with that offset applied per company.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Aliases matched case-insensitively, except those in AMBIGUOUS_ALIASES.
DEFAULT_ALIASES: dict[str, str] = {
    "walmart": "WMT",
    "wal-mart": "WMT",
    "wmt": "WMT",
    "Target": "TGT",
    "tgt": "TGT",
    "costco": "COST",
    "cost": "COST",
    "kroger": "KR",
    "kr": "KR",
}

# Aliases that are also ordinary English words. Matched case-sensitively so that
# "capital spending target" does not route to Target Corp.
AMBIGUOUS_ALIASES = frozenset({"Target", "cost", "kr"})

# Companies whose fiscal-year label is the year the year *started*, not ended.
# Kroger's "fiscal 2025" ended 2026-01-31, which our manifest calls fiscal_year 2026.
LABEL_OFFSET_BY_TICKER: dict[str, int] = {"TGT": 1, "KR": 1}

MONTHS = (
    "January|February|March|April|May|June|July|August|September|October|November|December"
)
FULL_DATE = re.compile(rf"\b({MONTHS})\s+(\d{{1,2}}),\s*(\d{{4}})\b")
BARE_YEAR = re.compile(r"\b(19|20)\d{2}\b")
# The adverb forms matter: "reported higher total assets most recent*ly*" is the
# natural phrasing and `\bmost recent\b` does not match it. Missing this widened two
# comparison questions from two filings to six, which round-robin then thins to one
# or two chunks each.
MOST_RECENT = re.compile(r"\b(most recent(?:ly)?|latest|current(?:ly)?)\b", re.I)
MONTH_INDEX = {name: i for i, name in enumerate(MONTHS.split("|"), start=1)}

# A question naming a date a few days off a filing's period end still means that
# filing: fiscal years end on the nearest Saturday, so the same year end is written
# January 31 or February 1 depending on the company.
PERIOD_TOLERANCE_DAYS = 10


@dataclass(frozen=True)
class Filing:
    doc_id: str
    ticker: str
    company: str
    fiscal_year: int
    period_end: date


@dataclass(frozen=True)
class Route:
    """Which filings to search, and enough of the reasoning to debug a bad route."""

    doc_ids: list[str]
    tickers: list[str] = field(default_factory=list)
    dates: list[date] = field(default_factory=list)
    years: list[int] = field(default_factory=list)
    reason: str = ""

    @property
    def is_empty(self) -> bool:
        return not self.doc_ids


def load_filings(manifest_path: Path) -> list[Filing]:
    records: list[dict[str, Any]] = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    return [
        Filing(
            doc_id=str(r["doc_id"]),
            ticker=str(r["ticker"]),
            company=str(r["company"]),
            fiscal_year=int(r["fiscal_year"]),
            period_end=date.fromisoformat(str(r["period_end"])),
        )
        for r in records
    ]


class MetadataRouter:
    def __init__(
        self,
        filings: list[Filing],
        aliases: dict[str, str] | None = None,
    ) -> None:
        self._filings = list(filings)
        self._aliases = dict(aliases or DEFAULT_ALIASES)

    def _tickers(self, question: str) -> list[str]:
        found: list[str] = []
        for alias, ticker in self._aliases.items():
            flags = 0 if alias in AMBIGUOUS_ALIASES else re.IGNORECASE
            if re.search(rf"\b{re.escape(alias)}\b", question, flags) and ticker not in found:
                found.append(ticker)
        return found

    @staticmethod
    def _dates(question: str) -> list[date]:
        out: list[date] = []
        for month, day, year in FULL_DATE.findall(question):
            try:
                parsed = date(int(year), MONTH_INDEX[month], int(day))
            except ValueError:  # e.g. February 30
                continue
            if parsed not in out:
                out.append(parsed)
        return out

    @staticmethod
    def _years(question: str) -> list[int]:
        # Only years that are not already part of a full date, so "January 31, 2026"
        # does not also register as a bare 2026 and widen the route.
        stripped = FULL_DATE.sub(" ", question)
        return sorted({int(m.group(0)) for m in BARE_YEAR.finditer(stripped)})

    def _matches_year(self, filing: Filing, year: int) -> bool:
        offset = LABEL_OFFSET_BY_TICKER.get(filing.ticker, 0)
        return year in (filing.fiscal_year, filing.fiscal_year - offset)

    def route(self, question: str) -> Route:
        tickers = self._tickers(question)
        dates = self._dates(question)
        years = self._years(question)

        candidates = [f for f in self._filings if not tickers or f.ticker in tickers]

        if dates:
            chosen = [
                f
                for f in candidates
                if any(abs((f.period_end - d).days) <= PERIOD_TOLERANCE_DAYS for d in dates)
            ]
            reason = "explicit period end"
        elif years:
            chosen = [f for f in candidates if any(self._matches_year(f, y) for y in years)]
            reason = "fiscal year label"
        elif MOST_RECENT.search(question):
            latest: dict[str, Filing] = {}
            for f in candidates:
                if f.ticker not in latest or f.period_end > latest[f.ticker].period_end:
                    latest[f.ticker] = f
            chosen = list(latest.values())
            reason = "most recent per company"
        else:
            chosen = candidates
            reason = "company only" if tickers else "no signal"

        # A company named with a period we do not hold is a genuine empty route - the
        # pipeline abstains on empty retrieval, which is the right answer for a
        # question about a year outside the corpus. But a question that matched
        # nothing at all should not silently search nothing.
        if not chosen and not tickers and not dates and not years:
            chosen = list(self._filings)
            reason = "no signal"

        doc_ids = sorted(f.doc_id for f in chosen)
        logger.debug("routed %r to %s (%s)", question[:60], doc_ids, reason)
        return Route(doc_ids=doc_ids, tickers=tickers, dates=dates, years=years, reason=reason)
