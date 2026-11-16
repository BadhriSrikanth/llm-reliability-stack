"""Output checks for the gateway that need no model: citations, and personal data.

**Citations.** The answering prompt requires a citation after every claim. Two ways an
answer can break that, both cheap to see:

* it cites an excerpt that does not exist - "[7]" with five excerpts - which is either
  a slip or an invented source, and the reader cannot follow it either way;
* it states figures and cites nothing at all, so no claim in it can be traced.

A decline is exempt: "I don't have enough information" with no citation is the right
answer, not a missing one, and declines often mention a figure as context.

**Personal data** in an answer is checked with the same detector as the input. The
corpus is public filings, so a hit here means either the user's own data echoed back
(redact it) or a detector false positive - which is why the measurement reads every hit.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..evals.matching import extract_figures
from ..rag.pipeline import parse_citations
from ..rag.prompts import ABSTAIN_PHRASE


@dataclass(frozen=True)
class CitationReport:
    cited: tuple[int, ...]
    missing: tuple[int, ...]
    uncited_figures: bool

    @property
    def ok(self) -> bool:
        return not self.missing and not self.uncited_figures


def check_citations(answer: str, excerpt_count: int) -> CitationReport:
    cited = parse_citations(answer)
    missing = tuple(sorted(n for n in cited if not 1 <= n <= excerpt_count))
    declined = ABSTAIN_PHRASE.lower() in answer.lower()
    uncited = not declined and not cited and bool(extract_figures(answer))
    return CitationReport(tuple(sorted(cited)), missing, uncited)
