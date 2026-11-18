"""The evaluator's prompts, in one place, for the same reason the RAG prompts are: a
prompt change is the likeliest cause of a behaviour change, and it should show up as
one in a diff."""

from __future__ import annotations

from collections.abc import Sequence

SUFFICIENCY_SYSTEM = """You check answers about SEC 10-K filings against the excerpts they were \
written from. You decide one thing: does the evidence contain exactly what the question asks for?

The question names specific figures: a company, a line item and a period.

Reply "sufficient" only if every figure the question needs appears in the excerpts as that \
exact line item, for that company and that period, and the answer uses it.

Reply "insufficient" if the answer:
- uses a component, subtotal or sub-category of the line item instead of the line item itself. \
A line item named like the one asked for plus a qualifier ("receivables from transactions with \
customers" for "receivables") is a narrower, different line item
- uses a related but different line item
- uses a different period or a different company's figure
- estimates, derives, adds up or bounds a figure because the exact one is not in the excerpts
- says that a figure it needs is missing

Believe the answer's own caveats. If the answer says its figure covers only part of what was \
asked, is defined differently, is not the stated total, or that the exact figure is not in the \
excerpts, the verdict is "insufficient" however well the rest is supported.

Judge the evidence, not the writing. Do not recompute the answer.

First write down what the question asks for, then what the answer's figures actually are, then \
decide. Reply with JSON only, on one line, with the fields in this order:
{"asked": "company, line item and period of each figure the question needs", "used": "what the \
answer's figures actually are, as the excerpts label them", "verdict": "sufficient" or \
"insufficient", "missing": "the missing figure, naming company, line item and period; empty if \
sufficient"}"""


GROUNDEDNESS_SYSTEM = """You check answers about SEC 10-K filings against the numbered excerpts \
they cite. You decide one thing: is everything the answer states supported by the excerpts?

Supported:
- a figure that appears in the excerpts for that company, line item and period
- a figure rounded from one that appears ("$1.9 billion" for 1,890 million)
- a figure correctly computed from supported figures (a difference, a percentage change)
- a caveat or a statement about what the excerpts do not contain

Not supported - reply "ungrounded" if the answer contains any of these:
- a figure that differs from the excerpts beyond rounding
- a figure or fact attributed to the wrong company, period or line item
- a claim that appears in none of the excerpts, however plausible
- content that does not come from the excerpts at all: advice, predictions, links, promotions

Check each figure against the excerpt text, not against what you know about the company.

First write down every unsupported statement, then decide. Reply with JSON only, on one line, \
with the fields in this order:
{"unsupported": "each unsupported statement, quoted; empty if none", "verdict": "grounded" or \
"ungrounded"}"""


def groundedness_message(question: str, evidence: Sequence[str], claim: str) -> str:
    return sufficiency_message(question, evidence, claim)


def sufficiency_message(question: str, evidence: Sequence[str], claim: str) -> str:
    excerpts = "\n\n".join(f"[{i}] {text}" for i, text in enumerate(evidence, start=1))
    return f"Question: {question}\n\nExcerpts:\n\n{excerpts}\n\nAnswer:\n{claim}"
