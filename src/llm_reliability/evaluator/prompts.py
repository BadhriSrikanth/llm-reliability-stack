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
- uses a component, subtotal or sub-category of the line item instead of the line item itself
- uses a related but different line item
- uses a different period or a different company's figure
- estimates, derives, adds up or bounds a figure because the exact one is not in the excerpts
- says that a figure it needs is missing

Judge the evidence, not the writing. Do not recompute the answer.

Reply with JSON only, on one line:
{"verdict": "sufficient" or "insufficient", "missing": "the missing figure, naming company, \
line item and period; empty if sufficient"}"""


def sufficiency_message(question: str, evidence: Sequence[str], claim: str) -> str:
    excerpts = "\n\n".join(f"[{i}] {text}" for i, text in enumerate(evidence, start=1))
    return f"Question: {question}\n\nExcerpts:\n\n{excerpts}\n\nAnswer:\n{claim}"
