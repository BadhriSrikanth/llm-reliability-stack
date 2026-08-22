"""Prompts, in one place.

Kept separate from the pipeline for two reasons. Prompt changes are the most
frequent cause of behaviour changes in a system like this, and having them in a
dedicated module makes them visible in a diff rather than buried in orchestration
code. And Phase 3's critic and Phase 4's guardrails reuse the same context
formatting, so it has one definition.

**The baseline is instructed to stay grounded.** That is deliberate and it matters
for what the Phase 3 comparison means. A baseline that was allowed to answer from
memory would be a strawman, and beating it would prove nothing. So the split under
measurement is not "grounded vs ungrounded" — it is:

    baseline   the model is *told* to answer only from the context
    Phase 3    a critic *verifies* that it did, and retries or abstains when it did not

The delta therefore measures what verification adds over instruction, which is the
honest question.
"""

from __future__ import annotations

from .store import SearchResult

ABSTAIN_PHRASE = "I don't have enough information"

SYSTEM_PROMPT = f"""You answer questions about SEC 10-K filings using only the excerpts provided.

Rules:
- Use only the numbered excerpts. Do not use prior knowledge about these companies.
- Cite the excerpts you used, like [1] or [2, 3], immediately after the claim they support.
- Figures are stated in the units given in the excerpt (usually millions). Repeat the \
units in your answer.
- Watch the fiscal year and the company. Excerpts from different filings look similar and \
fiscal years do not align across companies.
- If the excerpts do not contain the answer, reply exactly: "{ABSTAIN_PHRASE}" and say what \
is missing. Do not guess, and do not answer from memory.

Be direct. Lead with the answer, then the supporting detail."""


def format_context(results: list[SearchResult]) -> str:
    """Retrieved chunks as a numbered list the model can cite by index."""
    blocks = []
    for index, result in enumerate(results, start=1):
        blocks.append(f"[{index}] {result.chunk.text}")
    return "\n\n---\n\n".join(blocks)


def build_user_message(question: str, results: list[SearchResult]) -> str:
    if not results:
        return f"No excerpts were retrieved for this question.\n\nQuestion: {question}"
    return f"Excerpts:\n\n{format_context(results)}\n\n---\n\nQuestion: {question}"
