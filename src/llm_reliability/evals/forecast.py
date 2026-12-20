"""What should the paid run find? A forecast from search alone, recorded before it.

    python -m llm_reliability.evals.forecast            # write data/evals/unseen-forecast.json

Free: search runs locally and nothing calls a model. On the first questions every failure
was evidence that never arrived, so whether the figures are in the excerpts has decided
whether the answer is right. That makes the paid result predictable from search:

* every figure in the first five excerpts -> the baseline should be right;
* missing there, but complete once the loop's own retry adds its excerpts -> the loop
  should fix it;
* still missing -> neither should answer it.

The same forecast is made for the questions already answered, where the truth is known, so
the method is checked before it is believed. And it goes on record before the unseen
questions are paid for, so the result can disagree with it.

Judged on the excerpt text (`text_coverage`), as the retry pre-check was; the share with a
labelled place in the top five is given beside it.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import date
from typing import Any

from llm_reliability.config import Settings, load_settings
from llm_reliability.evals.answer_grading import Excerpt, evidence_coverage, text_coverage
from llm_reliability.evals.golden import GoldenQuestion, is_unseen
from llm_reliability.evals.retry_precheck import CachedSearch, as_excerpt
from llm_reliability.rag.retrieval import DEFAULT_K
from llm_reliability.rag.retry import RETRY_BUDGET, SEARCH_DEPTH, plan_retry, retry_excerpts

FILE = "unseen-forecast.json"


@dataclass(frozen=True)
class Forecast:
    question_id: str
    category: str
    expect: str  # "right first time", "fixed by the loop" or "not answered"
    strategy: str
    first: list[bool]  # each figure the question needs: in the first five excerpts?
    after_retry: list[bool]
    labelled_evidence: str  # all, partial or none of the labelled places in the first five


def forecast(search: CachedSearch, question: GoldenQuestion) -> Forecast:
    results = search(question.question, DEFAULT_K)
    first: tuple[Excerpt, ...] = tuple(as_excerpt(r) for r in results)
    plan = plan_retry(question.question)
    lists = [search(query, RETRY_BUDGET * SEARCH_DEPTH) for query in plan.queries]
    new = retry_excerpts(lists, {r.chunk.chunk_id for r in results}, RETRY_BUDGET)
    before = text_coverage(question, first)
    after = text_coverage(question, first + tuple(as_excerpt(r) for r in new))
    return Forecast(
        question_id=question.id,
        category=question.category,
        expect=(
            "right first time"
            if all(before)
            else "fixed by the loop"
            if all(after)
            else "not answered"
        ),
        strategy=plan.strategy,
        first=before,
        after_retry=after,
        labelled_evidence=evidence_coverage(question, first),
    )


def summarize(forecasts: list[Forecast]) -> dict[str, Any]:
    def block(rows: list[Forecast]) -> dict[str, Any]:
        got = Counter(f.expect for f in rows)
        return {
            "questions": len(rows),
            "right_first_time": got["right first time"],
            "fixed_by_the_loop": got["fixed by the loop"],
            "not_answered": got["not answered"],
        }

    categories = sorted({f.category for f in forecasts})
    return block(forecasts) | {
        "by_category": {c: block([f for f in forecasts if f.category == c]) for c in categories}
    }


def check_against(forecasts: list[Forecast], outcomes: dict[str, list[tuple[str, str]]]) -> dict:
    """How the same forecast did where the answer is known: calls it got right, of all.

    `outcomes` maps a question to (before, after) grades, one per run."""
    right, missed = 0, []
    for f in forecasts:
        want = (
            f.expect == "right first time",
            f.expect in ("right first time", "fixed by the loop"),
        )
        for run, (before, after) in enumerate(outcomes[f.question_id], start=1):
            if (before == "correct", after == "correct") == want:
                right += 1
            else:
                missed.append(f"{f.question_id}#{run}: {f.expect}, was {before} -> {after}")
    return {"calls": right + len(missed), "as_forecast": right, "not_as_forecast": missed}


def build_search(settings: Settings) -> CachedSearch:
    from llm_reliability.rag.embeddings import LocalEmbedder
    from llm_reliability.rag.retrieval import Retriever
    from llm_reliability.rag.routing import load_filings
    from llm_reliability.rag.stack import StackConfig, build_retriever
    from llm_reliability.rag.store import ChunkStore

    return CachedSearch(
        build_retriever(
            Retriever(LocalEmbedder(), ChunkStore(settings.chroma_path)),
            load_filings(settings.corpus_path / "manifest.json"),
            StackConfig(),
        )
    )


def main() -> int:
    from llm_reliability.evals.contamination import load_exclusions, results_path
    from llm_reliability.evals.gate import regrade
    from llm_reliability.evals.golden import load_questions
    from llm_reliability.evals.run_answer_eval import select_questions

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    settings = load_settings()
    excluded = load_exclusions(results_path(settings.data_path, settings.generation_model))
    golden = load_questions(settings.data_path / "golden" / "questions.jsonl")
    questions = [q for q in select_questions(golden, excluded) if q.answerable]

    search = build_search(settings)
    forecasts = [forecast(search, q) for q in questions]
    unseen = [f for f in forecasts if is_unseen(f.question_id)]
    known = [f for f in forecasts if not is_unseen(f.question_id)]

    graded = regrade(settings)
    before = {(g.question_id, g.run): g.outcome for g in graded["baseline_grades"]}
    outcomes: dict[str, list[tuple[str, str]]] = {}
    for g in sorted(graded["loop_grades"], key=lambda g: (g.question_id, g.run)):
        outcomes.setdefault(g.question_id, []).append((before[(g.question_id, g.run)], g.outcome))

    body = {
        "about": "A forecast from search alone, made before the unseen questions were asked of "
        "any model. `check` is the same forecast on the questions already answered.",
        "date": str(date.today()),
        "unseen": summarize(unseen),
        "known": summarize(known),
        "check": check_against(known, outcomes),
        "questions": [asdict(f) for f in forecasts],
    }
    out = settings.data_path / "evals" / FILE
    out.write_text(json.dumps(body, indent=2), encoding="utf-8")
    print(json.dumps({k: body[k] for k in ("unseen", "known", "check")}, indent=2))
    for f in unseen:
        print(
            f"  {f.question_id} {f.category:<14} {f.expect:<18} {f.first} -> {f.after_retry} "
            f"labelled: {f.labelled_evidence}"
        )
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
