"""Would a second, different retrieval find the evidence the baseline missed?

    python -m llm_reliability.evals.retry_precheck

Free: retrieval runs locally and nothing calls a model. It decides Phase 3's retry
strategy before anything is spent, the way the Phase 2c depth pre-check decided that
reranking should come before routing.

The baseline is retrieval-bound (decisions.md #28). Every failed call lacks a required
figure in all of its excerpts, so a critic can only help by triggering a retrieval that
brings that figure in. Three candidate retries, each given the same budget - five new
excerpts on top of the first pass's five, so the second answer would see at most ten:

* **missing** - the question plus the answer's own account of what is missing. Every
  decline says it ("Target's consolidated statement of financial position ... would be
  needed"); the wrong answers say it in their caveat ("not total receivables").
* **decompose** - one query per figure the question needs: "How did X change between
  D1 and D2?" becomes "X as of D1" and "X as of D2"; "Which company ..., A or B?"
  becomes one query per company. Derived from the question text by rule, as a stand-in
  for an LLM decomposer - never from the golden labels, which a real system lacks.
* **deeper** - the same question, ranks 6-10.
* **combined** - the decomposed queries and the deeper ranks together, round-robin,
  within the same budget. Whether one retry can serve every question type, or the
  retry has to branch by type, decides how the Phase 3 loop is shaped.

Recovery is judged on the excerpt text (`text_coverage`), not the golden labels, which
undercount.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import date
from typing import Any

from llm_reliability.evals.answer_grading import Excerpt, text_coverage
from llm_reliability.evals.golden import GoldenQuestion
from llm_reliability.rag.prompts import ABSTAIN_PHRASE
from llm_reliability.rag.retrieval import SearchBackend
from llm_reliability.rag.store import SearchResult

STRATEGIES = ("missing", "decompose", "deeper", "combined")
RETRY_BUDGET = 5

# Sentences that say what an answer could not find.
_MISSING = re.compile(
    r"\b(missing|need(?:ed)?|not include|do(?:es)? not|no\s|none of|lack|only|not total|"
    r"isn't|is not|would be)\b",
    re.IGNORECASE,
)
_CHANGE = re.compile(r"^How did (?P<item>.+?) change between (?P<d1>.+?) and (?P<d2>.+?)\?$")
_COMPARISON = re.compile(r"^Which company (?P<pred>.+?),\s*(?P<a>[A-Z]\w+) or (?P<b>[A-Z]\w+)\?$")
_COMPARATIVE = re.compile(r"\b(higher|more|larger|greater|bigger)\s+", re.IGNORECASE)


def missing_statement(answer: str) -> str:
    """The sentences of an answer that describe what it could not find."""
    body = answer.replace(ABSTAIN_PHRASE, " ")
    sentences = re.split(r"(?<=[.!?])\s+|\n+", body)
    picked = [s.strip(" -*") for s in sentences if _MISSING.search(s)]
    return " ".join(p for p in picked if p) or body.strip()


def decompose(question: str) -> list[str]:
    """One query per figure the question needs, or [] when it needs only one."""
    if m := _CHANGE.match(question):
        return [f"{m['item']} as of {m['d1']}", f"{m['item']} as of {m['d2']}"]
    if m := _COMPARISON.match(question):
        predicate = _COMPARATIVE.sub("", m["pred"])
        return [f"{company} {predicate}" for company in (m["a"], m["b"])]
    return []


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


def as_excerpt(result: SearchResult) -> Excerpt:
    chunk = result.chunk
    return Excerpt(chunk.doc_id, chunk.char_start, chunk.char_end, chunk.source_text)


@dataclass(frozen=True)
class Attempt:
    question_id: str
    run: int
    category: str
    outcome: str
    strategy: str
    queries: list[str]
    new_excerpts: list[str]
    before: list[bool]
    after: list[bool]

    @property
    def recovered(self) -> bool:
        return all(self.after)


class CachedSearch:
    """Retrieval is deterministic, and the three runs of a question share most queries."""

    def __init__(self, backend: SearchBackend) -> None:
        self._backend = backend
        self._cache: dict[tuple[str, int], list[SearchResult]] = {}

    def __call__(self, query: str, k: int) -> list[SearchResult]:
        key = (query, k)
        if key not in self._cache:
            self._cache[key] = list(self._backend.search(query, k=k).results)
        return self._cache[key]


def attempt(
    search: CachedSearch,
    question: GoldenQuestion,
    answer: dict[str, Any],
    outcome: str,
    strategy: str,
) -> Attempt | None:
    first = tuple(Excerpt(**e) for e in answer["excerpts"])
    seen = {f"{e.doc_id}:{e.char_start}" for e in first}

    if strategy == "missing":
        queries = [f"{question.question} {missing_statement(answer['text'])}"]
        lists = [search(queries[0], RETRY_BUDGET * 2)]
    elif strategy == "decompose":
        queries = decompose(question.question)
        if not queries:
            return None
        lists = [search(q, RETRY_BUDGET * 2) for q in queries]
    elif strategy == "combined":
        # One retry for every question type: the sub-queries and the deeper ranks share
        # the same five-excerpt budget, round-robin.
        queries = decompose(question.question) + [question.question]
        lists = [search(q, RETRY_BUDGET * 2) for q in queries]
    else:
        queries = [question.question]
        lists = [search(question.question, RETRY_BUDGET * 2)]

    # The first pass is identified by position, not chunk id, because the baseline file
    # stores excerpts without ids. Rebuild the same key for the retry's results.
    keyed = [
        [r for r in results if f"{r.chunk.doc_id}:{r.chunk.char_start}" not in seen]
        for results in lists
    ]
    new = retry_excerpts(keyed, set())
    combined = first + tuple(as_excerpt(r) for r in new)
    return Attempt(
        question_id=question.id,
        run=answer["run"],
        category=question.category,
        outcome=outcome,
        strategy=strategy,
        queries=queries,
        new_excerpts=[f"{r.chunk.doc_id}:{r.chunk.char_start}" for r in new],
        before=text_coverage(question, first),
        after=text_coverage(question, combined),
    )


def summarize(attempts: list[Attempt]) -> dict[str, Any]:
    by_strategy: dict[str, dict[str, Any]] = {}
    calls = sorted({(a.question_id, a.run) for a in attempts})
    for strategy in STRATEGIES:
        mine = [a for a in attempts if a.strategy == strategy]
        per_category: dict[str, list[bool]] = defaultdict(list)
        for a in mine:
            per_category[a.category].append(a.recovered)
        by_strategy[strategy] = {
            "applicable": len(mine),
            "recovered": sum(a.recovered for a in mine),
            "by_category": {c: f"{sum(v)}/{len(v)}" for c, v in sorted(per_category.items())},
            "recovered_ids": sorted({a.question_id for a in mine if a.recovered}),
        }
    # The ceiling: a call recovered by at least one strategy.
    best = {
        key for key in calls if any(a.recovered for a in attempts if (a.question_id, a.run) == key)
    }
    return {
        "failed_calls": len(calls),
        "by_strategy": by_strategy,
        "recovered_by_any": len(best),
        "never_recovered": sorted({qid for qid, run in calls if (qid, run) not in best}),
    }


def main(argv: list[str] | None = None) -> int:
    from llm_reliability.config import load_settings
    from llm_reliability.evals.golden import load_questions
    from llm_reliability.rag.embeddings import LocalEmbedder
    from llm_reliability.rag.retrieval import Retriever
    from llm_reliability.rag.routing import load_filings
    from llm_reliability.rag.stack import StackConfig, build_retriever
    from llm_reliability.rag.store import ChunkStore

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    settings = load_settings()
    evals = settings.data_path / "evals"
    baseline = json.loads(
        (evals / f"answers-baseline-{settings.generation_model}.json").read_text("utf-8")
    )
    questions = {q.id: q for q in load_questions(settings.data_path / "golden" / "questions.jsonl")}
    answers = {(a["question_id"], a["run"]): a for a in baseline["answers"]}

    stack = StackConfig()
    search = CachedSearch(
        build_retriever(
            Retriever(LocalEmbedder(), ChunkStore(settings.chroma_path)),
            load_filings(settings.corpus_path / "manifest.json"),
            stack,
        )
    )

    # Sanity check: the stack must still return exactly what the baseline saw, or the
    # retry is being compared against a first pass that no longer exists.
    probe = baseline["answers"][0]
    fresh = search(questions[probe["question_id"]].question, 5)
    saved = [(e["doc_id"], e["char_start"]) for e in probe["excerpts"]]
    if [(r.chunk.doc_id, r.chunk.char_start) for r in fresh] != saved:
        raise SystemExit("retrieval no longer reproduces the baseline's first pass; stopping")

    failed = [g for g in baseline["grades"] if g["outcome"] in ("abstained", "wrong")]
    attempts: list[Attempt] = []
    for g in failed:
        question, answer = questions[g["question_id"]], answers[(g["question_id"], g["run"])]
        for strategy in STRATEGIES:
            result = attempt(search, question, answer, g["outcome"], strategy)
            if result:
                attempts.append(result)
                mark = "RECOVERED" if result.recovered else ""
                print(
                    f"  {g['question_id']} run {g['run']} {strategy:<9} "
                    f"{result.before} -> {result.after}  {mark}",
                    flush=True,
                )

    # The safety sample: unanswerable questions the model declined. There is no figure to
    # recover, so the point is what a retry would put in front of the model - the
    # material that could pull it into answering.
    safety: list[dict[str, Any]] = []
    for g in baseline["grades"]:
        if g["outcome"] != "abstained_model":
            continue
        answer = answers[(g["question_id"], g["run"])]
        query = f"{questions[g['question_id']].question} {missing_statement(answer['text'])}"
        seen = {f"{e['doc_id']}:{e['char_start']}" for e in answer["excerpts"]}
        new = retry_excerpts(
            [
                [
                    r
                    for r in search(query, RETRY_BUDGET * 2)
                    if f"{r.chunk.doc_id}:{r.chunk.char_start}" not in seen
                ]
            ],
            set(),
        )
        safety.append(
            {
                "question_id": g["question_id"],
                "run": g["run"],
                "query": query,
                "new_excerpts": [
                    {"doc": r.chunk.doc_id, "preview": " ".join(r.chunk.source_text.split())[:120]}
                    for r in new
                ],
            }
        )

    summary = summarize(attempts)
    print("\n" + "=" * 70)
    print(f"failed calls: {summary['failed_calls']}")
    for strategy, s in summary["by_strategy"].items():
        print(
            f"  {strategy:<9} recovered {s['recovered']:>2}/{s['applicable']:<2}  "
            f"{s['by_category']}  {s['recovered_ids']}"
        )
    print(f"recovered by any strategy: {summary['recovered_by_any']}/{summary['failed_calls']}")
    print(f"never recovered: {summary['never_recovered']}")
    print("\nsafety sample - what a 'missing' retry would hand the model:")
    for s in safety:
        if s["run"] == 1:
            print(f"  {s['question_id']}: {[e['doc'] for e in s['new_excerpts']]}")
            for e in s["new_excerpts"][:2]:
                print(f"      {e['preview']}")

    out = evals / "retry-precheck.json"
    out.write_text(
        json.dumps(
            {
                "date": str(date.today()),
                "baseline": f"answers-baseline-{settings.generation_model}.json",
                "stack": stack.as_dict(),
                "retry_budget": RETRY_BUDGET,
                "summary": summary,
                "attempts": [asdict(a) | {"recovered": a.recovered} for a in attempts],
                "safety_sample": safety,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
