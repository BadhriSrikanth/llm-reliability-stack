"""Runs the golden set through retrieval and reports recall@k and MRR.

Two passes:

* **unfiltered** - the honest baseline. What the pipeline faces at runtime, when
  nothing has told it which company or year the question is about.
* **filtered** - retrieval restricted to the documents that actually hold the
  answer. Not achievable today; it is the ceiling a perfect query-understanding
  step would reach. The gap between the two says whether building query
  understanding is worth more than improving the embedding.

Unanswerable questions are loaded but not scored here: they have no span to hit,
and testing abstention is an answer-stage behaviour that needs a model.

No API key and no spend - embedding runs locally and the corpus is already ingested.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from llm_reliability.config import load_settings
from llm_reliability.evals.golden import GoldenQuestion, load_questions
from llm_reliability.evals.retrieval_metrics import (
    Metrics,
    QuestionResult,
    score,
    score_by_category,
)
from llm_reliability.rag.embeddings import LocalEmbedder
from llm_reliability.rag.retrieval import Retrieval, Retriever
from llm_reliability.rag.store import ChunkStore


@dataclass(frozen=True)
class Pass:
    name: str
    results: list[QuestionResult]
    overall: Metrics
    per_category: dict[str, Metrics]
    misses: list[dict[str, Any]]


def rank_evidence(retrieval: Retrieval, question: GoldenQuestion) -> tuple[int | None, ...]:
    """For each evidence group, the best rank at which any of its alternative
    locations was covered.

    The doc_id check is not optional: character 203,125 exists in every filing, so
    without it a Walmart chunk could 'cover' a Kroger span.
    """
    ranks: list[int | None] = []
    for group in question.groups:
        best: int | None = None
        for position, result in enumerate(retrieval.results, start=1):
            chunk = result.chunk
            if any(
                chunk.doc_id == span.doc_id and chunk.overlaps(span.start, span.end)
                for span in question.alternatives(group)
            ):
                best = position
                break
        ranks.append(best)
    return tuple(ranks)


def _doc_filter(question: GoldenQuestion) -> dict[str, Any] | None:
    """Restrict search to the filings holding the answer.

    Filtering on doc_id rather than ticker/year because a cross-company question
    spans two companies and has no single ticker to narrow to.
    """
    doc_ids = question.doc_ids
    return {"doc_id": {"$in": doc_ids}} if doc_ids else None


def run_pass(
    name: str,
    retriever: Retriever,
    questions: list[GoldenQuestion],
    ks: tuple[int, ...],
    filtered: bool,
) -> Pass:
    max_k = max(ks)
    results: list[QuestionResult] = []
    misses: list[dict[str, Any]] = []

    for question in questions:
        if not question.answerable:
            continue

        where = _doc_filter(question) if filtered else None
        retrieval = retriever.search(question.question, k=max_k, where=where)
        ranks = rank_evidence(retrieval, question)
        result = QuestionResult(
            question_id=question.id, category=question.category, evidence_ranks=ranks
        )
        results.append(result)

        # A miss is a requirement no retrieved chunk satisfied, by any of its
        # alternatives. Those are worth reading: the suspect is the retriever or the label.
        if not result.hit_all(max_k):
            misses.append(
                {
                    "id": question.id,
                    "question": question.question,
                    "category": question.category,
                    "groups": question.groups,
                    "evidence_ranks": list(ranks),
                    "wanted": [
                        f"{g}: " + ", ".join(
                            f"{s.doc_id}[{s.start}:{s.end}]" for s in question.alternatives(g)
                        )
                        for g in question.groups
                    ],
                    "returned": [
                        f"{r.chunk.doc_id}[{r.chunk.char_start}:{r.chunk.char_end}] "
                        f"score={r.score:.3f}"
                        for r in retrieval.results[:5]
                    ],
                }
            )

    return Pass(
        name=name,
        results=results,
        overall=score(results, ks),
        per_category=score_by_category(results, ks),
        misses=misses,
    )


def _table(run: Pass, ks: tuple[int, ...]) -> str:
    header = (
        " ".join(f"{'any@' + str(k):>6}" for k in ks)
        + "  "
        + " ".join(f"{'all@' + str(k):>6}" for k in ks)
    )
    lines = [run.name.upper(), f"{'category':<16}{header}     MRR    n"]
    for name, metrics in list(run.per_category.items()) + [("OVERALL", run.overall)]:
        anys = " ".join(f"{metrics.recall_any[k]:6.2f}" for k in ks)
        alls = " ".join(f"{metrics.recall_all[k]:6.2f}" for k in ks)
        lines.append(f"{name:<16}{anys}  {alls}  {metrics.mrr:6.3f}  {metrics.n:3d}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score retrieval against the golden set.")
    parser.add_argument("--k", default="1,3,5,10", help="cutoffs, comma separated")
    parser.add_argument("--show-misses", action="store_true", help="print what came back instead")
    parser.add_argument("--out", type=Path, default=None, help="results JSON path")
    args = parser.parse_args(argv)

    ks = tuple(sorted({int(k) for k in args.k.split(",")}))
    settings = load_settings()
    questions_path = settings.data_path / "golden" / "questions.jsonl"
    questions = load_questions(questions_path)

    store = ChunkStore(settings.chroma_path)
    if store.count() == 0:
        print("The vector store is empty. Run: python -m llm_reliability.rag.ingest")
        return 1

    embedder = LocalEmbedder()
    retriever = Retriever(embedder, store)

    answerable = [q for q in questions if q.answerable]
    print(
        f"{len(questions)} questions ({len(answerable)} answerable, scored), "
        f"{store.count()} chunks, k={ks}\n"
    )

    passes = [
        run_pass("unfiltered", retriever, questions, ks, filtered=False),
        run_pass("filtered (ceiling)", retriever, questions, ks, filtered=True),
    ]

    for run in passes:
        print(_table(run, ks))
        print()

    if args.show_misses:
        for run in passes:
            if not run.misses:
                print(f"--- no misses: {run.name} ---\n")
                continue
            print(f"--- misses: {run.name} ---")
            for miss in run.misses:
                print(f"\n{miss['id']}  {miss['question']}")
                print(f"  ranks   {dict(zip(miss['groups'], miss['evidence_ranks'], strict=True))}")
                for line in miss["wanted"]:
                    print(f"  wanted  {line}")
                for line in miss["returned"]:
                    print(f"  got     {line}")
            print()

    out = args.out or settings.data_path / "evals" / f"retrieval-baseline-{date.today()}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    # The configuration travels with the numbers. A metric without its settings is
    # not reproducible, and the point of a baseline is showing that it moved later.
    out.write_text(
        json.dumps(
            {
                "date": str(date.today()),
                "config": {
                    "embedding_model": embedder.model_name,
                    "chunks_in_store": store.count(),
                    "questions_file": str(questions_path.relative_to(settings.data_path.parent)),
                    "questions_total": len(questions),
                    "questions_scored": len(answerable),
                    "ks": list(ks),
                    "python": platform.python_version(),
                },
                "passes": {
                    run.name: {
                        "overall": run.overall.as_dict(),
                        "by_category": {c: m.as_dict() for c, m in run.per_category.items()},
                        "per_question": [
                            {
                                "id": r.question_id,
                                "category": r.category,
                                "evidence_ranks": list(r.evidence_ranks),
                            }
                            for r in run.results
                        ],
                        "misses": run.misses,
                    }
                    for run in passes
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
