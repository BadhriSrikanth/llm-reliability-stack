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
from dataclasses import dataclass, field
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
from llm_reliability.rag import rerank
from llm_reliability.rag.embeddings import LocalEmbedder
from llm_reliability.rag.multidoc import MultiDocRetriever
from llm_reliability.rag.rerank import CrossEncoderReranker, RerankingRetriever
from llm_reliability.rag.retrieval import Retrieval, Retriever
from llm_reliability.rag.routing import MetadataRouter, load_filings
from llm_reliability.rag.store import ChunkStore


@dataclass(frozen=True)
class Pass:
    name: str
    results: list[QuestionResult]
    overall: Metrics
    per_category: dict[str, Metrics]
    misses: list[dict[str, Any]]
    latency_p50_s: float
    latency_p95_s: float
    routing: list[dict[str, Any]] = field(default_factory=list)

    @property
    def routing_summary(self) -> dict[str, float] | None:
        """Mean routing recall and precision, plus how often the route was exact.

        Recall is the number that matters: a filing the router omitted cannot be
        searched, and the question drops to zero. Low precision only widens the
        search, which is survivable.
        """
        if not self.routing:
            return None
        n = len(self.routing)
        return {
            "recall": sum(r["recall"] for r in self.routing) / n,
            "precision": sum(r["precision"] for r in self.routing) / n,
            "exact": sum(1.0 for r in self.routing if not r["unreachable_groups"]) / n,
        }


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
    retriever: Retriever | RerankingRetriever | MultiDocRetriever,
    questions: list[GoldenQuestion],
    ks: tuple[int, ...],
    filtered: bool,
) -> Pass:
    max_k = max(ks)
    results: list[QuestionResult] = []
    misses: list[dict[str, Any]] = []
    latencies: list[float] = []
    routing: list[dict[str, Any]] = []

    for question in questions:
        if not question.answerable:
            continue

        where = _doc_filter(question) if filtered else None
        retrieval = retriever.search(question.question, k=max_k, where=where)
        latencies.append(retrieval.latency_s)

        # Routing can fail in its own distinctive way, so it is scored separately
        # rather than inferred from recall. The spans give ground truth for free.
        route = getattr(retriever, "last_route", None)
        if route is not None and not filtered:
            needed = set(question.doc_ids)
            routed = set(route.doc_ids)
            # Recall is measured over evidence *groups*, not documents. A figure
            # stated in three filings is one requirement, and routing to any one of
            # them satisfies it - counting documents would penalise a route that
            # omitted a redundant alternative and understate the router.
            reachable = [
                group
                for group in question.groups
                if any(s.doc_id in routed for s in question.alternatives(group))
            ]
            unreachable = [g for g in question.groups if g not in reachable]
            routing.append(
                {
                    "id": question.id,
                    "needed": sorted(needed),
                    "routed": sorted(routed),
                    "unreachable_groups": unreachable,
                    "recall": len(reachable) / len(question.groups) if question.groups else 1.0,
                    "precision": len(needed & routed) / len(routed) if routed else 0.0,
                }
            )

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

    ordered = sorted(latencies)
    return Pass(
        name=name,
        results=results,
        overall=score(results, ks),
        per_category=score_by_category(results, ks),
        misses=misses,
        latency_p50_s=_percentile(ordered, 0.50),
        latency_p95_s=_percentile(ordered, 0.95),
        routing=routing,
    )


def _percentile(ordered: list[float], fraction: float) -> float:
    """Nearest-rank percentile. Reranking trades speed for quality and the trade
    should be visible rather than assumed."""
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))
    return ordered[index]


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
    lines.append(f"latency p50 {run.latency_p50_s:.3f}s  p95 {run.latency_p95_s:.3f}s")
    summary = run.routing_summary
    if summary:
        lines.append(
            f"routing  recall {summary['recall']:.2f}  "
            f"precision {summary['precision']:.2f}  exact {summary['exact']:.2f}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score retrieval against the golden set.")
    parser.add_argument("--k", default="1,3,5,10", help="cutoffs, comma separated")
    parser.add_argument("--show-misses", action="store_true", help="print what came back instead")
    parser.add_argument("--out", type=Path, default=None, help="results JSON path")
    parser.add_argument(
        "--rerank",
        nargs="?",
        const=rerank.DEFAULT_MODEL,
        default=None,
        metavar="MODEL",
        help=f"rerank with a cross-encoder (default {rerank.DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--candidates",
        type=int,
        default=rerank.DEFAULT_CANDIDATES,
        help="candidates fetched before reranking",
    )
    parser.add_argument(
        "--no-context-header",
        action="store_true",
        help="rerank the bare filing text instead of the chunk's provenance header plus text",
    )
    parser.add_argument(
        "--route",
        action="store_true",
        help="route each question to filings and search them separately, merging round-robin",
    )
    parser.add_argument(
        "--max-documents",
        type=int,
        default=6,
        help="most filings a single question may be routed to",
    )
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
    backend: Retriever | RerankingRetriever | MultiDocRetriever = Retriever(embedder, store)
    if args.rerank:
        backend = RerankingRetriever(
            retriever=backend,
            reranker=CrossEncoderReranker(
                model_name=args.rerank,
                use_context_header=not args.no_context_header,
            ),
            candidates=args.candidates,
        )

    # Routing wraps the reranking backend rather than the other way round, so each
    # filing's results are reranked *before* the merge. Reranking the merged list
    # would let the cross-encoder re-sort by score and rebuild the very imbalance
    # the merge exists to prevent.
    if args.route:
        backend = MultiDocRetriever(
            router=MetadataRouter(load_filings(settings.corpus_path / "manifest.json")),
            backend=backend,
            max_documents=args.max_documents,
        )

    answerable = [q for q in questions if q.answerable]
    stage = (
        f"rerank={args.rerank} candidates={args.candidates} "
        f"header={not args.no_context_header}"
        if args.rerank
        else "rerank=off"
    )
    stage += f", route={'on' if args.route else 'off'}"
    print(
        f"{len(questions)} questions ({len(answerable)} answerable, scored), "
        f"{store.count()} chunks, k={ks}, {stage}\n"
    )

    passes = [
        run_pass("routed" if args.route else "unfiltered", backend, questions, ks, filtered=False),
        run_pass("oracle (ceiling)", backend, questions, ks, filtered=True),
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
                    "rerank_model": args.rerank,
                    "rerank_candidates": args.candidates if args.rerank else None,
                    "rerank_context_header": (not args.no_context_header) if args.rerank else None,
                    "routing": bool(args.route),
                    "max_documents": args.max_documents if args.route else None,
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
                        "routing_summary": run.routing_summary,
                        "routing": run.routing,
                        "latency_p50_s": round(run.latency_p50_s, 4),
                        "latency_p95_s": round(run.latency_p95_s, 4),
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
