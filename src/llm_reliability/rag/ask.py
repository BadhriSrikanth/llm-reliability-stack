"""Ask the corpus a question.

    python -m llm_reliability.rag.ask "what was Walmart's operating income in FY2024?"
    python -m llm_reliability.rag.ask "how many warehouses?" --ticker COST --year 2025
    python -m llm_reliability.rag.ask "gross margin trend" --k 8 --quiet

Prints the retrieved excerpts *before* the answer, deliberately. When an answer is
wrong you need to know immediately whether retrieval failed or generation did, and
those call for completely different fixes. Hiding the evidence behind the answer
makes that diagnosis slower every single time.
"""

from __future__ import annotations

import argparse
import logging
import sys

from ..config import load_settings
from ..llm import build_client
from .embeddings import LocalEmbedder
from .pipeline import Answer, BaselineRAG
from .retrieval import DEFAULT_K, Retriever, build_filter
from .routing import load_filings
from .stack import build_retriever
from .store import ChunkStore

SEPARATOR = "-" * 78


def print_sources(answer: Answer, preview_chars: int) -> None:
    print(f"\nRetrieved {len(answer.sources)} excerpts in {answer.retrieval_s:.2f}s")
    print(SEPARATOR)
    for index, result in enumerate(answer.sources, start=1):
        meta = result.chunk.metadata
        cited = "*" if index in answer.cited_indices else " "
        print(
            f"{cited}[{index}] {result.score:.3f}  {meta.get('ticker', '?')} "
            f"FY{meta.get('fiscal_year', '?')}  "
            f"chars {result.chunk.char_start:,}-{result.chunk.char_end:,}"
        )
        if preview_chars:
            body = result.chunk.source_text[:preview_chars].replace("\n", " ")
            print(f"      {body}{'...' if len(result.chunk.source_text) > preview_chars else ''}")
    if answer.sources:
        print("\n  * = cited in the answer")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ask the filings corpus a question.")
    parser.add_argument("question")
    parser.add_argument("--k", type=int, default=DEFAULT_K, help="excerpts to retrieve")
    parser.add_argument("--ticker", help="restrict to one company, e.g. WMT")
    parser.add_argument("--year", type=int, help="restrict to one fiscal year")
    parser.add_argument("--preview", type=int, default=160, help="chars of each excerpt to show")
    parser.add_argument("--quiet", action="store_true", help="answer only, no excerpts")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    settings = load_settings()

    store = ChunkStore(settings.chroma_path)
    if store.count() == 0:
        print(
            f"No chunks in {settings.chroma_path}. Run: python -m llm_reliability.rag.ingest",
            file=sys.stderr,
        )
        return 1

    # The same stack the answer eval measures. An explicit --ticker/--year bypasses
    # the router but is still reranked.
    rag = BaselineRAG(
        retriever=build_retriever(
            Retriever(LocalEmbedder(), store),
            load_filings(settings.corpus_path / "manifest.json"),
        ),
        client=build_client(settings),
        model=settings.generation_model,
        max_tokens=settings.max_tokens,
    )

    answer = rag.ask(
        args.question,
        k=args.k,
        where=build_filter(ticker=args.ticker, fiscal_year=args.year),
    )

    if not args.quiet:
        print_sources(answer, args.preview)

    print(f"\n{SEPARATOR}")
    print(answer.text)
    print(SEPARATOR)

    mode = settings.llm_mode
    note = (
        "  (fake client — set LLM_MODE=real with an API key for real answers)"
        if (mode == "fake")
        else ""
    )
    print(
        f"retrieval {answer.retrieval_s:.2f}s | generation {answer.generation_s:.2f}s | "
        f"{answer.usage.input_tokens:,} in / {answer.usage.output_tokens:,} out | "
        f"${answer.cost_usd:.4f}{note}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
