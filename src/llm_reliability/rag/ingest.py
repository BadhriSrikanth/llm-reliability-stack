"""Chunk, embed and store the corpus.

    python -m llm_reliability.rag.ingest [--reset]

Verifies chunk token lengths against the embedding model's own tokenizer before
storing anything. Over-long chunks are truncated silently at embedding time - the
tail simply is not represented in the vector, so the chunk stays in the index but
becomes unfindable by the content that was cut. Nothing downstream would reveal
it, so it is checked here.
"""

from __future__ import annotations

import argparse
import logging
import statistics
import sys
import time

from ..config import Settings, load_settings
from .chunking import chunk_document
from .documents import Chunk
from .embeddings import MAX_SEQUENCE_TOKENS, LocalEmbedder
from .fetch import load_corpus
from .store import ChunkStore

logger = logging.getLogger(__name__)


def verify_token_lengths(chunks: list[Chunk], embedder: LocalEmbedder) -> list[tuple[Chunk, int]]:
    """Chunks whose real token count exceeds what the model will encode."""
    over: list[tuple[Chunk, int]] = []
    for chunk in chunks:
        n = embedder.count_tokens(chunk.text)
        if n > MAX_SEQUENCE_TOKENS:
            over.append((chunk, n))
    return over


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reset", action="store_true", help="drop the collection first")
    parser.add_argument(
        "--allow-truncation",
        action="store_true",
        help="store chunks even if some exceed the model's token limit",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    settings: Settings = load_settings()

    documents = load_corpus(settings)
    print(f"corpus: {len(documents)} documents")

    chunks = [c for document in documents for c in chunk_document(document)]
    sizes = [len(c.source_text) for c in chunks]
    print(
        f"chunked: {len(chunks):,} chunks, "
        f"median {int(statistics.median(sizes)):,} chars, max {max(sizes):,}"
    )

    embedder = LocalEmbedder()
    print(f"embedder: {embedder.model_name} ({embedder.dimension} dimensions)")

    over = verify_token_lengths(chunks, embedder)
    if over:
        worst = max(n for _, n in over)
        print(
            f"\n{len(over)} of {len(chunks):,} chunks exceed {MAX_SEQUENCE_TOKENS} tokens "
            f"(worst: {worst}).",
            file=sys.stderr,
        )
        if not args.allow_truncation:
            print(
                "These would be silently truncated at embedding time, making the cut "
                "content unfindable while the chunk still appears in the index.\n"
                "Lower DEFAULT_MAX_CHARS in rag/chunking.py, or re-run with "
                "--allow-truncation to accept it.",
                file=sys.stderr,
            )
            return 1
        print("proceeding anyway (--allow-truncation)", file=sys.stderr)
    else:
        print(f"token check: all chunks within {MAX_SEQUENCE_TOKENS} tokens")

    store = ChunkStore(settings.chroma_path)
    if args.reset:
        store.reset()
        print("collection reset")

    started = time.perf_counter()
    embeddings = embedder.embed_documents([c.text for c in chunks], show_progress=True)
    elapsed = time.perf_counter() - started
    print(f"embedded {len(embeddings):,} chunks in {elapsed:.1f}s")

    store.add(chunks, embeddings)
    print(f"stored: {store.count():,} chunks in {settings.chroma_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
