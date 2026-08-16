"""Download the corpus and write a manifest.

    python -m llm_reliability.rag.fetch

Raw HTML and extracted text are gitignored; the manifest is committed. It pins
exactly which filings the corpus contains — accession numbers and content hashes
— so anyone can reproduce it, and so a silent change to the underlying data would
be visible as a hash mismatch rather than as a mysteriously different eval score.
"""

from __future__ import annotations

import json
import logging
import sys

from ..config import Settings, load_settings
from .documents import Document, content_hash
from .loaders import EdgarClient


def fetch_corpus(settings: Settings) -> list[Document]:
    client = EdgarClient(settings.require_edgar_user_agent(), settings.raw_path)
    documents: list[Document] = []

    for ticker in settings.tickers:
        refs = client.list_10k_filings(ticker, limit=settings.corpus_years)
        print(f"{ticker}: {len(refs)} filings")
        for ref in refs:
            document = client.fetch(ref)
            documents.append(document)
            print(
                f"  FY{ref.fiscal_year}  {document.char_count:>9,} chars  "
                f"filed {ref.filed_date}  {ref.accession}"
            )

    return documents


def write_corpus(settings: Settings, documents: list[Document]) -> None:
    out = settings.corpus_path
    (out / "text").mkdir(parents=True, exist_ok=True)

    manifest = []
    for document in documents:
        (out / "text" / f"{document.doc_id}.txt").write_text(document.text, encoding="utf-8")
        manifest.append(
            {
                "doc_id": document.doc_id,
                "char_count": document.char_count,
                "text_sha256": content_hash(document.text),
                **document.metadata,
            }
        )

    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"\nWrote {len(manifest)} documents to {out}")
    print(f"Manifest: {out / 'manifest.json'}")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    settings = load_settings()

    try:
        documents = fetch_corpus(settings)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    write_corpus(settings, documents)

    total = sum(d.char_count for d in documents)
    words = total // 6  # filings run denser than prose; rough is fine here
    print(f"\nTotal: {total:,} chars across {len(documents)} filings")
    print(f"Rough estimate: ~{words * 4 // 3:,} tokens, ~{(words * 4 // 3) // 512:,} chunks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
