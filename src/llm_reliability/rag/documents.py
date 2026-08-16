"""The boundary between corpus-specific loading and everything downstream.

A loader's only job is to produce `Document`s. Chunking, embedding, retrieval and
evaluation never learn what a 10-K is, so swapping the corpus touches one module.

Provenance is deliberate and load-bearing. Every `Document` keeps its full source
text, and every `Chunk` keeps the character offsets it was cut from. That is what
lets the Phase 2 golden dataset label answers by *document span* rather than by
chunk id — labels then survive any change to chunking configuration, which is the
whole point (see decisions.md).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class Document:
    """One source document, verbatim.

    `text` is the extracted plain text and is never edited, summarised or
    reworded — only structure the file format lost (table headers) is restored,
    and only in a way that is identical for every document. See decisions.md on
    what counts as legitimate preprocessing.
    """

    doc_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def char_count(self) -> int:
        return len(self.text)

    def span(self, start: int, end: int) -> str:
        """The exact source text at a character span — how answers get verified."""
        return self.text[start:end]


@dataclass(frozen=True)
class Chunk:
    """A retrievable slice of a document.

    `text` is what gets embedded and shown to the model: a context header followed
    by verbatim source text. `source_text` is the source alone, so the offsets stay
    honest — `document.span(char_start, char_end) == source_text` always holds.
    """

    chunk_id: str
    doc_id: str
    text: str
    source_text: str
    char_start: int
    char_end: int
    chunk_index: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_chars(self) -> int:
        return self.char_end - self.char_start

    def overlaps(self, start: int, end: int) -> bool:
        """Does this chunk cover part of a labelled answer span?

        The Phase 2 retrieval metric is built on this: a golden question labels
        `(doc_id, char_start, char_end)` in the source, and retrieval succeeded if
        any returned chunk overlaps it.
        """
        return self.char_start < end and start < self.char_end


def make_chunk_id(doc_id: str, source_text: str, char_start: int) -> str:
    """Stable across re-ingestion of the same configuration, and unique within a document.

    Content alone is not enough. Filings repeat boilerplate verbatim — Kroger has
    two identical passages in one 10-K — so hashing text alone produced colliding
    ids and the vector store rejected the batch. The offset disambiguates them
    while keeping the id deterministic: same corpus and same chunking settings
    yield the same ids, so re-ingesting is idempotent.

    Not a substitute for span-based labelling. Changing chunk size moves nearly
    every boundary, so ids churn by design. Ids are an implementation detail;
    character offsets are the durable reference that Phase 2 labels against.
    """
    return f"{doc_id}:{char_start:08d}:{content_hash(source_text)[:8]}"
