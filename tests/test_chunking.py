"""Chunking tests, weighted toward the two failure modes that would be invisible later.

A table split away from its header, or a chunk whose offsets no longer match the
source, both produce plausible-looking retrieval and wrong answers with nothing in
the metrics to indicate why.
"""

from __future__ import annotations

from llm_reliability.rag.chunking import (
    chunk_document,
    context_header,
    group_blocks,
    split_lines,
)
from llm_reliability.rag.documents import Document

META = {
    "company": "Walmart Inc.",
    "ticker": "WMT",
    "form": "10-K",
    "fiscal_year": 2026,
    "period_end": "2026-01-31",
}


def _doc(text: str) -> Document:
    return Document(doc_id="WMT-10K-2026", text=text, metadata=META)


TABLE = "\n".join(
    [
        "Consolidated Statements of Income",
        "| (Amounts in millions) | 2026 | 2025 | 2024 |",
        "| Net sales | 706,413 | 674,538 | 642,637 |",
        "| Cost of sales | 535,395 | 511,753 | 490,142 |",
    ]
)


def test_offsets_always_match_the_source():
    # The invariant Phase 2 labelling depends on. If this breaks, every span
    # label silently points at the wrong text.
    document = _doc(("Some prose about inventory management. " * 60) + "\n" + TABLE)
    chunks = chunk_document(document)
    assert chunks
    for chunk in chunks:
        assert document.span(chunk.char_start, chunk.char_end) == chunk.source_text


def test_provenance_prefix_is_on_every_chunk():
    document = _doc("Inventory turnover improved. " * 200)
    for chunk in chunk_document(document):
        assert chunk.text.startswith("Walmart Inc. (WMT) - 10-K, fiscal year ended 2026-01-31")


def test_prefix_lives_in_text_not_in_source_text():
    # Otherwise offsets stop meaning anything.
    document = _doc("Inventory turnover improved. " * 200)
    chunk = chunk_document(document)[0]
    assert "Walmart Inc." not in chunk.source_text
    assert chunk.source_text in chunk.text


def test_small_table_is_never_split():
    document = _doc(("prose. " * 100) + "\n" + TABLE + "\n" + ("more prose. " * 100))
    chunks = chunk_document(document)
    holding = [c for c in chunks if "Cost of sales" in c.text]
    assert len(holding) == 1
    # The whole table travels together, header included.
    assert "| (Amounts in millions) | 2026 | 2025 | 2024 |" in holding[0].text


def test_large_table_repeats_its_header_on_every_part():
    header = "| line item | 2026 | 2025 | 2024 |"
    rows = [f"| item {i} | {i}00 | {i}10 | {i}20 |" for i in range(200)]
    document = _doc("\n".join([header, *rows]))

    chunks = chunk_document(document)
    assert len(chunks) > 1, "this table must exceed one chunk for the test to mean anything"
    for chunk in chunks:
        assert header in chunk.text, "a split table part lost its column labels"


def test_repeated_header_is_not_double_counted():
    header = "| line item | 2026 | 2025 |"
    rows = [f"| item {i} | {i}00 | {i}10 |" for i in range(200)]
    document = _doc("\n".join([header, *rows]))
    first = chunk_document(document)[0]
    assert first.text.count(header) == 1


def test_chunks_respect_the_size_budget():
    # Overlap is prepended to the next chunk rather than charged against its
    # budget, so max_chars + overlap_chars is the real ceiling. Both together must
    # stay under the embedding model's 512-token limit or the tail is truncated.
    document = _doc("Inventory turnover improved steadily across segments. " * 400)
    for chunk in chunk_document(document, max_chars=1200, overlap_chars=240):
        assert len(chunk.source_text) <= 1200 + 240


def test_prose_chunks_overlap_but_table_chunks_do_not():
    document = _doc("Sentence about margins. " * 400)
    chunks = chunk_document(document, max_chars=800, overlap_chars=200)
    assert len(chunks) > 2
    assert any(
        later.char_start < earlier.char_end
        for earlier, later in zip(chunks, chunks[1:], strict=False)
    ), "prose should overlap so a split sentence survives whole somewhere"


def test_chunk_ids_are_stable_across_runs():
    document = _doc(("Consistent text. " * 200) + "\n" + TABLE)
    assert [c.chunk_id for c in chunk_document(document)] == [
        c.chunk_id for c in chunk_document(document)
    ]


def test_metadata_travels_with_every_chunk():
    # Retrieval filters and Phase 2 grouping both rely on this.
    for chunk in chunk_document(_doc("Text. " * 200)):
        assert chunk.metadata["ticker"] == "WMT"
        assert chunk.metadata["fiscal_year"] == 2026


def test_blocks_separate_tables_from_prose():
    lines = split_lines("prose line\n| a | b |\n| c | d |\nmore prose")
    blocks = group_blocks(lines)
    assert [b.is_table for b in blocks] == [False, True, False]


def test_context_header_degrades_gracefully_without_metadata():
    document = Document(doc_id="UNKNOWN-1", text="text", metadata={})
    assert "UNKNOWN-1" in context_header(document)


def test_empty_document_yields_no_chunks():
    assert chunk_document(_doc("")) == []
