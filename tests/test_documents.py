from __future__ import annotations

from llm_reliability.rag.documents import Chunk, Document, content_hash, make_chunk_id

DOC = Document(
    doc_id="WMT-10K-2026",
    text="Total revenues of $713.2 billion. Cost of sales was $535,395 million.",
    metadata={"ticker": "WMT", "fiscal_year": 2026},
)


def _chunk(start: int, end: int) -> Chunk:
    source = DOC.text[start:end]
    return Chunk(
        chunk_id=make_chunk_id(DOC.doc_id, source, start),
        doc_id=DOC.doc_id,
        text=f"Walmart Inc. — FY2026 10-K\n\n{source}",
        source_text=source,
        char_start=start,
        char_end=end,
        chunk_index=0,
    )


def test_span_returns_exact_source_text():
    assert DOC.span(0, 14) == "Total revenues"


def test_chunk_offsets_stay_honest():
    # The context header lives in `text`; `source_text` must still match the
    # document exactly, or character offsets stop meaning anything.
    chunk = _chunk(34, 68)
    assert DOC.span(chunk.char_start, chunk.char_end) == chunk.source_text
    assert chunk.source_text in chunk.text


def test_overlap_detects_a_labelled_answer_span():
    # Phase 2 labels answers as (doc_id, char_start, char_end) in the source, so
    # labels survive any change to chunking. Retrieval succeeded if a returned
    # chunk covers part of that span.
    chunk = _chunk(0, 34)
    assert chunk.overlaps(10, 20)
    assert chunk.overlaps(30, 40), "partial overlap at the boundary still counts"
    assert not chunk.overlaps(34, 50), "adjacent but disjoint is not a hit"
    assert not chunk.overlaps(60, 68)


def test_chunk_ids_are_deterministic():
    # Re-ingesting the same corpus with the same settings must be idempotent.
    assert make_chunk_id("d", "same text", 100) == make_chunk_id("d", "same text", 100)
    assert make_chunk_id("d", "same text", 100) != make_chunk_id("d", "other text", 100)


def test_identical_text_at_different_offsets_gets_distinct_ids():
    # Filings repeat boilerplate verbatim. Hashing content alone produced
    # colliding ids and the vector store rejected the whole batch.
    assert make_chunk_id("KR-10K-2026", "same", 100) != make_chunk_id("KR-10K-2026", "same", 900)


def test_chunk_ids_are_namespaced_by_document():
    # Shared boilerplate across two filings must not collide either.
    assert make_chunk_id("WMT-10K-2026", "x", 0) != make_chunk_id("WMT-10K-2025", "x", 0)


def test_content_hash_is_stable_and_short():
    assert content_hash("abc") == content_hash("abc")
    assert len(content_hash("abc")) == 16


def test_n_chars_matches_the_span():
    assert _chunk(5, 25).n_chars == 20
