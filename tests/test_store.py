"""Store tests using a real (temporary) Chroma database rather than a mock.

The bug this file would have caught before an eleven-minute embedding run: two
chunks in one Kroger filing had identical text, content-derived ids collided, and
Chroma rejected the batch after all the work was done.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_reliability.rag.documents import Chunk, make_chunk_id
from llm_reliability.rag.store import ChunkStore

DIM = 8


def _chunk(doc_id: str, start: int, text: str, year: int = 2026) -> Chunk:
    return Chunk(
        chunk_id=make_chunk_id(doc_id, text, start),
        doc_id=doc_id,
        text=text,
        source_text=text,
        char_start=start,
        char_end=start + len(text),
        chunk_index=0,
        metadata={"ticker": doc_id[:3], "company": "Test Co", "fiscal_year": year},
    )


def _vec(seed: float) -> list[float]:
    return [seed] + [0.0] * (DIM - 1)


@pytest.fixture
def store(tmp_path: Path) -> ChunkStore:
    return ChunkStore(tmp_path / "chroma", collection_name="test")


def test_repeated_boilerplate_does_not_collide(store: ChunkStore):
    # Identical text at two offsets in one document - exactly the Kroger case.
    chunks = [_chunk("KR-10K-2026", 100, "same text"), _chunk("KR-10K-2026", 900, "same text")]
    assert chunks[0].chunk_id != chunks[1].chunk_id
    store.add(chunks, [_vec(1.0), _vec(1.0)])
    assert store.count() == 2


def test_round_trip_preserves_offsets_and_metadata(store: ChunkStore):
    original = _chunk("WMT-10K-2026", 4210, "Cost of sales 535,395")
    store.add([original], [_vec(1.0)])

    result = store.search(_vec(1.0), k=1)[0]
    assert result.chunk.doc_id == original.doc_id
    assert result.chunk.char_start == 4210
    assert result.chunk.char_end == original.char_end
    assert result.chunk.source_text == original.source_text
    assert result.chunk.metadata["fiscal_year"] == 2026


def test_get_recovers_stored_chunks_by_id_and_skips_unknown_ones(store: ChunkStore):
    original = _chunk("WMT-10K-2026", 4210, "Cost of sales 535,395")
    store.add([original], [_vec(1.0)])

    # The id is rebuilt from what a results file saves: doc, source text, offset.
    rebuilt = make_chunk_id("WMT-10K-2026", "Cost of sales 535,395", 4210)
    found = store.get([rebuilt, "WMT-10K-2026:not-a-chunk"])
    assert list(found) == [rebuilt]
    assert found[rebuilt].text == original.text
    assert found[rebuilt].char_start == 4210


def test_get_with_no_ids_returns_nothing_rather_than_raising(store: ChunkStore):
    # A router-declined answer has no excerpts; rebuilding it asks for zero chunks.
    store.add([_chunk("WMT-10K-2026", 0, "text")], [_vec(1.0)])
    assert store.get([]) == {}


def test_reingest_is_idempotent(store: ChunkStore):
    chunks = [_chunk("WMT-10K-2026", 0, "text one"), _chunk("WMT-10K-2026", 50, "text two")]
    store.add(chunks, [_vec(1.0), _vec(0.5)])
    store.add(chunks, [_vec(1.0), _vec(0.5)])
    assert store.count() == 2


def test_results_come_back_ranked(store: ChunkStore):
    store.add(
        [_chunk("A-10K-2026", 0, "near"), _chunk("B-10K-2026", 0, "far")],
        [_vec(1.0), _vec(-1.0)],
    )
    results = store.search(_vec(1.0), k=2)
    assert [r.rank for r in results] == [0, 1]
    assert results[0].score > results[1].score
    assert results[0].chunk.source_text == "near"


def test_metadata_filter_scopes_the_search(store: ChunkStore):
    # Phase 2 needs this to ask year- and company-specific questions.
    store.add(
        [
            _chunk("WMT-10K-2026", 0, "fy26 text", year=2026),
            _chunk("WMT-10K-2024", 0, "fy24 text", year=2024),
        ],
        [_vec(1.0), _vec(0.9)],
    )
    results = store.search(_vec(1.0), k=5, where={"fiscal_year": 2024})
    assert len(results) == 1
    assert results[0].chunk.source_text == "fy24 text"


def test_mismatched_embedding_count_is_rejected(store: ChunkStore):
    with pytest.raises(ValueError, match="1 chunks but 2 embeddings"):
        store.add([_chunk("A-10K-2026", 0, "x")], [_vec(1.0), _vec(1.0)])


def test_reset_empties_the_collection(store: ChunkStore):
    store.add([_chunk("A-10K-2026", 0, "x")], [_vec(1.0)])
    store.reset()
    assert store.count() == 0


def test_citation_is_traceable_to_the_source(store: ChunkStore):
    store.add([_chunk("WMT-10K-2026", 4210, "Cost of sales")], [_vec(1.0)])
    citation = store.search(_vec(1.0), k=1)[0].cited_as()
    assert "WMT" in citation and "2026" in citation and "4210" in citation
