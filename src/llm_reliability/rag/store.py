"""Vector storage and nearest-neighbour search, backed by a local Chroma database.

A thin wrapper on purpose. Everything above it works in terms of `Chunk` and
`SearchResult`, so swapping the store later is a contained change - and the Phase
2 metrics never have to know what a Chroma collection is.

Chunks are upserted by content-derived id, so re-ingesting an unchanged corpus is
idempotent and re-ingesting a changed one only rewrites what actually differs.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .documents import Chunk

logger = logging.getLogger(__name__)

COLLECTION_NAME = "filings"
UPSERT_BATCH = 256


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float
    rank: int

    def cited_as(self) -> str:
        meta = self.chunk.metadata
        return (
            f"{meta.get('ticker', self.chunk.doc_id)} FY{meta.get('fiscal_year', '?')} "
            f"chars {self.chunk.char_start}-{self.chunk.char_end}"
        )


def _to_metadata(chunk: Chunk) -> dict[str, Any]:
    """Chroma metadata values must be scalars, so flatten and keep only what
    retrieval or evaluation actually needs."""
    return {
        "doc_id": chunk.doc_id,
        "chunk_index": chunk.chunk_index,
        "char_start": chunk.char_start,
        "char_end": chunk.char_end,
        "source_text": chunk.source_text,
        "ticker": str(chunk.metadata.get("ticker", "")),
        "company": str(chunk.metadata.get("company", "")),
        "fiscal_year": int(chunk.metadata.get("fiscal_year", 0)),
        "period_end": str(chunk.metadata.get("period_end", "")),
        "form": str(chunk.metadata.get("form", "")),
    }


def _from_record(chunk_id: str, text: str, meta: dict[str, Any]) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=str(meta["doc_id"]),
        text=text,
        source_text=str(meta.get("source_text", text)),
        char_start=int(meta["char_start"]),
        char_end=int(meta["char_end"]),
        chunk_index=int(meta["chunk_index"]),
        metadata={
            "ticker": meta.get("ticker"),
            "company": meta.get("company"),
            "fiscal_year": meta.get("fiscal_year"),
            "period_end": meta.get("period_end"),
            "form": meta.get("form"),
        },
    )


class ChunkStore:
    def __init__(self, path: Path, collection_name: str = COLLECTION_NAME) -> None:
        import chromadb

        self._path = Path(path)
        self._path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self._path))
        # Embeddings are supplied explicitly; Chroma must not compute its own.
        self._collection = self._client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )

    def count(self) -> int:
        return self._collection.count()

    def reset(self) -> None:
        name = self._collection.name
        self._client.delete_collection(name)
        self._collection = self._client.get_or_create_collection(
            name=name, metadata={"hnsw:space": "cosine"}
        )

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError(f"{len(chunks)} chunks but {len(embeddings)} embeddings")

        for start in range(0, len(chunks), UPSERT_BATCH):
            batch = chunks[start : start + UPSERT_BATCH]
            self._collection.upsert(
                ids=[c.chunk_id for c in batch],
                documents=[c.text for c in batch],
                embeddings=embeddings[start : start + UPSERT_BATCH],
                metadatas=[_to_metadata(c) for c in batch],
            )

    def get(self, chunk_ids: list[str]) -> dict[str, Chunk]:
        """Stored chunks by id; ids not in the store are simply absent from the result.

        Lets saved results recover the exact text a model was shown - provenance header
        included - from the offsets they recorded, without re-running retrieval.
        """
        # Chroma rejects an empty id list outright, and an answer the router declined
        # has no excerpts at all - asking for none must get nothing back, not an error.
        if not chunk_ids:
            return {}
        response = self._collection.get(ids=chunk_ids, include=["documents", "metadatas"])
        return {
            chunk_id: _from_record(chunk_id, text, dict(meta))
            for chunk_id, text, meta in zip(
                response["ids"], response["documents"], response["metadatas"], strict=True
            )
        }

    def search(
        self,
        query_embedding: list[float],
        k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        response = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        ids = response["ids"][0]
        documents = response["documents"][0]
        metadatas = response["metadatas"][0]
        distances = response["distances"][0]

        # Cosine distance, so similarity is 1 - distance.
        return [
            SearchResult(
                chunk=_from_record(chunk_id, text, dict(meta)),
                score=1.0 - float(distance),
                rank=rank,
            )
            for rank, (chunk_id, text, meta, distance) in enumerate(
                zip(ids, documents, metadatas, distances, strict=True)
            )
        ]
