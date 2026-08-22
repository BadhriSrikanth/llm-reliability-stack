"""Turning text into vectors, locally.

Runs on the CPU with no API key and no per-call cost, which is what makes the
whole retrieval half of this project buildable and measurable before any credits
exist. The model downloads once (~130 MB) and is cached by `sentence-transformers`.

`BAAI/bge-small-en-v1.5` over the more common `all-MiniLM-L6-v2`: better retrieval
quality at a similar size and speed. Phase 2 sweeps this against recall@k rather
than leaving it as an assumption.

Two details that are easy to get wrong and quietly cost accuracy:

* bge models expect an instruction prefix on the *query* and none on the document.
  Omitting it degrades retrieval measurably, and nothing about the output looks
  wrong when you do.
* Inputs longer than 512 tokens are truncated silently. `count_tokens` exists so
  ingestion can verify chunk sizes instead of assuming them.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:  # pragma: no cover - import cost is paid only at runtime
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
MAX_SEQUENCE_TOKENS = 512

# Prefix bge expects on search queries. Documents are embedded bare.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    """What retrieval depends on, so tests can substitute something trivial."""

    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class LocalEmbedder:
    def __init__(self, model_name: str = DEFAULT_MODEL, batch_size: int = 64) -> None:
        from sentence_transformers import SentenceTransformer

        logger.info("loading embedding model %s", model_name)
        self._model: SentenceTransformer = SentenceTransformer(model_name)
        self._batch_size = batch_size
        self.model_name = model_name

    @property
    def dimension(self) -> int:
        return int(self._model.get_sentence_embedding_dimension())

    def count_tokens(self, text: str) -> int:
        """Real token count from the model's own tokenizer - not an estimate."""
        return len(self._model.tokenizer.encode(text, add_special_tokens=True))

    def embed_documents(self, texts: list[str], show_progress: bool = False) -> list[list[float]]:
        vectors = self._model.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=show_progress,
        )
        return [vector.tolist() for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        vector = self._model.encode(
            QUERY_PREFIX + text,
            normalize_embeddings=True,
        )
        return vector.tolist()
