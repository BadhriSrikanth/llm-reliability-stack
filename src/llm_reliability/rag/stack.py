"""The retrieval stack, assembled in one place.

Phase 2c measured a specific arrangement - route, search each filing, rerank within
each filing, merge round-robin - and every caller that answers questions has to get
exactly that arrangement. Before this module the eval harness built it by hand and
`BaselineRAG` never saw it, so the pipeline being measured for answer quality was not
the pipeline measured for retrieval. Phase 3's delta would then have included
retrieval gains, credited to the critic.

The defaults are the measured configuration (`route-rerank-minilm-c30.json`:
`recall_any@5` 0.57, MRR 0.438). Anything else is an explicit, recorded departure.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .multidoc import DEFAULT_MAX_DOCUMENTS, MultiDocRetriever
from .rerank import (
    DEFAULT_CANDIDATES,
    DEFAULT_MODEL,
    CrossEncoderReranker,
    Reranker,
    RerankingRetriever,
)
from .retrieval import Retriever, SearchBackend
from .routing import Filing, MetadataRouter


@dataclass(frozen=True)
class StackConfig:
    """Which retrieval stages run. Saved with every result file, so a number always
    travels with the retrieval that produced it."""

    rerank_model: str | None = DEFAULT_MODEL
    candidates: int = DEFAULT_CANDIDATES
    context_header: bool = True
    route: bool = True
    max_documents: int = DEFAULT_MAX_DOCUMENTS

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_retriever(
    base: Retriever,
    filings: list[Filing],
    config: StackConfig | None = None,
    reranker: Reranker | None = None,
) -> SearchBackend:
    """Wrap `base` in the stages `config` turns on.

    `reranker` substitutes for the cross-encoder, so tests stay offline; when it is
    None and reranking is on, the model named in `config` is loaded.
    """
    config = config or StackConfig()
    backend: SearchBackend = base

    if config.rerank_model:
        backend = RerankingRetriever(
            retriever=base,
            reranker=reranker
            or CrossEncoderReranker(
                model_name=config.rerank_model,
                use_context_header=config.context_header,
            ),
            candidates=config.candidates,
        )

    # Routing wraps reranking, never the reverse, so each filing is reranked *before*
    # the merge. Reranking the merged list lets the cross-encoder re-sort by score and
    # rebuild the imbalance the merge exists to prevent - and nothing errors when that
    # happens, the numbers just go flat.
    if config.route:
        backend = MultiDocRetriever(
            router=MetadataRouter(filings),
            backend=backend,
            max_documents=config.max_documents,
        )

    return backend
