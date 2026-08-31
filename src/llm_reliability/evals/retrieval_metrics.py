"""Retrieval metrics: recall@k and MRR over span-labelled questions.

Two recall variants, because a question needing evidence from two filings can
half-succeed:

* `recall_any@k` - at least one piece of required evidence was covered by the top k.
* `recall_all@k` - every piece of required evidence was covered by the top k.

The unit is an *evidence group*, not a labelled location. A figure stated in five
places in a filing is one requirement with five alternatives; a question comparing
two companies is two requirements. Counting locations instead would make a
well-labelled question look harder than a thinly-labelled one.

The gap between them is the interesting number. A high `any` with a low `all` says
single-query retrieval finds one side of a comparison and rarely both, which is an
argument for multi-query retrieval rather than for a better embedder.

Deliberately free of Chroma, embeddings and I/O, so it can be tested against
arithmetic worked out by hand.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean

DEFAULT_KS = (1, 3, 5, 10)


@dataclass(frozen=True)
class QuestionResult:
    """One question's outcome: for each evidence group the question requires, the
    1-based rank at which it was first satisfied by any of its alternative
    locations, or None where no retrieved chunk covered any of them."""

    question_id: str
    category: str
    evidence_ranks: tuple[int | None, ...]

    @property
    def first_hit_rank(self) -> int | None:
        hits = [r for r in self.evidence_ranks if r is not None]
        return min(hits) if hits else None

    def hit_any(self, k: int) -> bool:
        rank = self.first_hit_rank
        return rank is not None and rank <= k

    def hit_all(self, k: int) -> bool:
        if not self.evidence_ranks:
            return False
        return all(r is not None and r <= k for r in self.evidence_ranks)

    @property
    def reciprocal_rank(self) -> float:
        """1/rank of the first correct chunk. A miss contributes 0."""
        rank = self.first_hit_rank
        return 1.0 / rank if rank is not None else 0.0


@dataclass(frozen=True)
class Metrics:
    n: int
    recall_any: dict[int, float]
    recall_all: dict[int, float]
    mrr: float

    def as_dict(self) -> dict[str, object]:
        return {
            "n": self.n,
            "recall_any": {str(k): round(v, 4) for k, v in self.recall_any.items()},
            "recall_all": {str(k): round(v, 4) for k, v in self.recall_all.items()},
            "mrr": round(self.mrr, 4),
        }


def score(results: list[QuestionResult], ks: tuple[int, ...] = DEFAULT_KS) -> Metrics:
    if not results:
        return Metrics(
            n=0,
            recall_any={k: 0.0 for k in ks},
            recall_all={k: 0.0 for k in ks},
            mrr=0.0,
        )
    return Metrics(
        n=len(results),
        recall_any={k: mean(1.0 if r.hit_any(k) else 0.0 for r in results) for k in ks},
        recall_all={k: mean(1.0 if r.hit_all(k) else 0.0 for r in results) for k in ks},
        mrr=mean(r.reciprocal_rank for r in results),
    )


def score_by_category(
    results: list[QuestionResult], ks: tuple[int, ...] = DEFAULT_KS
) -> dict[str, Metrics]:
    """Overall recall hides everything interesting; lookup and cross_company are
    different retrieval problems and should be read separately."""
    buckets: dict[str, list[QuestionResult]] = {}
    for result in results:
        buckets.setdefault(result.category, []).append(result)
    return {category: score(rs, ks) for category, rs in sorted(buckets.items())}
