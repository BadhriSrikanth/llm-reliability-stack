"""Hand-computed fixtures.

If the code reproduces arithmetic done on paper, a surprising number from a real
run is a finding rather than a bug. No model, no database - these run in
milliseconds and never touch the corpus.
"""

from __future__ import annotations

import pytest

from llm_reliability.evals.retrieval_metrics import QuestionResult, score, score_by_category


def _r(qid: str, ranks: list[int | None], category: str = "lookup") -> QuestionResult:
    """One entry per evidence group the question requires."""
    return QuestionResult(question_id=qid, category=category, evidence_ranks=tuple(ranks))


def test_the_worked_example():
    # Ranks 1, 3, miss, 2, 1.
    #   recall@1 = 2/5 = 0.40      (q1, q5)
    #   recall@3 = 4/5 = 0.80      (q1, q2, q4, q5)
    #   MRR = (1 + 1/3 + 0 + 1/2 + 1) / 5 = 2.8333 / 5 = 0.5667
    results = [_r("q1", [1]), _r("q2", [3]), _r("q3", [None]), _r("q4", [2]), _r("q5", [1])]
    metrics = score(results, ks=(1, 3, 5))

    assert metrics.n == 5
    assert metrics.recall_any[1] == pytest.approx(0.40)
    assert metrics.recall_any[3] == pytest.approx(0.80)
    assert metrics.recall_any[5] == pytest.approx(0.80)
    assert metrics.mrr == pytest.approx(0.5667, abs=1e-4)


def test_a_hit_at_rank_one_is_a_perfect_score():
    metrics = score([_r("q", [1])], ks=(1,))
    assert metrics.recall_any[1] == 1.0
    assert metrics.mrr == 1.0


def test_a_total_miss_scores_zero():
    metrics = score([_r("q", [None])], ks=(1, 5, 10))
    assert metrics.recall_any[10] == 0.0
    assert metrics.mrr == 0.0


def test_rank_is_below_the_cutoff_but_not_above_it():
    metrics = score([_r("q", [7])], ks=(5, 10))
    assert metrics.recall_any[5] == 0.0
    assert metrics.recall_any[10] == 1.0
    # MRR does not care about k; the rank was 7 either way.
    assert metrics.mrr == pytest.approx(1 / 7)


def test_any_and_all_diverge_on_a_multi_evidence_question():
    # The case the two-variant design exists for: one requirement satisfied near the
    # top, the other far down. Lenient scoring alone would call this a success.
    metrics = score([_r("q", [1, 7])], ks=(5, 10))
    assert metrics.recall_any[5] == 1.0
    assert metrics.recall_all[5] == 0.0
    assert metrics.recall_all[10] == 1.0


def test_all_requires_every_requirement_not_just_most():
    metrics = score([_r("q", [1, None])], ks=(10,))
    assert metrics.recall_any[10] == 1.0
    assert metrics.recall_all[10] == 0.0


def test_mrr_uses_the_best_requirement_not_the_worst():
    assert score([_r("q", [4, 2])], ks=(5,)).mrr == pytest.approx(0.5)


def test_one_requirement_scores_the_same_however_many_alternatives_it_had():
    # A figure stated in five places is one requirement, not five. The runner
    # collapses alternatives to a single rank before scoring, so a well-labelled
    # question must not look harder than a thinly-labelled one. Here that means a
    # single-entry result is a clean 1.0 and never a fraction of the locations.
    metrics = score([_r("q", [2])], ks=(5,))
    assert metrics.recall_all[5] == 1.0
    assert metrics.mrr == pytest.approx(0.5)


def test_categories_are_scored_separately():
    results = [_r("a", [1], "lookup"), _r("b", [None], "cross_company")]
    per_category = score_by_category(results, ks=(5,))
    assert per_category["lookup"].recall_any[5] == 1.0
    assert per_category["cross_company"].recall_any[5] == 0.0
    assert per_category["lookup"].n == 1


def test_empty_input_does_not_divide_by_zero():
    assert score([], ks=(5,)).n == 0
