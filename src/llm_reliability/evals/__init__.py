"""Evaluation harness (Phase 2), CI gate and dashboard (Phase 5).

Runs the golden dataset through whatever is configured and reports hallucination
rate, answer relevancy, abstention accuracy, retrieval recall@k and MRR, latency
p50/p95, and cost per query. Also home to the contamination check (which questions
the model can answer with retrieval disabled) and the judge-validation script —
see decisions.md #5 and #6.
"""
