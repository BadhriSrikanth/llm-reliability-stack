"""Guardrails gateway (Phase 4).

FastAPI middleware wrapping the RAG pipeline: input checks (PII, prompt injection,
topic scope), output checks (schema conformance, groundedness, citations), driven
by a YAML policy file. The groundedness check reuses the Phase 3 critic — same
evaluator, blocking mode instead of corrective.
"""
