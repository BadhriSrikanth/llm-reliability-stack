"""Retrieval and generation.

Phase 1 fills this in as a deliberately linear pipeline — ingest, chunk, embed,
retrieve, generate — with no critic. Phase 3 rebuilds it as a LangGraph state
machine with the self-correction loop, so the two can be measured against each
other. See decisions.md #2 for why the boring version comes first.
"""
