"""The shared evaluator: the Phase 3 critic, the Phase 4 groundedness check and the
eval harness's faithfulness metric, as one interface with three call sites."""

from llm_reliability.evaluator.core import (
    Evaluator,
    Policy,
    Verdict,
    parse_groundedness,
    parse_sufficiency,
)

__all__ = ["Evaluator", "Policy", "Verdict", "parse_groundedness", "parse_sufficiency"]
