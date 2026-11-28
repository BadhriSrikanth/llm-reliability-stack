"""The Phase 3 critic loop, as a LangGraph state graph.

    answer_first -> critic -+- sufficient, or undecided -> keep  -> END
                            +- insufficient            -> retry -> END

The baseline is told to stay grounded and never wrong with the evidence in front of it
(decisions.md #28), so the critic's job is sufficiency: does the evidence hold exactly
what was asked? When it does not, the loop retrieves *differently* - the strategy chosen
by question type, as measured (decisions.md #29, `retry.py`) - and answers once more
from the first pass's excerpts plus the new ones. One retry at most.

Choices, each one deliberate:

* **An undecided critic keeps the first answer.** A retry can turn a right answer into a
  decline or a wrong one, so a check that reached no verdict does not get to trigger one.
* **A retry that finds nothing new does not call the model.** Answering again from the
  same evidence costs money to say the same thing. This is also what keeps a question
  about a year the corpus lacks free: the router returns nothing twice.
* **The second answer uses the baseline's prompt unchanged.** Otherwise the delta would
  mix a prompt change in with the critic's.

**Three entry points, one graph.** The graph starts wherever the state already has
data: at `answer_first` with only a question (live use), at `critic` with a first answer
(scoring a saved answer), or straight at the routing decision with a first answer *and*
a verdict (re-using a critic verdict already paid for). Measurement and production run
the same nodes, so what is measured is what runs.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from ..evaluator import Evaluator, Policy, Verdict
from .pipeline import Answer, BaselineRAG
from .retrieval import DEFAULT_K
from .retry import RETRY_BUDGET, SEARCH_DEPTH, RetryPlan, plan_retry, retry_excerpts
from .store import SearchResult

Path = Literal["sufficient", "undecided", "retried", "retry_found_nothing"]


class LoopState(TypedDict, total=False):
    question: str
    first: Answer
    verdict: Verdict
    plan: RetryPlan
    new_sources: list[SearchResult]
    final: Answer
    path: Path


@dataclass(frozen=True)
class LoopResult:
    question: str
    first: Answer
    verdict: Verdict
    final: Answer
    path: Path
    plan: RetryPlan | None = None
    new_sources: list[SearchResult] = field(default_factory=list)

    @property
    def retried(self) -> bool:
        return self.path == "retried"


class CriticLoop:
    def __init__(
        self,
        rag: BaselineRAG,
        evaluator: Evaluator,
        k: int = DEFAULT_K,
        budget: int = RETRY_BUDGET,
    ) -> None:
        self._rag = rag
        self._evaluator = evaluator
        self._k = k
        self._budget = budget
        self.graph = self._build()

    # --- nodes ------------------------------------------------------------------------

    def _answer_first(self, state: LoopState) -> LoopState:
        return {"first": self._rag.ask(state["question"], k=self._k)}

    def _critic(self, state: LoopState) -> LoopState:
        first = state["first"]
        verdict = self._evaluator.evaluate(
            first.text,
            [r.chunk.text for r in first.sources],
            Policy.SUFFICIENCY,
            question=state["question"],
        )
        return {"verdict": verdict}

    def _keep(self, state: LoopState) -> LoopState:
        path: Path = "sufficient" if state["verdict"].valid else "undecided"
        return {"final": state["first"], "path": path}

    def _retry(self, state: LoopState) -> LoopState:
        question, first = state["question"], state["first"]
        plan = plan_retry(question)
        started = time.perf_counter()
        lists = [
            self._rag.retriever.search(query, k=self._budget * SEARCH_DEPTH).results
            for query in plan.queries
        ]
        seen = {r.chunk.chunk_id for r in first.sources}
        new = retry_excerpts(lists, seen, self._budget)
        retrieval_s = time.perf_counter() - started

        if not new:
            return {"plan": plan, "new_sources": [], "final": first, "path": "retry_found_nothing"}
        final = self._rag.answer(question, list(first.sources) + new, retrieval_s=retrieval_s)
        return {"plan": plan, "new_sources": new, "final": final, "path": "retried"}

    # --- routing ----------------------------------------------------------------------

    @staticmethod
    def _decide(state: LoopState) -> Literal["keep", "retry"]:
        verdict = state["verdict"]
        return "retry" if verdict.valid and verdict.sufficient is False else "keep"

    @classmethod
    def _entry(cls, state: LoopState) -> Literal["answer_first", "critic", "keep", "retry"]:
        if "verdict" in state:
            return cls._decide(state)
        return "critic" if "first" in state else "answer_first"

    def _build(self):  # noqa: ANN202 - the compiled graph's type is LangGraph's own
        graph = StateGraph(LoopState)
        graph.add_node("answer_first", self._answer_first)
        graph.add_node("critic", self._critic)
        graph.add_node("keep", self._keep)
        graph.add_node("retry", self._retry)
        graph.add_conditional_edges(START, self._entry, ["answer_first", "critic", "keep", "retry"])
        graph.add_edge("answer_first", "critic")
        graph.add_conditional_edges("critic", self._decide, ["keep", "retry"])
        graph.add_edge("keep", END)
        graph.add_edge("retry", END)
        return graph.compile()

    # --- entry points -----------------------------------------------------------------

    def run(self, question: str) -> LoopResult:
        """Live: retrieve, answer, check, and retry if the evidence fell short."""
        return self._result(self.graph.invoke({"question": question}))

    def run_from(self, question: str, first: Answer, verdict: Verdict | None = None) -> LoopResult:
        """From a first answer already made - and, if given, a verdict already paid for."""
        state: LoopState = {"question": question, "first": first}
        if verdict is not None:
            state["verdict"] = verdict
        return self._result(self.graph.invoke(state))

    @staticmethod
    def _result(state: LoopState) -> LoopResult:
        return LoopResult(
            question=state["question"],
            first=state["first"],
            verdict=state["verdict"],
            final=state["final"],
            path=state["path"],
            plan=state.get("plan"),
            new_sources=state.get("new_sources", []),
        )
