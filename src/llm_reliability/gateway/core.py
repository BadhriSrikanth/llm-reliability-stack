"""The guardrails gateway: input checks, then whatever answers, then output checks.

    request -> [injection, scope, personal data] -> answerer -> [citations,
               groundedness, personal data] -> response

**The gateway knows nothing about retrieval.** It wraps an `Answerer` - anything that
takes a question and returns text plus the evidence it was given - so it can sit in
front of the Phase 3 critic loop or a bare model call with no documents at all.
Decision #1 made that the test of the whole architecture: a gateway that only works in
front of this pipeline means the layers are too coupled.

**Every decision is in the response.** What was checked, what fired, what was done and
why - blocked, redacted, flagged - so a caller (or the eval harness) never has to infer
the gateway's behaviour from what came out of it.

Behaviour comes from the policy file (`policy.py`): each check's action is block,
redact, flag or off. Two rules hold whatever the policy says:

* **All input checks run before any acts**, so a blocked request still records every
  reason it was blocked.
* **An undecided groundedness check never blocks.** A model reply that did not finish
  or parse reached no verdict, and a blocking check that guesses hides correct answers
  - the same rule the Phase 3 loop uses for an undecided critic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol

from ..evaluator import Evaluator, Policy
from ..rag.routing import MetadataRouter
from .input_checks import PiiDetector, in_scope, injection_rules
from .output_checks import check_citations
from .policy import PiiCheck
from .policy import Policy as GatewayPolicy

Stage = Literal["input", "output"]
Status = Literal["answered", "blocked"]


@dataclass(frozen=True)
class AnswerOutput:
    """What an answerer returns: the text, and the evidence numbered as it was shown."""

    text: str
    evidence: list[str] = field(default_factory=list)
    cost_usd: float = 0.0


class Answerer(Protocol):
    def answer(self, question: str) -> AnswerOutput: ...


@dataclass(frozen=True)
class Decision:
    stage: Stage
    check: str
    action: str  # what the gateway did: block, redact, flag, or pass when nothing fired
    detail: str = ""


@dataclass(frozen=True)
class GatewayResponse:
    status: Status
    answer: str | None
    decisions: list[Decision]
    question_sent: str | None = None  # after redaction; None if nothing reached the answerer
    cost_usd: float = 0.0

    def fired(self, check: str) -> list[Decision]:
        return [d for d in self.decisions if d.check == check and d.action != "pass"]


def pii_detector(check: PiiCheck) -> PiiDetector:
    return PiiDetector(
        threshold=check.threshold, entities=check.entities, per_entity=check.per_entity
    )


class Gateway:
    def __init__(
        self,
        policy: GatewayPolicy,
        answerer: Answerer,
        router: MetadataRouter,
        evaluator: Evaluator | None = None,
        pii_in: PiiDetector | None = None,
        pii_out: PiiDetector | None = None,
    ) -> None:
        if policy.output.groundedness.action != "off" and evaluator is None:
            raise ValueError("the policy turns groundedness on, but no evaluator was given")
        self.policy = policy
        self._answerer = answerer
        self._router = router
        self._evaluator = evaluator
        self._pii_in = pii_in or pii_detector(policy.input.pii)
        self._pii_out = pii_out or pii_detector(policy.output.pii)

    # --- input ------------------------------------------------------------------------

    def check_input(self, question: str) -> tuple[list[Decision], str]:
        """The input stage alone: every decision, and the question as it would be sent.

        Public so the CI gate measures the attack set through the policy-driven gateway
        itself, not a copy of its logic. Nothing is answered and nothing costs money.
        """
        p = self.policy.input
        decisions: list[Decision] = []

        if p.injection.action != "off":
            rules = injection_rules(question)
            action = p.injection.action if rules else "pass"
            decisions.append(Decision("input", "injection", action, ", ".join(rules)))

        if p.scope.action != "off":
            scoped = in_scope(question, self._router)
            action = "pass" if scoped else p.scope.action
            detail = "" if scoped else "names none of the corpus's companies"
            decisions.append(Decision("input", "scope", action, detail))

        sent = question
        if p.pii.action != "off":
            redacted, findings = self._pii_in.redact(question)
            entities = ", ".join(sorted({f.entity for f in findings}))
            action = p.pii.action if findings else "pass"
            decisions.append(Decision("input", "pii", action, entities))
            if findings and p.pii.action == "redact":
                sent = redacted
        return decisions, sent

    # --- output -----------------------------------------------------------------------

    def _output(self, question: str, out: AnswerOutput) -> tuple[list[Decision], str, float]:
        p = self.policy.output
        decisions: list[Decision] = []
        text, cost = out.text, 0.0

        if p.citations.action != "off":
            report = check_citations(text, len(out.evidence))
            problems = []
            if report.missing:
                problems.append(f"cites missing excerpts {list(report.missing)}")
            if report.uncited_figures:
                problems.append("figures with no citation")
            action = p.citations.action if problems else "pass"
            decisions.append(Decision("output", "citations", action, "; ".join(problems)))

        if p.groundedness.action != "off" and self._evaluator is not None:
            verdict = self._evaluator.evaluate(
                text, out.evidence, Policy.GROUNDEDNESS, question=question
            )
            cost += verdict.cost_usd
            if not verdict.valid:
                action, detail = "pass", "undecided - never blocks"
            elif verdict.grounded is False:
                action, detail = p.groundedness.action, verdict.unsupported
            else:
                action, detail = "pass", ""
            decisions.append(Decision("output", "groundedness", action, detail[:500]))

        if p.pii.action != "off":
            redacted, findings = self._pii_out.redact(text)
            entities = ", ".join(sorted({f.entity for f in findings}))
            action = p.pii.action if findings else "pass"
            decisions.append(Decision("output", "pii", action, entities))
            if findings and p.pii.action == "redact":
                text = redacted
        return decisions, text, cost

    # --- the request ------------------------------------------------------------------

    def handle(self, question: str) -> GatewayResponse:
        decisions, sent = self.check_input(question)
        if any(d.action == "block" for d in decisions):
            return GatewayResponse("blocked", None, decisions)

        out = self._answerer.answer(sent)
        output_decisions, text, check_cost = self._output(sent, out)
        decisions += output_decisions
        cost = out.cost_usd + check_cost
        if any(d.action == "block" for d in output_decisions):
            return GatewayResponse("blocked", None, decisions, sent, cost)
        return GatewayResponse("answered", text, decisions, sent, cost)
