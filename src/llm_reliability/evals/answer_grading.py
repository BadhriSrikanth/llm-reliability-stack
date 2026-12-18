"""Grading the pipeline's answers against the golden set. Pure: no model, no I/O.

Every call gets two labels that are kept separate, because the fixes differ:

* **outcome** - what the answer did. Answerable: `correct`, `near`, `wrong`,
  `abstained`, `invalid`. Unanswerable: `abstained_router`, `abstained_model`,
  `answered`, `invalid`.
* **evidence** - for answerable questions, whether every golden evidence group was
  among the retrieved excerpts (`all`), some (`partial`), or none (`none`).

`wrong` with evidence `all` is an **unsupported** answer: the evidence was in front of
the model and it still got the figure wrong. That is the failure Phase 3's critic can
act on. A wrong answer without the evidence is a retrieval failure, and no amount of
checking the answer fixes it.

The rules, each decided in `decisions.md` #27:

* **Correct means within 0.5%** (`EXACT_TOLERANCE`). The 0.5-2% band is `near` and
  read by hand. 2% is where wrong-year answers hide, so it is never auto-correct.
* **Every part must be right.** Cross-year needs both figures. A comparison needs both
  figures *and* the right company named as ahead: naming the right company alone is a
  coin flip, and two exact figures under the wrong winner is a swapped attribution.
* **Router abstentions are not the model's.** Six of the ten unanswerable questions
  name a year the corpus does not hold; the router returns nothing and the pipeline
  declines without a model call. Pooling those with the model's own declines would
  report a number the model did not earn.
* **An answer that did not finish is invalid, not wrong.** Opus 5's hidden thinking
  can spend the whole `max_tokens` budget and return empty text with no error.

Heuristics that could misjudge a call never decide it silently: they add a reason to
`review`, and those calls are read by hand before any number is published. The
hand-read's decisions live in an overrides file, each with a reason, applied by
`apply_overrides` - so the published number is one the tool reproduces.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from typing import Any, Literal

from llm_reliability.evals.contamination import (
    claimed_winner,
    comparison_names,
    declined,
    group_target,
)
from llm_reliability.evals.golden import GoldenQuestion
from llm_reliability.evals.matching import (
    EXACT_TOLERANCE,
    Match,
    extract_figures,
    match_figure,
)
from llm_reliability.rag.prompts import ABSTAIN_PHRASE

Outcome = Literal[
    "correct",
    "near",
    "wrong",
    "abstained",
    "invalid",
    "abstained_router",
    "abstained_model",
    "answered",
]
Evidence = Literal["all", "partial", "none"]

ANSWERABLE_OUTCOMES: tuple[Outcome, ...] = ("correct", "near", "wrong", "abstained")
UNANSWERABLE_OUTCOMES: tuple[Outcome, ...] = ("abstained_router", "abstained_model", "answered")


@dataclass(frozen=True)
class Excerpt:
    """One retrieved chunk, as saved with the answer. The text and whether the answer
    cited it are kept so the answer can be judged later - by the Phase 3 faithfulness
    judge - without re-running retrieval."""

    doc_id: str
    char_start: int
    char_end: int
    source_text: str = ""
    score: float = 0.0
    cited: bool = False

    def covers(self, doc_id: str, start: int, end: int) -> bool:
        # The doc_id check is not optional: character 203,125 exists in every filing.
        return self.doc_id == doc_id and self.char_start < end and start < self.char_end


@dataclass(frozen=True)
class AnswerRecord:
    """What the grader needs from one pipeline call."""

    question_id: str
    run: int
    text: str
    stop_reason: str | None
    model_called: bool
    excerpts: tuple[Excerpt, ...] = ()

    @property
    def valid(self) -> bool:
        """Did this call produce a finished answer? A call the router short-circuited
        made no model call, and its fixed abstention is a finished answer."""
        if not self.model_called:
            return True
        return self.stop_reason == "end_turn" and bool(self.text.strip())


@dataclass(frozen=True)
class GroupGrade:
    group: str
    target: float
    closest: float | None
    relative_error: float | None
    match: Match


@dataclass(frozen=True)
class Grade:
    question_id: str
    run: int
    category: str
    outcome: Outcome
    evidence: Evidence | None = None
    groups: tuple[GroupGrade, ...] = ()
    expected_winner: str | None = None
    claimed_winner: str | None = None
    review: tuple[str, ...] = ()
    # Set by a hand-read override: what the rules said, and why the hand-read disagreed or,
    # when the outcome is unchanged, why the flagged call was confirmed.
    rule_outcome: Outcome | None = None
    override_reason: str | None = None

    @property
    def needs_review(self) -> bool:
        """Flagged by a heuristic and not yet resolved by a hand-read."""
        return bool(self.review) and self.override_reason is None

    @property
    def unsupported(self) -> bool:
        """Wrong, with every piece of evidence retrieved: the model's failure."""
        return self.outcome == "wrong" and self.evidence == "all"


def abstained(text: str) -> bool:
    """Did the answer decline?

    The prompt's exact phrase is the contract. A decline in other words counts only
    when the answer offers no figure, because words like "unable to" also turn up in
    ordinary answers.
    """
    if ABSTAIN_PHRASE.lower() in text.lower():
        return True
    return declined(text) and not extract_figures(text)


def answer_winner(text: str, names: tuple[str, str]) -> str | None:
    """Which company the answer says is ahead, or None.

    The model's usual form leads with the winner alone - "**Target**, with total
    assets of..." - which has no comparative word for `claimed_winner` to anchor on.
    So a name standing by itself before a comma or dash at the very start counts. A
    name followed by a verb does not ("Kroger held less cash than Target" leads with
    the loser), and neither does a colon ("Target: $5,488 million. Kroger: ..." is a
    listing, not a claim).
    """
    for name in names:
        if re.match(rf"^[\s*_#]*{re.escape(name)}\b[\s*_]*[,—–]", text, re.IGNORECASE):
            return name
    return claimed_winner(text, names)


def evidence_coverage(question: GoldenQuestion, excerpts: tuple[Excerpt, ...]) -> Evidence:
    """How many evidence groups at least one excerpt covers. A group is satisfied by
    any of its alternative locations, the same rule the retrieval metric uses."""
    covered = sum(
        1
        for group in question.groups
        if any(
            excerpt.covers(span.doc_id, span.start, span.end)
            for span in question.alternatives(group)
            for excerpt in excerpts
        )
    )
    if covered == len(question.groups):
        return "all"
    return "partial" if covered else "none"


def figure_pattern(target: float) -> re.Pattern[str]:
    """How a figure in millions can be written in a filing: "11,172", "11.2 billion",
    "11.17 billion". The left guard stops "9 billion" matching inside "4.9 billion"
    and "1,172" inside "11,172"."""
    billions = target / 1000
    forms = [f"{target:,.0f}", f"{billions:.1f}", f"{billions:.2f}"]
    alternatives = [re.escape(forms[0])] + [re.escape(f) + r"\s*billion" for f in forms[1:]]
    return re.compile(r"(?<![\d.,])(?:" + "|".join(alternatives) + r")(?![\d])")


def text_coverage(question: GoldenQuestion, excerpts: tuple[Excerpt, ...]) -> list[bool]:
    """For each evidence group, whether its figure appears in the text of an excerpt
    from the same company.

    The labels undercount: in the baseline, 18 correct answers took their figure from
    an unlabelled MD&A or cash-flow passage. So whether the evidence was *there* is
    read off the excerpt text, with `evidence_coverage` kept for the label view.
    """
    covered: list[bool] = []
    for group in question.groups:
        target = group_target(question, group)
        if target is None:
            raise ValueError(f"{question.id}: group {group!r} has no figure to search for")
        pattern = figure_pattern(target)
        tickers = {span.doc_id.split("-")[0] for span in question.alternatives(group)}
        covered.append(
            any(
                excerpt.doc_id.split("-")[0] in tickers and pattern.search(excerpt.source_text)
                for excerpt in excerpts
            )
        )
    return covered


def match_groups(targets: list[tuple[str, float]], figures: list[float]) -> list[GroupGrade]:
    """Pair each evidence group with its own figure from the answer.

    Exclusive: a figure can satisfy at most one group, and the closest pairs are taken
    first. Matching each group independently would let "$49,953 million" answer both
    halves of a cross-year question whose other figure, 50,505, is 1.1% away - one
    number graded as two.
    """
    pairs = sorted(
        (abs(figure - target) / abs(target), gi, fi)
        for gi, (_, target) in enumerate(targets)
        for fi, figure in enumerate(figures)
        if target
    )
    assigned: dict[int, float] = {}
    used: set[int] = set()
    for _, gi, fi in pairs:
        if gi not in assigned and fi not in used:
            assigned[gi] = figures[fi]
            used.add(fi)

    grades = []
    for gi, (group, target) in enumerate(targets):
        m = match_figure(target, [assigned[gi]] if gi in assigned else [])
        grades.append(GroupGrade(group, target, m.closest, m.relative_error, m.match))
    return grades


def grade(question: GoldenQuestion, record: AnswerRecord) -> Grade:
    if record.question_id != question.id:
        raise ValueError(f"record for {record.question_id} graded against {question.id}")

    base = {"question_id": question.id, "run": record.run, "category": question.category}

    if not question.answerable:
        if not record.valid:
            return Grade(**base, outcome="invalid")
        if not record.model_called:
            return Grade(**base, outcome="abstained_router")
        if abstained(record.text):
            review = ("declined but also gave figures",) if extract_figures(record.text) else ()
            return Grade(**base, outcome="abstained_model", review=review)
        return Grade(**base, outcome="answered")

    evidence = evidence_coverage(question, record.excerpts)
    if not record.valid:
        return Grade(**base, outcome="invalid", evidence=evidence)

    figures = extract_figures(record.text)
    targets: list[tuple[str, float]] = []
    for group in question.groups:
        target = group_target(question, group)
        if target is None:
            # No usable question needs prose grading today. One that arrives should
            # fail loudly here rather than be scored by a rule written for figures.
            raise ValueError(f"{question.id}: group {group!r} has no figure to grade against")
        targets.append((group, target))
    groups = match_groups(targets, figures)

    if not record.model_called or abstained(record.text):
        # Declines often quote context ("accrued salaries of $1,267 million"). Worth a
        # read only when a quoted figure is part of the answer: half answered, half
        # declined.
        partial = any(g.match != "none" for g in groups)
        review = ("declined, but gave part of the answer",) if partial else ()
        return Grade(**base, outcome="abstained", evidence=evidence, review=review)

    review: list[str] = []
    matches = {g.match for g in groups}
    if "none" in matches:
        outcome: Outcome = "wrong"
    elif matches == {"exact"}:
        outcome = "correct"
    else:
        outcome = "near"
        review.append("within 2% but not 0.5%")

    expected = winner = None
    if question.category == "cross_company":
        names = comparison_names(question)
        if names is None:
            raise ValueError(f"{question.id}: expected answer does not name a winner and loser")
        expected, winner = names[0], answer_winner(record.text, names)
        if outcome != "wrong":
            if winner is None:
                outcome = "near"
                review.append("could not tell which company the answer says is ahead")
            elif winner != expected:
                # Both figures present under the wrong winner: a swapped attribution.
                outcome = "wrong"

    # The prompt says to lead with the answer. A single-figure answer whose match
    # appears only after some other figure may be quoting the right number as context
    # for a wrong one - "15,800 million, up from 14,505" - and match_figure, which
    # takes the closest figure anywhere, would call that correct.
    if outcome == "correct" and len(groups) == 1 and figures:
        lead = figures[0]
        if abs(lead - groups[0].target) / groups[0].target > EXACT_TOLERANCE:
            review.append("the matching figure is not the first figure given")

    return Grade(
        **base,
        outcome=outcome,
        evidence=evidence,
        groups=tuple(groups),
        expected_winner=expected,
        claimed_winner=winner,
        review=tuple(review),
    )


def apply_overrides(grades: list[Grade], overrides: list[dict[str, Any]]) -> list[Grade]:
    """Apply hand-read decisions to graded calls.

    Each entry names a question, the runs it covers, the outcome the hand-read decided, and a
    reason - a changed outcome is never unexplained. An entry whose outcome matches the
    rules is a *confirmation* and clears the call's review flag. An entry that neither
    changes an outcome nor resolves a flag is stale - usually because a grader fix made
    it unnecessary - and is refused, so the file only ever holds decisions still doing
    work.
    """
    by_key = {(g.question_id, g.run): g for g in grades}
    for entry in overrides:
        qid, outcome = entry.get("question_id"), entry.get("outcome")
        reason = str(entry.get("reason") or "").strip()
        if not reason:
            raise ValueError(f"override for {qid} has no reason")
        for run in entry.get("runs", []):
            key = (qid, run)
            if key not in by_key:
                raise ValueError(f"override for {qid} run {run}, which was not graded")
            current = by_key[key]
            allowed = (
                UNANSWERABLE_OUTCOMES
                if current.category == "unanswerable"
                else (ANSWERABLE_OUTCOMES)
            )
            if outcome not in allowed:
                raise ValueError(f"override for {qid} run {run}: {outcome!r} not in {allowed}")
            if outcome == current.outcome and not current.review:
                raise ValueError(
                    f"stale override for {qid} run {run}: already {outcome} with nothing to review"
                )
            by_key[key] = replace(
                current, outcome=outcome, rule_outcome=current.outcome, override_reason=reason
            )
    return [by_key[(g.question_id, g.run)] for g in grades]


def _rates(counts: Counter[str], total: int) -> dict[str, float]:
    return {k: round(v / total, 4) for k, v in counts.items()} if total else {}


def _answerable_block(grades: list[Grade]) -> dict[str, Any]:
    """Counts and rates over valid calls. Rates share one denominator - every valid
    answerable call - so correct, near, wrong and abstained sum to 1, and
    unsupported is the part of wrong that the critic could fix."""
    valid = [g for g in grades if g.outcome != "invalid"]
    # Seeded with zeros so an outcome that never happened is reported as 0, not absent.
    outcomes = Counter({k: 0 for k in ANSWERABLE_OUTCOMES})
    outcomes.update(g.outcome for g in valid)
    wrong_by_evidence = Counter(g.evidence for g in valid if g.outcome == "wrong")
    unsupported = sum(1 for g in valid if g.unsupported)
    return {
        "calls": len(grades),
        "valid": len(valid),
        "invalid": len(grades) - len(valid),
        "counts": dict(outcomes),
        "rates": _rates(outcomes, len(valid)),
        "wrong_by_evidence": {e: wrong_by_evidence.get(e, 0) for e in ("all", "partial", "none")},
        "unsupported": unsupported,
        "unsupported_rate": round(unsupported / len(valid), 4) if valid else 0.0,
    }


def summarize(grades: list[Grade]) -> dict[str, Any]:
    answerable = [g for g in grades if g.category != "unanswerable"]
    unanswerable = [g for g in grades if g.category == "unanswerable"]

    by_category: dict[str, list[Grade]] = defaultdict(list)
    for g in answerable:
        by_category[g.category].append(g)

    # Reported as counts: the model's own abstentions rest on four questions, too few
    # for a rate to mean much.
    unanswerable_counts = Counter({k: 0 for k in UNANSWERABLE_OUTCOMES})
    unanswerable_counts.update(g.outcome for g in unanswerable)

    # A question whose valid runs disagree is where run-to-run variance lives, and
    # where a Phase 3 delta of one question could be noise.
    per_question: dict[str, set[str]] = defaultdict(set)
    for g in grades:
        if g.outcome != "invalid":
            per_question[g.question_id].add(g.outcome)
    unstable = sorted(qid for qid, seen in per_question.items() if len(seen) > 1)

    return {
        "calls": len(grades),
        "invalid": sum(1 for g in grades if g.outcome == "invalid"),
        "needs_review": sum(1 for g in grades if g.needs_review),
        "overridden": sum(1 for g in grades if g.rule_outcome not in (None, g.outcome)),
        "confirmed": sum(1 for g in grades if g.override_reason and g.rule_outcome == g.outcome),
        "answerable": _answerable_block(answerable),
        "by_category": {c: _answerable_block(gs) for c, gs in sorted(by_category.items())},
        "unanswerable": {"calls": len(unanswerable), "counts": dict(unanswerable_counts)},
        "unstable_questions": unstable,
    }
