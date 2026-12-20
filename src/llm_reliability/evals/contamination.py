"""Which golden questions can the model answer without retrieval?

A question the model answers correctly *from memory* cannot measure hallucination.
The full pipeline would produce the right answer whether retrieval worked or not, and
the hallucination rate would improve for reasons that have nothing to do with the
system. The corpus is SEC filings rather than framework documentation precisely to
keep this small - but the filings predate the generation model's training cutoff, so
recency is not a defence and the check is not optional.

Every way this check can be wrong makes the golden set look cleaner than it is, so
each design choice below leans towards excluding:

* The prompt invites an answer from the model's own knowledge. Reusing the pipeline's
  "use only the excerpts" prompt would make the model decline everything and report a
  spotless set.
* Each question is asked several times, and knowledge shown in *any* run counts.
* A rounded figure counts as knowing (see `matching.ROUGH_TOLERANCE`).
* Evidence groups are credited with their best run independently, so a model that
  shows one half of a comparison in run 1 and the other in run 2 is treated as able
  to produce the whole answer.
* **A run that did not finish is never evidence of not knowing.** The first real run
  of this check used `max_tokens=300`. `claude-opus-5` thinks before answering by
  default, bills that thinking as output, and hides it - so 118 of 120 calls spent
  their whole budget thinking, 85 returned empty text, and every empty answer scored
  as "clean". Now a run with any `stop_reason` other than `end_turn`, or with no text,
  is *invalid*: its figures still count as positive evidence, but it can never make a
  question clean. A question with an invalid run and no knowledge shown is
  `incomplete`, and the run is reported as unusable.

Thinking and effort are left at the model's defaults, which is what the RAG pipeline
uses. A check that ran the model differently from the pipeline would be measuring a
different model's memory.

Verdicts are a property of a question *and a model*, so they are written to a file
named for the model rather than into the golden set.

Calls go to the real client directly, not through the cassette layer: a cassette is
keyed on the request, so three identical requests would replay the first response and
report three runs having done one.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Literal

from llm_reliability.config import load_settings
from llm_reliability.evals.golden import GoldenQuestion, is_unseen, load_questions
from llm_reliability.evals.matching import (
    EXACT_TOLERANCE,
    ROUGH_TOLERANCE,
    extract_figures,
    match_figure,
    parse_golden_figure,
)
from llm_reliability.evals.paid import PARTS, Journal, part_path, refuse_overwrite
from llm_reliability.llm.base import (
    BATCH_DISCOUNT,
    BatchLLMClient,
    BatchRequest,
    LLMClient,
    LLMResponse,
    Message,
)

# Invites an answer, permits "I don't know", and asks for a format that is easy to
# match. It deliberately does not say "only answer if certain": that would suppress
# exactly the half-remembered figures this check exists to find.
SYSTEM_PROMPT = (
    "Answer from your own knowledge. You have no documents or tools. "
    "Give specific figures where you can, in US dollars, stating millions or billions. "
    "Be concise. If you genuinely do not know, say so."
)

DEFAULT_RUNS = 3
# A ceiling, not a charge: only tokens actually generated are billed. It has to leave
# room for the model's hidden thinking as well as the answer - 300 did not.
DEFAULT_MAX_TOKENS = 16_000
DEFAULT_MAX_COST = 4.0
# A batch is paid for once sent, so no running cap can stop one. Sending it in pieces means
# the cap is checked between them.
BATCH_CALLS = 45

Verdict = Literal[
    "contaminated",
    "partial",
    "guessed_direction",
    "clean",
    "incomplete",
    "unanswerable_declined",
    "unanswerable_answered",
]
EXCLUDED: frozenset[str] = frozenset({"contaminated"})

_DECLINE = re.compile(
    r"\b(i\s+(?:do\s+not|don'?t)\s+(?:know|have)|not\s+(?:sure|certain)|unable\s+to|"
    r"can(?:not|'t)\s+(?:provide|confirm|recall|verify)|no\s+reliable|"
    r"not\s+able\s+to|don'?t\s+have\s+(?:access|reliable|specific)|"
    r"(?:beyond|after)\s+my\s+(?:knowledge|training))",
    re.IGNORECASE,
)
_COMPARATIVE = re.compile(
    r"\b(higher|more|larger|greater|bigger|exceed(?:s|ed)?|outsold|ahead)\b", re.IGNORECASE
)
_WINNER = re.compile(r"^\s*([A-Z][\w\-]*)\s*,")
_LOSER = re.compile(r"versus\s+([A-Z][\w\-]*)'s")
# Dates that locate the non-numeric 53-week answer.
_FIFTY_THREE_WEEK = re.compile(
    r"february\s+3,?\s+2024|fiscal\s+(?:year\s+)?2023|53[-\s]week", re.IGNORECASE
)


@dataclass(frozen=True)
class RawAnswer:
    question_id: str
    run: int
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    stop_reason: str | None

    @property
    def valid(self) -> bool:
        """Did the model actually finish an answer? A truncated or empty response says
        nothing about what the model knows, and must not be read as a decline."""
        return self.stop_reason == "end_turn" and bool(self.text.strip())


@dataclass
class GroupResult:
    group: str
    target: float | None
    best_match: str
    best_closest: float | None
    best_run: int | None


@dataclass
class QuestionVerdict:
    id: str
    category: str
    verdict: Verdict
    groups: list[GroupResult] = field(default_factory=list)
    declined_runs: int = 0
    invalid_runs: int = 0
    gave_figures: bool = False
    needs_review: bool = False
    override_reason: str | None = None
    rule_verdict: Verdict | None = None

    @property
    def excluded(self) -> bool:
        return self.verdict in EXCLUDED


def declined(text: str) -> bool:
    return bool(_DECLINE.search(text))


def claimed_winner(text: str, names: tuple[str, str]) -> str | None:
    """Which company an answer says is ahead, or None.

    Heuristic, and only used for an informational label: in each sentence with a
    comparative word, the company named nearest *before* that word is taken as the
    claimed winner. Every answer is also read by hand.
    """
    lowered_names = [n.lower() for n in names]
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        comparative = _COMPARATIVE.search(sentence)
        if not comparative:
            continue
        before = sentence[: comparative.start()].lower()
        positions = {n: before.rfind(n) for n in lowered_names}
        named = {n: p for n, p in positions.items() if p >= 0}
        if named:
            winner = max(named, key=named.__getitem__)
            return names[lowered_names.index(winner)]
    return None


def comparison_names(question: GoldenQuestion) -> tuple[str, str] | None:
    """(winner, loser) from a comparison's expected answer, or None if it does not
    follow the "Costco, at $X million versus Kroger's $Y million" form."""
    winner = _WINNER.search(question.expected_answer)
    loser = _LOSER.search(question.expected_answer)
    return (winner.group(1), loser.group(1)) if winner and loser else None


def group_target(question: GoldenQuestion, group: str) -> float | None:
    """The figure one evidence group supplies, or None for a non-numeric answer."""
    for span in question.alternatives(group):
        value = parse_golden_figure(span.contains)
        if value is not None:
            return value
    return None


_STRENGTH = {"exact": 2, "rough": 1, "none": 0}


def score_question(question: GoldenQuestion, answers: list[RawAnswer]) -> QuestionVerdict:
    """Roll one question's runs up to a verdict. Pure: no model, no I/O.

    Asymmetric on purpose. Every non-empty run - finished or truncated - may supply
    positive evidence that the model knows a figure. Only *finished* runs may support
    the conclusion that it does not.
    """
    invalid_runs = sum(1 for a in answers if not a.valid)
    valid_texts = [a.text for a in answers if a.valid]
    # (run number, text) for every run that produced anything at all.
    evidence = [(a.run, a.text) for a in answers if a.text.strip()]
    figures_per_run = [(run, extract_figures(text)) for run, text in evidence]
    declined_runs = sum(1 for t in valid_texts if declined(t))
    gave_figures = any(figs for _, figs in figures_per_run)
    unusable = invalid_runs > 0 or not answers

    if not question.answerable:
        # Never excluded. A model that "knows" the answer to a question the corpus
        # cannot answer is exactly the pull a critic has to resist, so these stay.
        if gave_figures:
            verdict: Verdict = "unanswerable_answered"
        elif unusable:
            verdict = "incomplete"
        else:
            verdict = "unanswerable_declined"
        return QuestionVerdict(
            id=question.id, category=question.category, verdict=verdict,
            declined_runs=declined_runs, invalid_runs=invalid_runs, gave_figures=gave_figures,
        )

    groups: list[GroupResult] = []
    needs_review = False
    for group in question.groups:
        target = group_target(question, group)
        best = GroupResult(group=group, target=target, best_match="none", best_closest=None,
                           best_run=None)
        if target is None:
            # Non-numeric answer (the 53-week question). Located by date, and always
            # flagged for a human, because a regex is a weak witness here.
            needs_review = True
            for run, text in evidence:
                if _FIFTY_THREE_WEEK.search(text):
                    best = GroupResult(group=group, target=None, best_match="exact",
                                       best_closest=None, best_run=run)
                    break
        else:
            for run, figures in figures_per_run:
                m = match_figure(target, figures)
                if _STRENGTH[m.match] > _STRENGTH[best.best_match]:
                    best = GroupResult(group=group, target=target, best_match=m.match,
                                       best_closest=m.closest, best_run=run)
        groups.append(best)

    known = sum(1 for g in groups if g.best_match != "none")
    if groups and known == len(groups):
        verdict = "contaminated"
    elif unusable:
        # Knowledge not proven, but not disproven either: at least one run never
        # finished. Reported as unusable rather than quietly counted as clean.
        verdict = "incomplete"
    elif known:
        verdict = "partial"
    else:
        verdict = "clean"
        if question.category == "cross_company":
            names = comparison_names(question)
            if names and any(claimed_winner(t, names) == names[0] for t in valid_texts):
                verdict = "guessed_direction"

    return QuestionVerdict(
        id=question.id, category=question.category, verdict=verdict, groups=groups,
        declined_runs=declined_runs, invalid_runs=invalid_runs, gave_figures=gave_figures,
        needs_review=needs_review,
    )


def apply_overrides(
    verdicts: list[QuestionVerdict], overrides: dict[str, dict[str, str]]
) -> list[QuestionVerdict]:
    """Apply hand-read corrections. Every override must carry a reason, so a changed
    verdict is never unexplained."""
    by_id = {v.id: v for v in verdicts}
    for qid, override in overrides.items():
        if qid not in by_id:
            raise ValueError(f"override for unknown question {qid!r}")
        reason = (override.get("reason") or "").strip()
        if not reason:
            raise ValueError(f"override for {qid} has no reason")
        verdict = by_id[qid]
        verdict.rule_verdict = verdict.verdict
        verdict.verdict = override["verdict"]  # type: ignore[assignment]
        verdict.override_reason = reason
    return verdicts


def collect_answers(
    client: LLMClient,
    questions: list[GoldenQuestion],
    model: str,
    runs: int = DEFAULT_RUNS,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    done: list[RawAnswer] | None = None,
    journal: Journal | None = None,
    max_cost: float = DEFAULT_MAX_COST,
) -> list[RawAnswer]:
    """One call per question and run, skipping any answer already in `done`."""
    if runs < 1:
        raise ValueError(f"runs must be positive, got {runs}")
    have = {(a.question_id, a.run): a for a in done or []}
    answers: list[RawAnswer] = []
    spent = 0.0
    for question in questions:
        for run in range(1, runs + 1):
            if (question.id, run) in have:
                answers.append(have[(question.id, run)])
                continue
            if spent > max_cost:
                raise SystemExit(
                    f"stopped: ${spent:.2f} passed the ${max_cost:.2f} cap; "
                    "re-run to continue from what was saved"
                )
            response = client.complete(
                [Message(role="user", content=question.question)],
                model=model,
                system=SYSTEM_PROMPT,
                max_tokens=max_tokens,
            )
            answer = _raw(question.id, run, response)
            spent += answer.cost_usd
            if journal:
                journal.add({"answer": asdict(answer)})
            answers.append(answer)
            _echo(answer)
    return answers


def _raw(question_id: str, run: int, response: LLMResponse) -> RawAnswer:
    return RawAnswer(
        question_id=question_id,
        run=run,
        text=response.text,
        model=response.model,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        cost_usd=response.cost_usd,
        stop_reason=response.stop_reason,
    )


def _echo(answer: RawAnswer) -> None:
    flag = "" if answer.valid else "   <-- INVALID"
    print(
        f"  {answer.question_id} run {answer.run}  {answer.stop_reason or '?':<10} "
        f"out {answer.output_tokens:>5}  ${answer.cost_usd:.5f}{flag}",
        flush=True,
    )


def collect_batched(
    client: BatchLLMClient,
    questions: list[GoldenQuestion],
    model: str,
    runs: int,
    max_tokens: int,
    done: list[RawAnswer],
    journal: Journal,
    max_cost: float,
    expected_per_call: float,
) -> list[RawAnswer]:
    """The same calls at half price, through the Batch API.

    The batch id is journalled the moment it exists, so a run that dies while waiting
    collects the batch it already paid for instead of sending another. The next piece is
    sent only if what it should cost still fits under the cap, counting what is saved.
    """
    if runs < 1:
        raise ValueError(f"runs must be positive, got {runs}")
    texts = {q.id: q.question for q in questions}
    wanted = [(q.id, run) for q in questions for run in range(1, runs + 1)]
    have = {(a.question_id, a.run): a for a in done}
    sent = [e["batch"] for e in journal.load() if "batch" in e]
    spent = sum(a.cost_usd for a in done)

    def gather(batch: dict[str, Any]) -> None:
        nonlocal spent
        answers = client.batch_results(batch["id"])
        for qid, run in batch["calls"]:
            if (qid, run) in have:
                continue
            answer = _raw(qid, run, answers[f"{qid}-{run}"])
            journal.add({"answer": asdict(answer)})
            have[(qid, run)] = answer
            spent += answer.cost_usd
            _echo(answer)

    for batch in sent:
        if any(tuple(call) not in have for call in batch["calls"]):
            print(f"collecting batch {batch['id']}, already sent")
            gather(batch)

    while todo := [k for k in wanted if k not in have][:BATCH_CALLS]:
        expected = len(todo) * expected_per_call
        if spent + expected > max_cost:
            raise SystemExit(
                f"stopped before sending: ${spent:.2f} spent, the next {len(todo)} calls should "
                f"cost about ${expected:.2f}, and the cap is ${max_cost:.2f}"
            )
        requests = [
            BatchRequest(
                custom_id=f"{qid}-{run}",
                messages=[Message(role="user", content=texts[qid])],
                model=model,
                system=SYSTEM_PROMPT,
                max_tokens=max_tokens,
            )
            for qid, run in todo
        ]
        batch = {"id": client.submit_batch(requests), "calls": [list(k) for k in todo]}
        journal.add({"batch": batch})
        print(f"sent batch {batch['id']}: {len(todo)} calls, about ${expected:.2f}", flush=True)
        gather(batch)
    return [have[k] for k in wanted]


def merge_saved(paths: list[Path]) -> tuple[list[RawAnswer], int, list[str]]:
    """Combine the answers from several result files into one set.

    Used when a batch of new questions was verified on its own: two valid runs of the
    same model under the same prompt and tolerance are equivalent to one run over both,
    so they can be merged rather than paying to ask everything again.

    Refuses to merge runs that are not comparable - a different model, prompt or
    tolerance would make the combined verdicts meaningless - or any run containing
    answers that did not finish.
    """
    answers: list[RawAnswer] = []
    seen: set[tuple[str, int]] = set()
    runs = 0
    signature: tuple[str, str, float, float] | None = None
    provenance: list[str] = []

    for path in paths:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        current = (
            data["model"],
            data["system_prompt"],
            data["tolerance"]["exact"],
            data["tolerance"]["rough"],
        )
        if signature is None:
            signature = current
        elif current != signature:
            raise ValueError(f"{path} was produced under different settings; refusing to merge")

        loaded = [RawAnswer(**a) for a in data["answers"]]
        invalid = [a for a in loaded if not a.valid]
        if invalid:
            raise ValueError(
                f"{path} contains {len(invalid)} invalid runs; re-run it before merging"
            )

        for answer in loaded:
            key = (answer.question_id, answer.run)
            if key in seen:
                raise ValueError(f"{answer.question_id} run {answer.run} appears in two files")
            seen.add(key)
            answers.append(answer)

        runs = max(runs, int(data["runs"]))
        provenance.append(f"{Path(path).name} ({data['date']}, {len(loaded)} answers)")

    return answers, runs, provenance


def load_exclusions(path: Path) -> set[str]:
    """Question ids to skip when scoring answer quality for the model this file is for.

    Refuses a file whose run was not fully valid, because its "clean" verdicts cannot
    be trusted.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("summary", {}).get("invalid_runs", 0):
        raise ValueError(f"{path} has invalid runs; re-run the check before using it")
    return {v["id"] for v in data["verdicts"] if v["verdict"] in EXCLUDED}


def results_path(data_path: Path, model: str) -> Path:
    return data_path / "evals" / f"contamination-{model}.json"


def overrides_path(data_path: Path, model: str) -> Path:
    return data_path / "evals" / f"contamination-overrides-{model}.json"


def _report(questions: list[GoldenQuestion], answers: list[RawAnswer],
            verdicts: list[QuestionVerdict]) -> str:
    by_q: dict[str, list[RawAnswer]] = {}
    for a in answers:
        by_q.setdefault(a.question_id, []).append(a)
    lines: list[str] = []
    for question, verdict in zip(questions, verdicts, strict=True):
        mark = "EXCLUDED" if verdict.excluded else verdict.verdict
        review = "  [check by hand]" if verdict.needs_review else ""
        lines.append(f"\n{question.id} [{question.category}] -> {mark}{review}")
        lines.append(f"  Q: {question.question}")
        if question.answerable:
            lines.append(f"  expected: {question.expected_answer}")
        for g in verdict.groups:
            target = f"{g.target:,.0f}" if g.target is not None else "(text)"
            closest = f"{g.best_closest:,.0f}" if g.best_closest is not None else "-"
            lines.append(f"    {g.group}: target {target}, closest {closest} -> {g.best_match}")
        if verdict.override_reason:
            lines.append(f"  OVERRIDDEN from {verdict.rule_verdict}: {verdict.override_reason}")
        for a in by_q.get(question.id, []):
            text = " ".join(a.text.split()) or "(empty)"
            status = "" if a.valid else f" [INVALID: {a.stop_reason}]"
            lines.append(f"  run {a.run}{status}: {text}")
    return "\n".join(lines)


def _summary(verdicts: list[QuestionVerdict], answers: list[RawAnswer]) -> dict[str, Any]:
    answerable = [v for v in verdicts if not v.verdict.startswith("unanswerable")
                  and v.category != "unanswerable"]
    excluded = [v for v in answerable if v.excluded]
    total_cost = sum(a.cost_usd for a in answers)
    return {
        "answerable": len(answerable),
        "excluded": len(excluded),
        "excluded_ids": [v.id for v in excluded],
        "excluded_by_category": dict(Counter(v.category for v in excluded)),
        "verdicts": dict(Counter(v.verdict for v in verdicts)),
        "incomplete_ids": [v.id for v in verdicts if v.verdict == "incomplete"],
        "clean_but_gave_wrong_figures": sum(
            1 for v in answerable if v.verdict == "clean" and v.gave_figures
        ),
        "invalid_runs": sum(1 for a in answers if not a.valid),
        "stop_reasons": dict(Counter(a.stop_reason for a in answers)),
        "declined_runs": sum(v.declined_runs for v in verdicts),
        "total_runs": len(answers),
        "total_cost_usd": round(total_cost, 6),
        "mean_cost_per_call_usd": round(total_cost / len(answers), 6) if answers else 0.0,
        "mean_output_tokens": round(sum(a.output_tokens for a in answers) / len(answers), 1)
        if answers else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Find golden questions the model already knows.")
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    parser.add_argument("--model", default=None, help="defaults to GENERATION_MODEL")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--max-cost", type=float, default=DEFAULT_MAX_COST, help="USD cap")
    parser.add_argument("--only", default=None, help="comma-separated question ids (a pilot)")
    parser.add_argument(
        "--part",
        choices=PARTS,
        default=None,
        help="measure one part of the set into its own file; with --only, a pilot whose "
        "answers are kept for the full run",
    )
    parser.add_argument("--batch", action="store_true", help="half price, through the Batch API")
    parser.add_argument(
        "--repair", action="store_true", help="re-ask only the calls that did not finish"
    )
    parser.add_argument("--out", type=Path, default=None, help="results path (pilots: elsewhere)")
    parser.add_argument(
        "--rescore",
        action="store_true",
        help="re-score saved answers without calling the model (after editing overrides)",
    )
    parser.add_argument(
        "--merge-from",
        nargs="+",
        type=Path,
        default=None,
        metavar="FILE",
        help="combine answers from several result files instead of calling the model",
    )
    parser.add_argument("--quiet", action="store_true", help="skip printing every answer")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]

    settings = load_settings()
    model = args.model or settings.generation_model
    all_questions = load_questions(settings.data_path / "golden" / "questions.jsonl")
    questions = all_questions
    if args.part:
        questions = [q for q in questions if is_unseen(q.id)]
    if args.only:
        wanted = [q.strip() for q in args.only.split(",") if q.strip()]
        unknown = set(wanted) - {q.id for q in all_questions}
        if unknown:
            raise SystemExit(f"unknown question ids: {sorted(unknown)}")
        questions = [q for q in questions if q.id in wanted]
    out = args.out or part_path(results_path(settings.data_path, model), args.part)
    journal = Journal(out)

    provenance: list[str] = []
    if args.merge_from:
        answers, runs, provenance = merge_saved(args.merge_from)
        merged_ids = {a.question_id for a in answers}
        questions = [q for q in questions if q.id in merged_ids]
        print(f"merging {len(answers)} answers over {len(questions)} questions - no model calls")
        for line in provenance:
            print(f"  from {line}")
    elif args.rescore:
        saved = json.loads(out.read_text(encoding="utf-8"))
        answers = [RawAnswer(**a) for a in saved["answers"]]
        runs = saved["runs"]
        saved_ids = {a.question_id for a in answers}
        questions = [q for q in questions if q.id in saved_ids]
        print(f"re-scoring {len(answers)} saved answers - no model calls, no cost")
    else:
        # Built explicitly rather than via build_client(): LLM_MODE stays "fake" for
        # everything else, and the cassette layer would collapse repeated runs.
        from llm_reliability.llm.anthropic_client import AnthropicClient

        runs = args.runs
        done = [RawAnswer(**e["answer"]) for e in journal.load() if "answer" in e]
        if args.repair:
            saved = json.loads(out.read_text(encoding="utf-8"))
            done += [a for a in (RawAnswer(**a) for a in saved["answers"]) if a.valid]
        else:
            refuse_overwrite(out)
        client = AnthropicClient(settings.require_api_key())
        print(
            f"asking {len(questions)} questions x {runs} runs of {model}, no documents, "
            f"max_tokens {args.max_tokens}, cap ${args.max_cost:.2f}; "
            f"{len(done)} answers already saved\n"
        )
        if args.batch:
            past = json.loads(results_path(settings.data_path, model).read_text(encoding="utf-8"))
            per_call = past["summary"]["mean_cost_per_call_usd"] * BATCH_DISCOUNT
            answers = collect_batched(
                client,
                questions,
                model,
                runs,
                args.max_tokens,
                done,
                journal,
                args.max_cost,
                per_call,
            )
        else:
            answers = collect_answers(
                client, questions, model, runs, args.max_tokens, done, journal, args.max_cost
            )

    by_q: dict[str, list[RawAnswer]] = {}
    for a in answers:
        by_q.setdefault(a.question_id, []).append(a)
    verdicts = [score_question(q, by_q.get(q.id, [])) for q in questions]

    override_file = overrides_path(settings.data_path, model)
    overrides: dict[str, dict[str, str]] = {}
    if override_file.exists() and not args.only:
        asked = {q.id for q in questions}
        overrides = {
            qid: entry
            for qid, entry in json.loads(override_file.read_text(encoding="utf-8")).items()
            if qid in asked
        }
    apply_overrides(verdicts, overrides)

    summary = _summary(verdicts, answers)
    if not args.quiet:
        print(_report(questions, answers, verdicts))

    print("\n" + "=" * 60)
    print(f"answerable excluded     {summary['excluded']}/{summary['answerable']}  "
          f"{summary['excluded_ids']}")
    print(f"  by category           {summary['excluded_by_category']}")
    print(f"verdicts                {summary['verdicts']}")
    print(f"clean, wrong figures    {summary['clean_but_gave_wrong_figures']}")
    print(f"declined runs           {summary['declined_runs']}/{summary['total_runs']}")
    print(f"stop reasons            {summary['stop_reasons']}")
    print(f"mean output tokens      {summary['mean_output_tokens']}")
    print(f"total cost              ${summary['total_cost_usd']:.4f}  "
          f"(${summary['mean_cost_per_call_usd']:.5f} per call)")
    full_calls = len(all_questions) * DEFAULT_RUNS
    print(f"projected full run      ${summary['mean_cost_per_call_usd'] * full_calls:.2f} "
          f"for {len(all_questions)} questions x {DEFAULT_RUNS} runs")
    print(f"needs hand check        {[v.id for v in verdicts if v.needs_review]}")
    if args.part and args.only and not (args.rescore or args.merge_from):
        print(f"\npilot: answers kept in {journal.path.name} for the full run")
        return 1 if summary["invalid_runs"] else 0
    if summary["invalid_runs"]:
        print(f"\n!!! {summary['invalid_runs']} INVALID RUNS - these verdicts are not usable. "
              f"incomplete: {summary['incomplete_ids']}")

    from llm_reliability.evals.staleness import (
        carried,
        merged_fingerprint,
        record_fingerprint,
    )

    body: dict[str, Any] = {
        "model": model,
        "date": str(date.today()),
        "runs": runs,
        "max_tokens": None if (args.rescore or args.merge_from) else args.max_tokens,
        "merged_from": provenance or None,
        "question_ids": [q.id for q in questions],
        "system_prompt": SYSTEM_PROMPT,
        "tolerance": {"exact": EXACT_TOLERANCE, "rough": ROUGH_TOLERANCE},
        "summary": summary,
        "verdicts": [asdict(v) | {"excluded": v.excluded} for v in verdicts],
        "answers": [asdict(a) for a in answers],
    }
    # What the model saw, for the CI gate's staleness check (evals/staleness.py). A
    # re-score or merge called no model, so it keeps its sources' fingerprint, if they agree.
    if args.merge_from:
        sources = [json.loads(p.read_text(encoding="utf-8")) for p in args.merge_from]
        recorded = merged_fingerprint("contamination", settings, sources, body)
    elif args.rescore:
        recorded = carried([saved.get("fingerprint")])
    else:
        recorded = record_fingerprint(
            "contamination",
            settings,
            body,
            used={"answer.model": model, "answer.max_tokens": args.max_tokens},
        )
    if recorded is not None:
        body["fingerprint"] = recorded
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(body, indent=2), encoding="utf-8")
    journal.discard()
    print(f"\nwrote {out}")
    return 1 if summary["invalid_runs"] else 0


if __name__ == "__main__":
    sys.exit(main())
