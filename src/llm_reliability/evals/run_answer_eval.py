"""The Phase 2b baseline: ask the golden set through the pipeline, save, grade.

    python -m llm_reliability.evals.run_answer_eval --only q001 --runs 1   # pilot
    python -m llm_reliability.evals.run_answer_eval                        # full run
    python -m llm_reliability.evals.run_answer_eval --regrade              # no calls

This is the "before" number Phase 3 is measured against, so the run is saved whole:
every answer with its retrieved excerpts, their text, which ones it cited, usage,
cost, latency and stop reason. Any metric added later - the Phase 3 faithfulness
judge above all - is scored against these exact answers instead of a re-run, which
after Phase 3 exists could no longer be done cleanly.

Settings that make the numbers what they are, and why:

* **Questions:** every golden question minus those the contamination check excluded
  for this model. Refuses to start if that check has not been run or was not valid.
* **Retrieval:** the measured Phase 2c stack, from `rag.stack` with its defaults.
* **max_tokens 16,000**, not the pipeline's 4,096. A ceiling, not a charge: only
  generated tokens are billed. Opus 5 thinks before answering and bills that thinking
  as output; a low ceiling returns empty text with no error. Phase 3 must use the same.
* **The real client, built directly.** `LLM_MODE` stays `fake` for everything else,
  and the cassette layer is keyed on the request, so it would replay run 1 as runs 2
  and 3 and report three runs having done one.
* **A cost cap.** The run stops and saves what it has once spend passes `--max-cost`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from llm_reliability.config import load_settings
from llm_reliability.evals.answer_grading import (
    AnswerRecord,
    Excerpt,
    Grade,
    apply_overrides,
    grade,
    summarize,
)
from llm_reliability.evals.contamination import load_exclusions, results_path
from llm_reliability.evals.golden import (
    GoldenQuestion,
    distinct_questions,
    is_unseen,
    load_questions,
)
from llm_reliability.evals.matching import EXACT_TOLERANCE, ROUGH_TOLERANCE
from llm_reliability.evals.paid import PARTS, Journal, part_path, refuse_overwrite
from llm_reliability.rag.pipeline import Answer, BaselineRAG
from llm_reliability.rag.prompts import SYSTEM_PROMPT
from llm_reliability.rag.retrieval import DEFAULT_K

DEFAULT_RUNS = 3
DEFAULT_MAX_TOKENS = 16_000
# Twice the ~$3.10 estimate: room for a longer-than-expected answer, not for a mistake.
DEFAULT_MAX_COST = 6.0


@dataclass(frozen=True)
class SavedAnswer:
    """One pipeline call, as written to the results file."""

    question_id: str
    run: int
    text: str
    stop_reason: str | None
    model_called: bool
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    retrieval_s: float
    generation_s: float
    excerpts: tuple[Excerpt, ...] = ()

    @classmethod
    def from_answer(cls, question_id: str, run: int, answer: Answer) -> SavedAnswer:
        cited = answer.cited_indices
        return cls(
            question_id=question_id,
            run=run,
            text=answer.text,
            stop_reason=answer.stop_reason,
            model_called=answer.model_called,
            model=answer.model,
            input_tokens=answer.usage.input_tokens,
            output_tokens=answer.usage.output_tokens,
            cost_usd=answer.cost_usd,
            retrieval_s=round(answer.retrieval_s, 4),
            generation_s=round(answer.generation_s, 4),
            excerpts=tuple(
                Excerpt(
                    doc_id=r.chunk.doc_id,
                    char_start=r.chunk.char_start,
                    char_end=r.chunk.char_end,
                    source_text=r.chunk.source_text,
                    score=round(float(r.score), 4),
                    # Excerpts are numbered from 1 in the prompt.
                    cited=index in cited,
                )
                for index, r in enumerate(answer.sources, start=1)
            ),
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SavedAnswer:
        fields = dict(data)
        fields["excerpts"] = tuple(Excerpt(**e) for e in data.get("excerpts", []))
        return cls(**fields)

    def record(self) -> AnswerRecord:
        return AnswerRecord(
            question_id=self.question_id,
            run=self.run,
            text=self.text,
            stop_reason=self.stop_reason,
            model_called=self.model_called,
            excerpts=self.excerpts,
        )


@dataclass
class Collection:
    answers: list[SavedAnswer] = field(default_factory=list)
    aborted: str | None = None

    @property
    def cost_usd(self) -> float:
        return sum(a.cost_usd for a in self.answers)


def select_questions(
    questions: list[GoldenQuestion], excluded: set[str], only: list[str] | None = None
) -> list[GoldenQuestion]:
    """Every question the contamination check did not exclude and that does not repeat
    another, optionally narrowed."""
    selected = [q for q in distinct_questions(questions) if q.id not in excluded]
    if only is None:
        return selected
    duplicates = {q.id: q.duplicate_of for q in questions if q.duplicate_of and q.id in only}
    if duplicates:
        raise ValueError(f"duplicates, not run - ask the original instead: {duplicates}")
    known = {q.id for q in questions}
    unknown = sorted(set(only) - known)
    if unknown:
        raise ValueError(f"unknown question ids: {unknown}")
    blocked = sorted(set(only) & excluded)
    if blocked:
        raise ValueError(f"excluded as contaminated, not run: {blocked}")
    return [q for q in selected if q.id in only]


def collect(
    rag: BaselineRAG,
    questions: list[GoldenQuestion],
    runs: int,
    k: int = DEFAULT_K,
    max_cost: float = DEFAULT_MAX_COST,
    echo: Callable[[str], None] = print,
    journal: Journal | None = None,
) -> Collection:
    """One call per question and run. Answers already in the journal are kept, not bought
    again, and count towards the cap."""
    if runs < 1:
        raise ValueError(f"runs must be positive, got {runs}")
    done = [SavedAnswer.from_dict(e) for e in journal.load()] if journal else []
    have = {(a.question_id, a.run): a for a in done}
    collection = Collection()
    for question in questions:
        for run in range(1, runs + 1):
            if (question.id, run) in have:
                collection.answers.append(have[(question.id, run)])
                continue
            answer = rag.ask(question.question, k=k)
            saved = SavedAnswer.from_answer(question.id, run, answer)
            if journal:
                journal.add(asdict(saved))
            collection.answers.append(saved)

            if not saved.model_called:
                status = "no model call (retrieval empty)"
            else:
                valid = saved.record().valid
                status = f"{saved.stop_reason or '?':<10} out {saved.output_tokens:>5}" + (
                    "" if valid else "   <-- INVALID"
                )
            echo(f"  {question.id} run {run}  {status}  ${saved.cost_usd:.5f}")

            # Checked after the call, so the overshoot is at most one call.
            if collection.cost_usd > max_cost:
                collection.aborted = (
                    f"spend ${collection.cost_usd:.2f} passed the ${max_cost:.2f} cap "
                    f"after {len(collection.answers)} calls"
                )
                echo(f"\n!!! stopping: {collection.aborted}")
                return collection
    return collection


def grade_all(questions: list[GoldenQuestion], answers: list[SavedAnswer]) -> list[Grade]:
    by_id = {q.id: q for q in questions}
    return [grade(by_id[a.question_id], a.record()) for a in answers]


def answers_path(data_path: Path, model: str, pilot: bool = False) -> Path:
    suffix = "-pilot" if pilot else ""
    return data_path / "evals" / f"answers-baseline-{model}{suffix}.json"


def overrides_path(data_path: Path, model: str) -> Path:
    return data_path / "evals" / f"answers-baseline-overrides-{model}.json"


def take_part(
    questions: list[GoldenQuestion], part: str | None, contamination_file: Path
) -> list[GoldenQuestion]:
    """The questions of one part. Each must have been through the knowledge check: an
    unchecked question is not known to be usable, and answering it costs money."""
    if part is None:
        return questions
    chosen = [q for q in questions if is_unseen(q.id)]
    checked = {v["id"] for v in json.loads(contamination_file.read_text("utf-8"))["verdicts"]}
    unchecked = [q.id for q in chosen if q.id not in checked]
    if unchecked:
        raise SystemExit(f"not through the knowledge check yet: {unchecked}")
    return chosen


def load_overrides(path: Path) -> list[dict[str, Any]]:
    """Hand-read decisions for a run, or none. Pilots never use them: an override names
    specific runs of the real baseline."""
    if not path.exists():
        return []
    return list(json.loads(path.read_text(encoding="utf-8"))["overrides"])


def _pct(value: float) -> str:
    return f"{value * 100:5.1f}%"


def format_summary(summary: dict[str, Any]) -> str:
    lines = [
        f"{'category':<15}{'valid':>6}{'correct':>9}{'near':>8}{'wrong':>8}"
        f"{'abstain':>9}{'unsupp.':>9}   wrong by evidence (all/partial/none)"
    ]
    rows = list(summary["by_category"].items()) + [("OVERALL", summary["answerable"])]
    for name, block in rows:
        r = block["rates"]
        w = block["wrong_by_evidence"]
        lines.append(
            f"{name:<15}{block['valid']:>6}{_pct(r.get('correct', 0)):>9}"
            f"{_pct(r.get('near', 0)):>8}{_pct(r.get('wrong', 0)):>8}"
            f"{_pct(r.get('abstained', 0)):>9}{_pct(block['unsupported_rate']):>9}"
            f"   {w['all']}/{w['partial']}/{w['none']}"
        )
    u = summary["unanswerable"]["counts"]
    lines += [
        "",
        f"unanswerable   {summary['unanswerable']['calls']} calls: "
        f"router declined {u['abstained_router']}, model declined {u['abstained_model']}, "
        f"answered {u['answered']}",
        f"unstable       {summary['unstable_questions']}",
        f"hand-read      {summary['overridden']} overridden, {summary['confirmed']} confirmed",
        f"needs review   {summary['needs_review']} calls",
    ]
    if summary["invalid"]:
        lines.append(f"\n!!! {summary['invalid']} INVALID calls - excluded from every rate above")
    return "\n".join(lines)


def format_review(grades: list[Grade], answers: list[SavedAnswer]) -> str:
    """Every call a heuristic could have misjudged, with the answer, for a hand-read."""
    text = {(a.question_id, a.run): a.text for a in answers}
    lines: list[str] = []
    for g in grades:
        if g.needs_review or g.outcome in ("answered", "invalid"):
            reasons = "; ".join(g.review) or g.outcome
            body = " ".join(text[(g.question_id, g.run)].split()) or "(empty)"
            lines.append(f"\n{g.question_id} run {g.run} -> {g.outcome}  [{reasons}]\n  {body}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 2b answer-quality baseline.")
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    parser.add_argument("--model", default=None, help="defaults to GENERATION_MODEL")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--k", type=int, default=DEFAULT_K, help="excerpts per answer")
    parser.add_argument("--max-cost", type=float, default=DEFAULT_MAX_COST, help="USD cap")
    parser.add_argument("--only", default=None, help="comma-separated ids; writes a pilot file")
    parser.add_argument(
        "--part",
        choices=PARTS,
        default=None,
        help="measure one part of the set into its own file; with --only, a pilot whose "
        "answers are kept for the full run",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--regrade", action="store_true", help="re-grade a saved run, no calls")
    parser.add_argument("--quiet", action="store_true", help="skip the hand-read listing")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]

    settings = load_settings()
    model = args.model or settings.generation_model
    contamination_file = results_path(settings.data_path, model)
    if not contamination_file.exists():
        raise SystemExit(f"no contamination check for {model} at {contamination_file}")
    excluded = load_exclusions(contamination_file)

    only = [q.strip() for q in args.only.split(",") if q.strip()] if args.only else None
    questions = select_questions(
        load_questions(settings.data_path / "golden" / "questions.jsonl"), excluded, only
    )
    questions = take_part(questions, args.part, contamination_file)
    pilot = only is not None
    out = args.out or (
        part_path(answers_path(settings.data_path, model), args.part)
        if args.part
        else answers_path(settings.data_path, model, pilot=pilot)
    )
    override_file = overrides_path(settings.data_path, model)
    asked = {q.id for q in questions}
    overrides = [
        entry
        for entry in ([] if pilot else load_overrides(override_file))
        if not args.part or entry["question_id"] in asked
    ]

    if args.regrade:
        saved = json.loads(out.read_text(encoding="utf-8"))
        # The saved file keeps every call it made; grading covers only the questions
        # selected now, so a question later marked as a duplicate drops out of the numbers
        # without its answers being deleted.
        selected = {q.id for q in questions}
        all_answers = [SavedAnswer.from_dict(a) for a in saved["answers"]]
        answers = [a for a in all_answers if a.question_id in selected]
        dropped = sorted({a.question_id for a in all_answers} - selected)
        print(
            f"re-grading {len(answers)} of {len(all_answers)} saved answers from {out.name} "
            f"- no model calls" + (f"; not graded: {dropped}" if dropped else "")
        )
        grades = apply_overrides(grade_all(questions, answers), overrides)
        saved["not_graded"] = dropped
        saved["overrides_file"] = override_file.name if overrides else None
        saved["summary"] = summarize(grades)
        saved["grades"] = [asdict(g) for g in grades]
        out.write_text(json.dumps(saved, indent=2), encoding="utf-8")
        print(format_summary(saved["summary"]))
        if not args.quiet:
            print(format_review(grades, answers))
        return 1 if saved["summary"]["invalid"] or saved.get("aborted") else 0

    journal = Journal(out) if args.part or not pilot else None
    if journal:
        refuse_overwrite(out)

    from llm_reliability.llm.anthropic_client import AnthropicClient
    from llm_reliability.rag.embeddings import LocalEmbedder
    from llm_reliability.rag.retrieval import Retriever
    from llm_reliability.rag.routing import load_filings
    from llm_reliability.rag.stack import StackConfig, build_retriever
    from llm_reliability.rag.store import ChunkStore

    store = ChunkStore(settings.chroma_path)
    if store.count() == 0:
        raise SystemExit("The vector store is empty. Run: python -m llm_reliability.rag.ingest")
    stack = StackConfig()
    rag = BaselineRAG(
        retriever=build_retriever(
            Retriever(LocalEmbedder(), store),
            load_filings(settings.corpus_path / "manifest.json"),
            stack,
        ),
        client=AnthropicClient(settings.require_api_key()),
        model=model,
        max_tokens=args.max_tokens,
    )

    print(
        f"asking {len(questions)} questions x {args.runs} runs of {model}, k={args.k}, "
        f"max_tokens {args.max_tokens}, cap ${args.max_cost:.2f}\n"
    )
    collection = collect(rag, questions, args.runs, args.k, args.max_cost, journal=journal)
    grades = apply_overrides(grade_all(questions, collection.answers), overrides)
    summary = summarize(grades)

    calls = len(collection.answers)
    model_calls = sum(1 for a in collection.answers if a.model_called)
    cost = {
        "total_usd": round(collection.cost_usd, 6),
        "per_model_call_usd": round(collection.cost_usd / model_calls, 6) if model_calls else 0.0,
        "mean_output_tokens": round(
            sum(a.output_tokens for a in collection.answers) / model_calls, 1
        )
        if model_calls
        else 0.0,
        "mean_latency_s": round(
            sum(a.retrieval_s + a.generation_s for a in collection.answers) / calls, 3
        )
        if calls
        else 0.0,
    }

    print("\n" + "=" * 78)
    print(format_summary(summary))
    print(
        f"cost           ${cost['total_usd']:.4f} over {model_calls} model calls "
        f"(${cost['per_model_call_usd']:.5f} each), mean latency {cost['mean_latency_s']}s"
    )
    if not args.quiet:
        print(format_review(grades, collection.answers))

    if args.part and (pilot or collection.aborted):
        print(f"\nanswers kept in {journal.path.name}; run again without --only to continue")
        return 1 if summary["invalid"] or collection.aborted else 0

    from llm_reliability.evals.staleness import record_fingerprint

    body: dict[str, Any] = {
        "model": model,
        "date": str(date.today()),
        "runs": args.runs,
        "k": args.k,
        "max_tokens": args.max_tokens,
        "stack": stack.as_dict(),
        "system_prompt": SYSTEM_PROMPT,
        "tolerance": {"exact": EXACT_TOLERANCE, "rough": ROUGH_TOLERANCE},
        "contamination_file": contamination_file.name,
        "overrides_file": override_file.name if overrides else None,
        "excluded_ids": sorted(excluded),
        "question_ids": [q.id for q in questions],
        "aborted": collection.aborted,
        "cost": cost,
        "summary": summary,
        "grades": [asdict(g) for g in grades],
        "answers": [asdict(a) for a in collection.answers],
    }
    # What the model saw, for the CI gate's staleness check (evals/staleness.py).
    body["fingerprint"] = record_fingerprint(
        "answers-baseline",
        settings,
        body,
        used={"answer.model": model, "answer.max_tokens": args.max_tokens, "retrieval.k": args.k},
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(body, indent=2), encoding="utf-8")
    if journal:
        journal.discard()
    print(f"\nwrote {out}")
    return 1 if summary["invalid"] or collection.aborted else 0


if __name__ == "__main__":
    sys.exit(main())
