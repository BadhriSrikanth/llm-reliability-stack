"""Phase 3: run the critic loop over the baseline's own answers, and grade it paired.

    python -m llm_reliability.evals.run_loop_eval --only q019,q051,q010 --max-cost 0.20
    python -m llm_reliability.evals.run_loop_eval --max-cost 1.75
    python -m llm_reliability.evals.run_loop_eval --regrade          # no calls

Re-uses what is already paid for (decisions.md #30, #32). Each call enters the graph
with the baseline's saved first answer and, where the critic check judged it, that
verdict - so the graph only routes, and money is spent only on retries. Declines and
router abstentions get the critic's rule tier, which is free. A non-declined answer
with no saved verdict would need a paid critic call the plan never priced, so it stops
the run rather than spending quietly.

The comparison is **paired**: the same first answers with and without the critic, call
by call. Run-to-run noise cannot pose as improvement, and every flip is visible in both
directions - a right answer the retry turned wrong counts against the critic as much
as a wrong one it fixed counts for it.

Hand-read overrides from the baseline carry over **only to calls whose answer did not
change**. A retried answer is a new answer: an override saying "confirmed decline" must
not be laid over a retry that now answers correctly. Retried answers that a heuristic
flags get their own reads, in a separate overrides file.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from llm_reliability.evals.answer_grading import (
    ANSWERABLE_OUTCOMES,
    UNANSWERABLE_OUTCOMES,
    Excerpt,
    Grade,
    apply_overrides,
    summarize,
)
from llm_reliability.evals.paid import PARTS, Journal, part_path, refuse_overwrite
from llm_reliability.evals.run_answer_eval import (
    SavedAnswer,
    format_review,
    format_summary,
    grade_all,
)
from llm_reliability.evaluator import Policy, Verdict
from llm_reliability.llm.base import Usage
from llm_reliability.rag.documents import Chunk, make_chunk_id
from llm_reliability.rag.loop import CriticLoop
from llm_reliability.rag.pipeline import Answer
from llm_reliability.rag.prompts import ABSTAIN_PHRASE
from llm_reliability.rag.store import SearchResult

DEFAULT_MAX_COST = 1.75
GOOD = {"correct", "abstained_router", "abstained_model"}


@dataclass(frozen=True)
class LoopRecord:
    """One call's trip through the loop, as written to the results file."""

    question_id: str
    run: int
    path: str
    critic_tier: str
    critic_reused: bool
    critic_missing: str
    strategy: str | None
    queries: list[str]
    new_excerpts: list[str]
    final: SavedAnswer
    added_cost_usd: float = 0.0
    added_latency_s: float = 0.0

    @property
    def changed(self) -> bool:
        return self.path == "retried"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LoopRecord:
        fields = dict(data)
        fields["final"] = SavedAnswer.from_dict(data["final"])
        return cls(**fields)


@dataclass
class LoopCollection:
    records: list[LoopRecord] = field(default_factory=list)
    aborted: str | None = None

    @property
    def cost_usd(self) -> float:
        return sum(r.added_cost_usd for r in self.records)


# --- rebuilding saved state ----------------------------------------------------------


def excerpt_ids(excerpts: tuple[Excerpt, ...]) -> list[str]:
    """Chunk ids rebuilt from what a results file saves: document, text, offset."""
    return [make_chunk_id(e.doc_id, e.source_text, e.char_start) for e in excerpts]


def answer_from_saved(question: str, saved: SavedAnswer, chunks: dict[str, Chunk]) -> Answer:
    """The baseline's first answer, rebuilt with the exact excerpts it was given - the
    stored chunks carry the provenance header the answering model saw."""
    ids = excerpt_ids(saved.excerpts)
    missing = [i for i in ids if i not in chunks]
    if missing:
        raise ValueError(f"{saved.question_id} run {saved.run}: {len(missing)} excerpts not stored")
    return Answer(
        question=question,
        text=saved.text,
        sources=[
            SearchResult(chunk=chunks[i], score=e.score, rank=rank)
            for rank, (i, e) in enumerate(zip(ids, saved.excerpts, strict=True))
        ],
        usage=Usage(input_tokens=saved.input_tokens, output_tokens=saved.output_tokens),
        cost_usd=saved.cost_usd,
        retrieval_s=saved.retrieval_s,
        generation_s=saved.generation_s,
        model=saved.model,
        stop_reason=saved.stop_reason,
        model_called=saved.model_called,
    )


def verdict_from_dict(data: dict[str, Any]) -> Verdict:
    return Verdict(
        policy=Policy(data["policy"]),
        tier=data["tier"],
        sufficient=data.get("sufficient"),
        missing=data.get("missing", ""),
        grounded=data.get("grounded"),
        unsupported=data.get("unsupported", ""),
        valid=data["valid"],
        model=data.get("model", ""),
        input_tokens=data.get("input_tokens", 0),
        output_tokens=data.get("output_tokens", 0),
        cost_usd=data.get("cost_usd", 0.0),
        raw=data.get("raw", ""),
    )


def needs_paid_critic(saved: SavedAnswer, verdict: Verdict | None) -> bool:
    """A first answer the free rule tier cannot judge, with no verdict already paid for."""
    return verdict is None and ABSTAIN_PHRASE.lower() not in saved.text.lower()


# --- running -------------------------------------------------------------------------


def run_loop(
    loop: CriticLoop,
    cases: list[tuple[str, SavedAnswer, Answer, Verdict | None]],
    max_cost: float = DEFAULT_MAX_COST,
    echo: Callable[[str], None] = print,
    journal: Journal | None = None,
) -> LoopCollection:
    """Each case is (question, saved first answer, rebuilt first answer, saved verdict).
    Records already in the journal are kept, not bought again, and count towards the cap."""
    done = [LoopRecord.from_dict(e) for e in journal.load()] if journal else []
    have = {(r.question_id, r.run): r for r in done}
    collection = LoopCollection()
    for question, saved, first, verdict in cases:
        if (saved.question_id, saved.run) in have:
            collection.records.append(have[(saved.question_id, saved.run)])
            continue
        if needs_paid_critic(saved, verdict):
            raise ValueError(
                f"{saved.question_id} run {saved.run}: no saved verdict and not a decline - "
                "the critic would make an unpriced call"
            )
        result = loop.run_from(question, first, verdict)
        retried = result.path == "retried"
        final = SavedAnswer.from_answer(saved.question_id, saved.run, result.final)
        record = LoopRecord(
            question_id=saved.question_id,
            run=saved.run,
            path=result.path,
            critic_tier=result.verdict.tier,
            critic_reused=verdict is not None,
            critic_missing=result.verdict.missing[:300],
            strategy=result.plan.strategy if result.plan else None,
            queries=list(result.plan.queries) if result.plan else [],
            new_excerpts=[f"{r.chunk.doc_id}:{r.chunk.char_start}" for r in result.new_sources],
            final=final,
            added_cost_usd=final.cost_usd if retried else 0.0,
            added_latency_s=round(final.retrieval_s + final.generation_s, 4) if retried else 0.0,
        )
        if journal:
            journal.add(asdict(record))
        collection.records.append(record)
        echo(
            f"  {record.question_id} run {record.run}  {record.path:<20} "
            f"{record.strategy or '':<9} ${record.added_cost_usd:.5f}"
        )
        if collection.cost_usd > max_cost:
            collection.aborted = (
                f"spend ${collection.cost_usd:.2f} passed the ${max_cost:.2f} cap "
                f"after {len(collection.records)} calls"
            )
            echo(f"\n!!! stopping: {collection.aborted}")
            break
    return collection


# --- grading -------------------------------------------------------------------------


def for_questions(overrides: list[dict[str, Any]], selected: set[str]) -> list[dict[str, Any]]:
    """Overrides for the questions being graded; a pilot grades only a few."""
    return [entry for entry in overrides if entry["question_id"] in selected]


def carried_overrides(
    overrides: list[dict[str, Any]], changed: set[tuple[str, int]]
) -> list[dict[str, Any]]:
    """Baseline hand-reads, kept only for runs whose answer the loop left alone."""
    kept = []
    for entry in overrides:
        runs = [r for r in entry.get("runs", []) if (entry["question_id"], r) not in changed]
        if runs:
            kept.append(entry | {"runs": runs})
    return kept


def check_loop_overrides(overrides: list[dict[str, Any]], changed: set[tuple[str, int]]) -> None:
    """Loop overrides are reads of *new* answers; one aimed at an unchanged run is a
    mistake, since the baseline's read already covers it."""
    for entry in overrides:
        for run in entry.get("runs", []):
            if (entry["question_id"], run) not in changed:
                raise ValueError(
                    f"loop override for {entry['question_id']} run {run}, which was not retried"
                )


def paired(before: dict[tuple[str, int], str], after: list[Grade]) -> dict[str, Any]:
    """Every call's outcome before and after the loop, and the flips between them."""
    flips = Counter(
        (before[(g.question_id, g.run)], g.outcome)
        for g in after
        if (g.question_id, g.run) in before
    )
    improved = sorted(
        f"{g.question_id}#{g.run}"
        for g in after
        if before.get((g.question_id, g.run)) not in GOOD and g.outcome in GOOD
    )
    regressed = sorted(
        f"{g.question_id}#{g.run}"
        for g in after
        if before.get((g.question_id, g.run)) in GOOD and g.outcome not in GOOD
    )
    return {
        "flips": {f"{b} -> {a}": n for (b, a), n in sorted(flips.items()) if b != a},
        "unchanged": sum(n for (b, a), n in flips.items() if b == a),
        "improved": improved,
        "regressed": regressed,
        "unanswerable_answered": sorted(
            f"{g.question_id}#{g.run}" for g in after if g.outcome == "answered"
        ),
    }


def grade_loop(
    questions: list[Any],
    records: list[LoopRecord],
    baseline_overrides: list[dict[str, Any]],
    loop_overrides: list[dict[str, Any]],
) -> list[Grade]:
    changed = {(r.question_id, r.run) for r in records if r.changed}
    check_loop_overrides(loop_overrides, changed)
    graded = grade_all(questions, [r.final for r in records])
    return apply_overrides(graded, carried_overrides(baseline_overrides, changed) + loop_overrides)


def loop_path(data_path: Path, model: str, pilot: bool = False) -> Path:
    return data_path / "evals" / f"answers-loop-{model}{'-pilot' if pilot else ''}.json"


def loop_overrides_path(data_path: Path, model: str) -> Path:
    return data_path / "evals" / f"answers-loop-overrides-{model}.json"


def _report(summary: dict[str, Any], before: dict[str, Any], comparison: dict[str, Any]) -> str:
    b, a = before["answerable"], summary["answerable"]
    lines = ["", f"{'':<20}{'before':>9}{'after':>9}"]
    for outcome in ANSWERABLE_OUTCOMES:
        was, now = b["rates"].get(outcome, 0) * 100, a["rates"].get(outcome, 0) * 100
        lines.append(f"{outcome:<20}{was:8.1f}%{now:8.1f}%")
    lines.append(
        f"{'unsupported':<20}{b['unsupported_rate'] * 100:8.1f}%{a['unsupported_rate'] * 100:8.1f}%"
    )
    bu, au = before["unanswerable"]["counts"], summary["unanswerable"]["counts"]
    for outcome in UNANSWERABLE_OUTCOMES:
        lines.append(f"{outcome:<20}{bu.get(outcome, 0):>9}{au.get(outcome, 0):>9}")
    lines += [
        "",
        f"improved   {len(comparison['improved'])}  {comparison['improved']}",
        f"regressed  {len(comparison['regressed'])}  {comparison['regressed']}",
        f"flips      {comparison['flips']}",
        f"unanswerable answered: {comparison['unanswerable_answered'] or 'none'}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    from llm_reliability.config import load_settings
    from llm_reliability.evals.contamination import load_exclusions, results_path
    from llm_reliability.evals.golden import load_questions
    from llm_reliability.evals.run_answer_eval import (
        DEFAULT_MAX_TOKENS,
        answers_path,
        load_overrides,
        overrides_path,
        select_questions,
        take_part,
    )
    from llm_reliability.evaluator import Evaluator
    from llm_reliability.rag.store import ChunkStore

    parser = argparse.ArgumentParser(description="Phase 3: the critic loop, graded paired.")
    parser.add_argument("--max-cost", type=float, default=DEFAULT_MAX_COST, help="USD cap")
    parser.add_argument("--only", default=None, help="comma-separated ids; writes a pilot file")
    parser.add_argument("--regrade", action="store_true", help="re-grade a saved loop run")
    parser.add_argument(
        "--part",
        choices=PARTS,
        default=None,
        help="run one part of the set into its own file; with --only, a pilot whose records "
        "are kept for the full run",
    )
    parser.add_argument("--quiet", action="store_true", help="skip the hand-read listing")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]

    settings = load_settings()
    model = settings.generation_model
    evals = settings.data_path / "evals"
    excluded = load_exclusions(results_path(settings.data_path, model))
    only = [q.strip() for q in args.only.split(",") if q.strip()] if args.only else None
    questions = select_questions(
        load_questions(settings.data_path / "golden" / "questions.jsonl"), excluded, only
    )
    questions = take_part(questions, args.part, results_path(settings.data_path, model))
    selected = {q.id for q in questions}
    pilot = only is not None
    out = (
        part_path(loop_path(settings.data_path, model), args.part)
        if args.part
        else loop_path(settings.data_path, model, pilot)
    )
    journal = Journal(out) if not args.regrade and (args.part or not pilot) else None
    if journal:
        refuse_overwrite(out)

    baseline_file = part_path(answers_path(settings.data_path, model), args.part)
    baseline = json.loads(baseline_file.read_text("utf-8"))
    baseline_answers = [
        SavedAnswer.from_dict(a) for a in baseline["answers"] if a["question_id"] in selected
    ]
    baseline_overrides = for_questions(
        load_overrides(overrides_path(settings.data_path, model)), selected
    )
    loop_override_file = loop_overrides_path(settings.data_path, model)
    loop_overrides = [] if pilot else load_overrides(loop_override_file)
    if args.part:
        loop_overrides = for_questions(loop_overrides, selected)
    critic_file = part_path(evals / f"critic-check-{settings.critic_model}.json", args.part)
    check = json.loads(critic_file.read_text("utf-8"))

    # "Before" is re-graded here by the same code as "after", never read from the
    # baseline file's saved grades, so the two sides cannot drift apart.
    before_grades = apply_overrides(grade_all(questions, baseline_answers), baseline_overrides)
    before = {(g.question_id, g.run): g.outcome for g in before_grades}

    if args.regrade:
        saved = json.loads(out.read_text("utf-8"))
        collection = LoopCollection(
            [LoopRecord.from_dict(r) for r in saved["records"]], saved.get("aborted")
        )
        print(f"re-grading {len(collection.records)} loop records from {out.name} - no model calls")
    else:
        from llm_reliability.llm.anthropic_client import AnthropicClient
        from llm_reliability.rag.embeddings import LocalEmbedder
        from llm_reliability.rag.pipeline import BaselineRAG
        from llm_reliability.rag.retrieval import Retriever
        from llm_reliability.rag.routing import load_filings
        from llm_reliability.rag.stack import StackConfig, build_retriever

        verdicts = {
            (c["question_id"], c["run"]): verdict_from_dict(c["verdict"]) for c in check["checks"]
        }
        store = ChunkStore(settings.chroma_path)
        client = AnthropicClient(settings.require_api_key())
        rag = BaselineRAG(
            retriever=build_retriever(
                Retriever(LocalEmbedder(), store),
                load_filings(settings.corpus_path / "manifest.json"),
                StackConfig(),
            ),
            client=client,
            model=model,
            max_tokens=DEFAULT_MAX_TOKENS,
        )
        loop = CriticLoop(rag, Evaluator(client, settings.critic_model))

        by_id = {q.id: q for q in questions}
        cases = []
        for saved in baseline_answers:
            question = by_id[saved.question_id].question
            chunks = store.get(excerpt_ids(saved.excerpts))
            first = answer_from_saved(question, saved, chunks)
            cases.append((question, saved, first, verdicts.get((saved.question_id, saved.run))))

        print(f"{len(cases)} calls through the loop, cap ${args.max_cost:.2f}\n")
        collection = run_loop(loop, cases, args.max_cost, journal=journal)

    grades = grade_loop(questions, collection.records, baseline_overrides, loop_overrides)
    summary = summarize(grades)
    before_summary = summarize(before_grades)
    comparison = paired(before, grades)
    paths = Counter(r.path for r in collection.records)
    retried = [r for r in collection.records if r.changed]
    cost = {
        "retries_usd": round(collection.cost_usd, 6),
        "critic_reused_usd": round(
            sum(c["verdict"]["cost_usd"] for c in check["checks"] if c["question_id"] in selected),
            6,
        ),
        "per_retry_usd": round(collection.cost_usd / len(retried), 6) if retried else 0.0,
        "mean_added_latency_s": round(sum(r.added_latency_s for r in retried) / len(retried), 3)
        if retried
        else 0.0,
    }

    print("\n" + "=" * 78)
    print(format_summary(summary))
    print(_report(summary, before_summary, comparison))
    print(f"\npaths      {dict(paths)}")
    print(
        f"cost       ${cost['retries_usd']:.4f} on {len(retried)} retries "
        f"(${cost['per_retry_usd']:.5f} each); critic re-used, ${cost['critic_reused_usd']:.4f} "
        f"already paid; mean added latency per retry {cost['mean_added_latency_s']}s"
    )
    if not args.quiet:
        print(format_review(grades, [r.final for r in collection.records]))

    if journal and args.part and (pilot or collection.aborted):
        print(f"\nrecords kept in {journal.path.name}; run again without --only to continue")
        return 1 if summary["invalid"] or collection.aborted else 0

    from llm_reliability.evals.staleness import carried, record_fingerprint

    body: dict[str, Any] = {
        "model": model,
        "critic_model": settings.critic_model,
        # A re-grade is not a run: the date stays the run's.
        "date": saved["date"] if args.regrade else str(date.today()),
        "baseline": baseline_file.name,
        **({"part": args.part} if args.part else {}),
        "overrides_files": [overrides_path(settings.data_path, model).name]
        + ([loop_override_file.name] if loop_overrides else []),
        "aborted": collection.aborted,
        "paths": dict(paths),
        "cost": cost,
        "summary": summary,
        "before": before_summary,
        "paired": comparison,
        "grades": [asdict(g) for g in grades],
        "records": [asdict(r) for r in collection.records],
    }
    if args.regrade and "merged_from" in saved:
        body["merged_from"] = saved["merged_from"]
    # What the models saw, for the CI gate's staleness check (evals/staleness.py). A
    # re-grade called no model, so it keeps the fingerprint of the run it re-grades.
    recorded = (
        carried([saved.get("fingerprint")])
        if args.regrade
        else record_fingerprint("answers-loop", settings, body)
    )
    if recorded is not None:
        body["fingerprint"] = recorded
    out.write_text(json.dumps(body, indent=2), encoding="utf-8")
    if journal:
        journal.discard()
    print(f"\nwrote {out}")
    return 1 if summary["invalid"] or collection.aborted else 0


if __name__ == "__main__":
    sys.exit(main())
