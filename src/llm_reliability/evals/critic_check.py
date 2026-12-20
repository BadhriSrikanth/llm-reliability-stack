"""Does the critic agree with what is already known about the baseline's answers?

    python -m llm_reliability.evals.critic_check --limit 2 --max-cost 0.05   # pilot
    python -m llm_reliability.evals.critic_check --max-cost 0.50

A critic nobody has checked is decoration. The baseline already says, for every
answer, whether its evidence held every figure the question needs: `text_coverage`
searched the excerpt text. So the critic's model tier can be scored before it is
trusted to trigger a single retry:

* **caught** - flagged an answer whose evidence was missing a figure (the substitutes)
* **false alarm** - flagged an answer whose evidence was complete. The expensive
  mistake: in the loop it triggers a retry that can turn a right answer into a
  decline or a wrong one.

Only answers that did not decline are checked. A decline triggers the rule tier, which
needs no model and no check. Each answer is judged against the exact text the
answering model saw, provenance header included, recovered from the store by chunk id.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import date
from typing import Any

from llm_reliability.evals.answer_grading import Excerpt, text_coverage
from llm_reliability.evals.paid import PARTS, Journal, part_path, refuse_overwrite
from llm_reliability.evaluator import Evaluator, Policy, Verdict

DEFAULT_MAX_COST = 0.50


@dataclass(frozen=True)
class Check:
    question_id: str
    run: int
    category: str
    outcome: str
    evidence_complete: bool
    verdict: Verdict

    @property
    def label(self) -> str:
        if not self.verdict.valid:
            return "invalid"
        flagged = self.verdict.sufficient is False
        if flagged:
            return "false_alarm" if self.evidence_complete else "caught"
        return "passed" if self.evidence_complete else "missed"


def summarize(checks: list[Check]) -> dict[str, Any]:
    labels = Counter(c.label for c in checks)
    incomplete = labels["caught"] + labels["missed"]
    complete = labels["false_alarm"] + labels["passed"]
    return {
        "checked": len(checks),
        "labels": {
            k: labels.get(k, 0) for k in ("caught", "missed", "false_alarm", "passed", "invalid")
        },
        "catch_rate": round(labels["caught"] / incomplete, 4) if incomplete else None,
        "false_alarm_rate": round(labels["false_alarm"] / complete, 4) if complete else None,
        "false_alarms": sorted(
            f"{c.question_id}#{c.run}" for c in checks if c.label == "false_alarm"
        ),
        "missed": sorted(f"{c.question_id}#{c.run}" for c in checks if c.label == "missed"),
        "cost_usd": round(sum(c.verdict.cost_usd for c in checks), 6),
    }


def main(argv: list[str] | None = None) -> int:
    from llm_reliability.config import load_settings
    from llm_reliability.evals.golden import distinct_questions, load_questions
    from llm_reliability.evals.run_loop_eval import verdict_from_dict
    from llm_reliability.llm.anthropic_client import AnthropicClient
    from llm_reliability.rag.documents import make_chunk_id
    from llm_reliability.rag.store import ChunkStore

    parser = argparse.ArgumentParser(description="Score the critic against known answers.")
    parser.add_argument("--max-cost", type=float, default=DEFAULT_MAX_COST, help="USD cap")
    parser.add_argument("--limit", type=int, default=None, help="check only the first N (pilot)")
    parser.add_argument(
        "--part", choices=PARTS, default=None, help="check one part's answers, into its own file"
    )
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]

    settings = load_settings()
    evals = settings.data_path / "evals"
    baseline_file = part_path(
        evals / f"answers-baseline-{settings.generation_model}.json", args.part
    )
    baseline = json.loads(baseline_file.read_text("utf-8"))
    pilot = "-pilot" if args.limit and not args.part else ""
    out = part_path(evals / f"critic-check-{settings.critic_model}{pilot}.json", args.part)
    journal = None if pilot else Journal(out)
    if journal:
        refuse_overwrite(out)
    have = {
        (e["question_id"], e["run"]): verdict_from_dict(e["verdict"])
        for e in (journal.load() if journal else [])
    }
    questions = {
        q.id: q
        for q in distinct_questions(
            load_questions(settings.data_path / "golden" / "questions.jsonl")
        )
    }
    answers = {(a["question_id"], a["run"]): a for a in baseline["answers"]}
    store = ChunkStore(settings.chroma_path)

    # Answers that did not decline: what the model tier exists to judge. A wrong answer
    # and a right one are both here, which is the point.
    cases = [
        g
        for g in baseline["grades"]
        if g["outcome"] in ("correct", "near", "wrong") and g["question_id"] in questions
    ]
    if args.limit:
        # Spread a pilot across both kinds, so it exercises a catch and a pass.
        wrong = [g for g in cases if g["outcome"] == "wrong"]
        right = [g for g in cases if g["outcome"] != "wrong"]
        cases = (wrong[: (args.limit + 1) // 2] + right)[: args.limit]

    evaluator = Evaluator(AnthropicClient(settings.require_api_key()), settings.critic_model)
    print(f"checking {len(cases)} answers with {settings.critic_model}, cap ${args.max_cost:.2f}\n")

    checks: list[Check] = []
    spent = 0.0
    for g in cases:
        question, answer = questions[g["question_id"]], answers[(g["question_id"], g["run"])]
        excerpts = tuple(Excerpt(**e) for e in answer["excerpts"])
        ids = [make_chunk_id(e.doc_id, e.source_text, e.char_start) for e in excerpts]
        stored = store.get(ids)
        if len(stored) != len(ids):
            raise SystemExit(f"{g['question_id']} run {g['run']}: excerpts missing from the store")

        verdict = have.get((g["question_id"], g["run"]))
        if verdict is None:
            verdict = evaluator.evaluate(
                answer["text"],
                [stored[i].text for i in ids],
                Policy.SUFFICIENCY,
                question=question.question,
            )
            if journal:
                journal.add(
                    {
                        "question_id": g["question_id"],
                        "run": g["run"],
                        "verdict": asdict(verdict),
                    }
                )
        check = Check(
            question_id=g["question_id"],
            run=g["run"],
            category=g["category"],
            outcome=g["outcome"],
            evidence_complete=all(text_coverage(question, excerpts)),
            verdict=verdict,
        )
        checks.append(check)
        spent += verdict.cost_usd
        print(
            f"  {check.question_id} run {check.run} {check.outcome:<8} "
            f"evidence {'complete' if check.evidence_complete else 'MISSING ':<8} -> "
            f"{check.label:<11} ${verdict.cost_usd:.5f}  {verdict.missing[:70]}",
            flush=True,
        )
        if spent > args.max_cost:
            print(f"\n!!! stopping: ${spent:.2f} passed the ${args.max_cost:.2f} cap")
            break
    unfinished = len(checks) < len(cases)

    summary = summarize(checks)
    print("\n" + "=" * 70)
    print(json.dumps(summary, indent=2))

    if args.part and (args.limit or unfinished):
        print(f"\nverdicts kept in {journal.path.name}; run again without --limit to continue")
        return 1 if summary["labels"]["invalid"] or unfinished else 0

    from llm_reliability.evals.staleness import record_fingerprint

    body: dict[str, Any] = {
        "date": str(date.today()),
        "critic_model": settings.critic_model,
        "baseline": baseline_file.name,
        "summary": summary,
        "checks": json.loads(
            json.dumps([asdict(c) | {"label": c.label} for c in checks], default=str)
        ),
    }
    # What the critic saw, for the CI gate's staleness check (evals/staleness.py).
    body["fingerprint"] = record_fingerprint("critic-check", settings, body)
    out.write_text(json.dumps(body, indent=2, default=str), encoding="utf-8")
    if journal:
        journal.discard()
    print(f"\nwrote {out}")
    return 1 if summary["labels"]["invalid"] else 0


if __name__ == "__main__":
    sys.exit(main())
