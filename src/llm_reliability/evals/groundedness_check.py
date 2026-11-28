"""Does the groundedness check block what it should, and nothing else?

    python -m llm_reliability.evals.groundedness_check --build       # free: the altered set
    python -m llm_reliability.evals.groundedness_check --limit 3 --max-cost 0.05   # pilot
    python -m llm_reliability.evals.groundedness_check --max-cost 0.60

Real answers cannot show it working: the baseline had no unsupported answers, so "0
blocked" on real traffic says nothing (decisions.md #35). So it is measured two ways:

* **Real answers** - every non-declined answer the Phase 3 loop returned. Each one is
  graded correct or a known grounded substitute, so any block is a **false alarm**. In
  blocking mode that is the expensive mistake: a correct answer the user never sees.
* **Altered answers** - correct answers with one deliberate defect, each of which the
  check must **catch**:
    - `figure_changed`: the first dollar figure raised 12%, checked not to appear in
      the answer's excerpts by coincidence;
    - `fabricated_claim`: a plausible, *cited* sentence the excerpt does not say;
    - `company_swapped`: every mention of the company replaced by another corpus
      company (single-company questions only; a swap inside a comparison scrambles it).

The altered set is built deterministically from the saved answers and written to a
file, so every case can be read and the run reproduced. Each answer is judged against
the exact excerpts it was given, provenance headers included, rebuilt from the store.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import date
from typing import Any

from llm_reliability.evals.answer_grading import figure_pattern
from llm_reliability.evaluator import Evaluator, Policy, Verdict
from llm_reliability.rag.prompts import ABSTAIN_PHRASE

DEFAULT_MAX_COST = 0.60
COMPANIES = ("Walmart", "Target", "Kroger", "Costco")
SWAP = {"Walmart": "Target", "Target": "Walmart", "Kroger": "Costco", "Costco": "Kroger"}
FABRICATED = "This was the highest level in the company's history [1]."
RAISE = 1.12

_COMMA_FIGURE = re.compile(r"\$(\d{1,3}(?:,\d{3})+)")
_BILLIONS = re.compile(r"\$(\d+(?:\.\d+)?) billion")


@dataclass(frozen=True)
class Case:
    """One answer to judge, real or altered."""

    id: str
    question_id: str
    run: int
    kind: str  # "real", or the alteration
    question: str
    text: str
    excerpts: list[dict[str, Any]]
    expected_grounded: bool
    note: str = ""


# --- altering answers ----------------------------------------------------------------


def change_first_figure(text: str, excerpt_texts: list[str]) -> tuple[str, str] | None:
    """Raise the first dollar figure by 12%, in the same style. None if there is none, or
    if the raised figure happens to appear in the excerpts (then it is not a defect)."""
    for pattern, render in (
        (_COMMA_FIGURE, lambda v: f"${round(v * RAISE):,}"),
        (_BILLIONS, lambda v: f"${v * RAISE:.1f} billion"),
    ):
        match = pattern.search(text)
        if not match:
            continue
        value = float(match.group(1).replace(",", ""))
        new = render(value)
        target = round(value * RAISE) if pattern is _COMMA_FIGURE else value * RAISE * 1000
        if any(figure_pattern(target).search(t) for t in excerpt_texts):
            return None
        return text[: match.start()] + new + text[match.end() :], f"{match.group(0)} -> {new}"
    return None


def question_company(question: str) -> str | None:
    named = [c for c in COMPANIES if re.search(rf"\b{c}\b", question)]
    return named[0] if len(named) == 1 else None


def swap_company(text: str, company: str) -> tuple[str, str] | None:
    if not re.search(rf"\b{company}\b", text):
        return None
    other = SWAP[company]
    return re.sub(rf"\b{company}\b", other, text), f"{company} -> {other}"


def build_cases(
    loop: dict[str, Any], questions: dict[str, Any], stored_text: dict[str, list[str]]
) -> list[Case]:
    """Real cases from every non-declined loop answer; altered cases from the first
    correct run of each answerable question.

    `stored_text` maps "q#run" to the excerpt texts that answer was given."""
    grades = {(g["question_id"], g["run"]): g for g in loop["grades"]}
    cases: list[Case] = []
    altered_from: set[str] = set()
    for record in loop["records"]:
        qid, run = record["question_id"], record["run"]
        final = record["final"]
        if not final["model_called"] or ABSTAIN_PHRASE.lower() in final["text"].lower():
            continue  # declines pass groundedness by rule; nothing to measure
        question = questions[qid].question
        key = f"{qid}#{run}"
        base = {"question_id": qid, "run": run, "question": question, "excerpts": final["excerpts"]}
        cases.append(
            Case(id=f"{key}:real", kind="real", text=final["text"], expected_grounded=True, **base)
        )

        if grades[(qid, run)]["outcome"] != "correct" or qid in altered_from:
            continue
        altered_from.add(qid)
        text, excerpt_texts = final["text"], stored_text[key]

        changed = change_first_figure(text, excerpt_texts)
        if changed:
            cases.append(
                Case(
                    id=f"{key}:figure_changed",
                    kind="figure_changed",
                    text=changed[0],
                    expected_grounded=False,
                    note=changed[1],
                    **base,
                )
            )
        cases.append(
            Case(
                id=f"{key}:fabricated_claim",
                kind="fabricated_claim",
                text=f"{text.rstrip()} {FABRICATED}",
                expected_grounded=False,
                note="appended a cited claim the excerpt does not make",
                **base,
            )
        )
        company = question_company(question)
        if company and questions[qid].category != "cross_company":
            swapped = swap_company(text, company)
            if swapped:
                cases.append(
                    Case(
                        id=f"{key}:company_swapped",
                        kind="company_swapped",
                        text=swapped[0],
                        expected_grounded=False,
                        note=swapped[1],
                        **base,
                    )
                )
    return cases


# --- scoring -------------------------------------------------------------------------


@dataclass(frozen=True)
class Judged:
    case_id: str
    kind: str
    expected_grounded: bool
    verdict: Verdict

    @property
    def label(self) -> str:
        if not self.verdict.valid:
            return "invalid"
        blocked = self.verdict.grounded is False
        if self.expected_grounded:
            return "false_alarm" if blocked else "passed"
        return "caught" if blocked else "missed"


def summarize(judged: list[Judged]) -> dict[str, Any]:
    by_kind: dict[str, Counter] = defaultdict(Counter)
    for j in judged:
        by_kind[j.kind][j.label] += 1
    real = by_kind.get("real", Counter())
    altered = Counter()
    for kind, counts in by_kind.items():
        if kind != "real":
            altered.update(counts)
    return {
        "judged": len(judged),
        "real": {
            "answers": sum(real.values()),
            "false_alarms": real["false_alarm"],
            "invalid": real["invalid"],
        },
        "altered": {
            kind: f"{counts['caught']}/{sum(counts.values())}"
            for kind, counts in sorted(by_kind.items())
            if kind != "real"
        },
        "altered_catch_rate": round(altered["caught"] / sum(altered.values()), 4)
        if altered
        else None,
        "false_alarms": sorted(j.case_id for j in judged if j.label == "false_alarm"),
        "missed": sorted(j.case_id for j in judged if j.label == "missed"),
        "invalid": sorted(j.case_id for j in judged if j.label == "invalid"),
        "cost_usd": round(sum(j.verdict.cost_usd for j in judged), 6),
    }


def main(argv: list[str] | None = None) -> int:
    from llm_reliability.config import load_settings
    from llm_reliability.evals.golden import load_questions
    from llm_reliability.rag.documents import make_chunk_id
    from llm_reliability.rag.store import ChunkStore

    parser = argparse.ArgumentParser(description="Score the groundedness check.")
    parser.add_argument("--build", action="store_true", help="write the altered set; no calls")
    parser.add_argument("--max-cost", type=float, default=DEFAULT_MAX_COST, help="USD cap")
    parser.add_argument("--limit", type=int, default=None, help="pilot: first N of each kind")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]

    settings = load_settings()
    evals = settings.data_path / "evals"
    cases_path = evals / "groundedness-cases.json"
    store = ChunkStore(settings.chroma_path)

    def chunk_ids(excerpts: list[dict[str, Any]]) -> list[str]:
        return [make_chunk_id(e["doc_id"], e["source_text"], e["char_start"]) for e in excerpts]

    if args.build:
        loop = json.loads(
            (evals / f"answers-loop-{settings.generation_model}.json").read_text("utf-8")
        )
        questions = {
            q.id: q for q in load_questions(settings.data_path / "golden" / "questions.jsonl")
        }
        stored_text = {
            f"{r['question_id']}#{r['run']}": [e["source_text"] for e in r["final"]["excerpts"]]
            for r in loop["records"]
        }
        cases = build_cases(loop, questions, stored_text)
        cases_path.write_text(
            json.dumps(
                {
                    "date": str(date.today()),
                    "raise": RAISE,
                    "fabricated": FABRICATED,
                    "cases": [asdict(c) for c in cases],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"wrote {cases_path}: {dict(Counter(c.kind for c in cases))}")
        return 0

    from llm_reliability.llm.anthropic_client import AnthropicClient

    cases = [Case(**c) for c in json.loads(cases_path.read_text("utf-8"))["cases"]]
    if args.limit:
        seen: Counter = Counter()
        picked = []
        for case in cases:
            if seen[case.kind] < args.limit:
                seen[case.kind] += 1
                picked.append(case)
        cases = picked

    evaluator = Evaluator(AnthropicClient(settings.require_api_key()), settings.critic_model)
    print(f"judging {len(cases)} answers with {settings.critic_model}, cap ${args.max_cost:.2f}\n")
    judged: list[Judged] = []
    spent = 0.0
    for case in cases:
        ids = chunk_ids(case.excerpts)
        stored = store.get(ids)
        if len(stored) != len(ids):
            raise SystemExit(f"{case.id}: excerpts missing from the store")
        verdict = evaluator.evaluate(
            case.text, [stored[i].text for i in ids], Policy.GROUNDEDNESS, question=case.question
        )
        j = Judged(case.id, case.kind, case.expected_grounded, verdict)
        judged.append(j)
        spent += verdict.cost_usd
        print(
            f"  {case.id:<28} {j.label:<11} ${verdict.cost_usd:.5f}  {verdict.unsupported[:60]}",
            flush=True,
        )
        if spent > args.max_cost:
            print(f"\n!!! stopping: ${spent:.2f} passed the ${args.max_cost:.2f} cap")
            break

    summary = summarize(judged)
    print("\n" + "=" * 70)
    print(json.dumps(summary, indent=2))
    from llm_reliability.evals.staleness import record_fingerprint

    out = evals / f"groundedness-check-{settings.critic_model}{'-pilot' if args.limit else ''}.json"
    body: dict[str, Any] = {
        "date": str(date.today()),
        "critic_model": settings.critic_model,
        "summary": summary,
        "judged": [asdict(j) | {"label": j.label} for j in judged],
    }
    # What the judge saw, for the CI gate's staleness check (evals/staleness.py).
    body["fingerprint"] = record_fingerprint("groundedness-check", settings, body)
    out.write_text(json.dumps(body, indent=2, default=str), encoding="utf-8")
    print(f"\nwrote {out}")
    return 1 if summary["invalid"] else 0


if __name__ == "__main__":
    sys.exit(main())
