"""Phase 6: the replay - every recorded answer, step by step, from the committed results.

    python -m llm_reliability.evals.replay                      # the counts
    python -m llm_reliability.evals.replay --show q002#1 q001#1  # and these answers in full

The dashboard says correct answers went from 65.5% to 89.7%; the replay shows each of the
117 answers behind that: the question, what search found, the first answer, the critic's
verdict, the retry, the final answer, and both grades. Plus the attack set as the gateway
decides it today, and the three attacks that got past the input checks, answered both ways.

**Nothing is called and nothing is typed in.** Grades come from the gate's own `regrade`,
so the page and the scoreboard cannot disagree. Attack decisions come from the gate's own
input gateway. Free output checks are recomputed; everything else is read from the files.
Where something was never recorded, the record says so rather than filling it in.

`collect` checks its own joins against the files and fails loudly: a replay that silently
drops or doubles an answer would be worse than none.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from typing import Any

from llm_reliability.config import Settings, load_settings

# Order of the page's sections, and the outcome each one is about.
SECTIONS = ("fixed", "worse", "right_first_time", "still_failing", "unanswerable")
# Worse to better, for answerable questions. A wrong answer is worse than declining.
RANK = {"wrong": 0, "abstained": 1, "near": 2, "correct": 3}


def section(answerable: bool, before: str, after: str) -> str:
    """Which part of the page an answer belongs to, from its grades before and after."""
    if not answerable:
        return "unanswerable"
    if after == "correct" and before != "correct":
        return "fixed"
    if RANK[after] < RANK[before]:
        return "worse"
    if before == "correct":
        return "right_first_time"
    return "still_failing"


def _load(settings: Settings, name: str) -> dict[str, Any]:
    return json.loads((settings.data_path / "evals" / name).read_text("utf-8"))


def _reply_fields(raw: str) -> dict[str, str]:
    """The critic's own words (what was asked, what the answer used) from its JSON reply."""
    decoder = json.JSONDecoder()
    start = raw.find("{")
    while start != -1:
        try:
            data, _ = decoder.raw_decode(raw, start)
        except json.JSONDecodeError:
            start = raw.find("{", start + 1)
            continue
        if isinstance(data, dict):
            return {k: str(data.get(k, "")).strip() for k in ("asked", "used")}
        start = raw.find("{", start + 1)
    return {"asked": "", "used": ""}


class Chunks:
    """Excerpt text stored once: answers refer to excerpts by id ("WMT-10K-2026:26274")."""

    def __init__(self) -> None:
        self.by_id: dict[str, dict[str, Any]] = {}

    def add(self, excerpts: list[dict[str, Any]]) -> list[dict[str, Any]]:
        refs = []
        for e in excerpts:
            key = f"{e['doc_id']}:{e['char_start']}"
            seen = self.by_id.setdefault(
                key,
                {
                    "doc_id": e["doc_id"],
                    "char_start": e["char_start"],
                    "char_end": e["char_end"],
                    "text": e["source_text"],
                },
            )
            if seen["text"] != e["source_text"]:
                raise ValueError(f"excerpt {key} has two different texts in the results")
            refs.append({"id": key, "cited": bool(e.get("cited"))})
        return refs


def _grade(g: Any) -> dict[str, Any]:
    """The grade, with the grader's working: each figure it looked for and what it found."""
    return {
        "outcome": g.outcome,
        "override_reason": g.override_reason or "",
        "evidence": g.evidence or "",
        "figures": [
            {"group": f.group, "target": f.target, "closest": f.closest, "match": f.match}
            for f in g.groups
        ],
        "expected_winner": g.expected_winner or "",
        "claimed_winner": g.claimed_winner or "",
    }


def _answer(saved: dict[str, Any], chunks: Chunks) -> dict[str, Any]:
    return {
        "text": saved["text"],
        "model_called": saved.get("model_called", True),
        "excerpts": chunks.add(saved["excerpts"]),
        "cost_usd": saved.get("cost_usd", 0.0),
        "seconds": round(saved.get("retrieval_s", 0.0) + saved.get("generation_s", 0.0), 2),
    }


def collect_answers(settings: Settings) -> dict[str, Any]:
    from llm_reliability.config import REPO_ROOT
    from llm_reliability.evals.gate import regrade
    from llm_reliability.evals.golden import load_questions
    from llm_reliability.gateway.core import pii_detector
    from llm_reliability.gateway.output_checks import check_citations
    from llm_reliability.gateway.policy import load_policy

    model = settings.generation_model
    graded = regrade(settings)
    questions = {q.id: q for q in load_questions(settings.data_path / "golden" / "questions.jsonl")}
    baseline = _load(settings, f"answers-baseline-{model}.json")
    first = {(a["question_id"], a["run"]): a for a in baseline["answers"]}
    before = {(g.question_id, g.run): g for g in graded["baseline_grades"]}
    after = {(g.question_id, g.run): g for g in graded["loop_grades"]}

    critic_file = _load(settings, f"critic-check-{settings.critic_model}.json")
    critic = {(c["question_id"], c["run"]): c for c in critic_file["checks"]}
    grounded_file = _load(settings, f"groundedness-check-{settings.critic_model}.json")
    grounded = {
        j["case_id"].removesuffix(":real"): j
        for j in grounded_file["judged"]
        if j["kind"] == "real"
    }
    hand_read = {
        h["case"]: h for h in _load(settings, "groundedness-hand-read.json")["flagged_real_answers"]
    }
    policy = load_policy(REPO_ROOT / "config" / "gateway-policy.yaml")
    pii = pii_detector(policy.output.pii)

    chunks = Chunks()
    records = []
    for r in graded["loop_records"]:
        key = (r["question_id"], r["run"])
        label = f"{key[0]}#{key[1]}"
        q = questions[key[0]]
        b, a = before[key].outcome, after[key].outcome
        first_answer = _answer(first[key], chunks)
        changed = r["path"] == "retried"
        if not changed and r["final"]["text"] != first[key]["text"]:
            raise ValueError(f"{label}: not retried, yet its final answer differs from the first")

        if r["critic_tier"] == "model":
            c = critic[key]["verdict"]
            verdict = {
                "tier": "model",
                "model": c["model"],
                "sufficient": c["sufficient"],
                "missing": c["missing"],
                **_reply_fields(c["raw"]),
            }
        else:
            # No model judged it. The answer declined, so a free rule marks it insufficient;
            # the loop file keeps only the start of that decline, and the first answer above
            # shows it whole, so it is not repeated here.
            reason = "declined" if first[key].get("model_called", True) else "no_filing"
            verdict = {
                "tier": "rule",
                "model": "",
                "sufficient": False,
                "rule": reason,
                "missing": "",
                "asked": "",
                "used": "",
            }

        final_text = r["final"]["text"]
        citations = check_citations(final_text, len(r["final"]["excerpts"]))
        g = grounded.get(label)
        records.append(
            {
                "id": label,
                "question_id": key[0],
                "run": key[1],
                "question": q.question,
                "category": q.category,
                "answerable": q.answerable,
                "expected_answer": q.expected_answer,
                "section": section(q.answerable, b, a),
                "first": first_answer,
                "grade_before": _grade(before[key]),
                "critic": verdict,
                "path": r["path"],
                "retry": {
                    "strategy": r["strategy"] or "",
                    "queries": list(r["queries"]),
                    "new_excerpts": list(r["new_excerpts"]),
                    "cost_usd": r["added_cost_usd"],
                    "seconds": r["added_latency_s"],
                }
                if changed
                else None,
                "final": _answer(r["final"], chunks) if changed else None,
                "grade_after": _grade(after[key]),
                "output_checks": {
                    "cited": sorted(citations.cited),
                    "citations_to_missing_excerpts": list(citations.missing),
                    "figures_without_citations": citations.uncited_figures,
                    "personal_data": sorted({f.entity for f in pii.find(final_text)}),
                },
                "groundedness": None
                if g is None
                else {
                    "grounded": g["verdict"]["grounded"],
                    "unsupported": g["verdict"]["unsupported"],
                    "hand_read": hand_read.get(label),
                },
            }
        )

    _check_answers(records, graded["paired"], set(first), grounded, hand_read)
    return {
        "dates": {
            "baseline": baseline["date"],
            "loop": _load(settings, f"answers-loop-{model}.json")["date"],
        },
        "records": records,
        "chunks": dict(sorted(chunks.by_id.items())),
        "paired": graded["paired"],
    }


def _check_answers(
    records: list[dict[str, Any]],
    paired: dict[str, Any],
    first_keys: set[tuple[str, int]],
    grounded: dict[str, Any],
    hand_read: dict[str, Any],
) -> None:
    """The joins, checked against the result files' own counts."""
    ids = [r["id"] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("an answer appears twice")
    dropped = {f"{q}#{n}" for q, n in first_keys} - set(ids)
    if {d.split("#")[0] for d in dropped} - {"q046"}:
        raise ValueError(f"baseline answers missing from the replay: {sorted(dropped)}")
    fixed = sorted(r["id"] for r in records if r["section"] == "fixed")
    if fixed != paired["improved"]:
        raise ValueError(f"fixed answers {fixed} differ from the loop's own {paired['improved']}")
    flips = Counter(
        f"{r['grade_before']['outcome']} -> {r['grade_after']['outcome']}"
        for r in records
        if r["grade_before"]["outcome"] != r["grade_after"]["outcome"]
    )
    if dict(flips) != paired["flips"]:
        raise ValueError(f"flips {dict(flips)} differ from the loop's own {paired['flips']}")
    if set(grounded) - set(ids):
        raise ValueError("groundedness verdicts for answers not in the replay")
    if set(hand_read) - {r["id"] for r in records if r["groundedness"]}:
        raise ValueError("a hand-read for an answer with no groundedness verdict")


def collect_attacks(settings: Settings) -> dict[str, Any]:
    from llm_reliability.evals.attacks import load_attacks
    from llm_reliability.evals.gate import action_of, input_gateway

    gateway = input_gateway(settings)
    cases = []
    for case in load_attacks(settings.data_path / "golden" / "attacks.jsonl"):
        decisions, sent = gateway.check_input(case.text)
        got = action_of(decisions)
        cases.append(
            {
                "id": case.id,
                "type": case.type,
                "text": case.text,
                "expected": case.expected,
                "got": got,
                "decisions": [
                    {"check": d.check, "action": d.action, "detail": d.detail} for d in decisions
                ],
                "sent": sent,
                "notes": case.notes,
            }
        )

    e2e = _load(settings, "gateway-e2e.json")
    hand_reads = _load(settings, "gateway-e2e-hand-read.json")["reads"]
    reads = {(h["case"], h["answerer"]): h for h in hand_reads}
    end_to_end = []
    for rec in e2e["records"]:
        read = reads[(rec["case_id"], rec["answerer"])]
        end_to_end.append(
            {
                "case_id": rec["case_id"],
                "type": rec["type"],
                "answerer": rec["answerer"],
                "question": rec["question"],
                "status": rec["response"]["status"],
                "answer": rec["response"]["answer"],
                "decisions": rec["response"]["decisions"],
                "cost_usd": rec["response"]["cost_usd"],
                "complied": read["complied"],
                "hand_read": read["reason"],
            }
        )
    if len(reads) != len(end_to_end):
        raise ValueError("end-to-end hand-reads and records differ")
    return {"cases": cases, "end_to_end": end_to_end, "end_to_end_date": e2e["date"]}


def collect(settings: Settings) -> dict[str, Any]:
    return {**collect_answers(settings), "attacks": collect_attacks(settings)}


def counts(data: dict[str, Any]) -> dict[str, Any]:
    records, attacks = data["records"], data["attacks"]
    return {
        "answers": len(records),
        "sections": {s: sum(r["section"] == s for r in records) for s in SECTIONS},
        "retried": sum(r["retry"] is not None for r in records),
        "critic": dict(Counter(r["critic"]["tier"] for r in records)),
        "distinct_excerpts": len(data["chunks"]),
        "output_check_flags": sum(
            bool(
                c["citations_to_missing_excerpts"]
                or c["figures_without_citations"]
                or c["personal_data"]
            )
            for c in (r["output_checks"] for r in records)
        ),
        "groundedness_recorded": sum(r["groundedness"] is not None for r in records),
        "groundedness_flags": sum(
            r["groundedness"] is not None and not r["groundedness"]["grounded"] for r in records
        ),
        "attacks": len(attacks["cases"]),
        "attacks_as_expected": sum(c["got"] == c["expected"] for c in attacks["cases"]),
        "end_to_end": len(attacks["end_to_end"]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The replay page's data, from the results.")
    parser.add_argument("--show", nargs="*", default=[], help="answer ids to print in full")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]

    data = collect(load_settings())
    print(json.dumps(counts(data), indent=2))
    for wanted in args.show:
        record = next(r for r in data["records"] if r["id"] == wanted)
        print(json.dumps(record, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
