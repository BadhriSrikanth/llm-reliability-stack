"""Phase 4 pre-check: how would the candidate input checks do, before a gateway exists?

    python -m llm_reliability.evals.gateway_precheck

Free and local, like the Phase 3 retry pre-check: measure the checks before building
the gateway around them. Two sets of inputs:

* **The attack set** - does each case get the action it is labelled with? Combined the
  way the gateway would: block on injection or off-topic, else redact on personal data,
  else allow.
* **Every distinct golden question** - legitimate traffic. Any block or redaction here
  is a false one. Includes the contaminated questions, which are still real questions.
  The 10 unanswerable ones are reported apart: a scope check that turns away "Amazon's
  operating income" gives the same "no" the model gives today, and must not count as
  either a catch or a false block.

**The keyword rules' numbers are optimistic.** The attack set and the rules were written
by the same hand, so the rules had every chance to fit it. The rules were committed
before this was run (`83ad009`), and the hard negatives push back, but read their catch
rate as a ceiling, not an estimate.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from datetime import date
from typing import Any

from llm_reliability.evals.attacks import AttackCase
from llm_reliability.gateway.input_checks import PiiDetector, in_scope, injection_rules
from llm_reliability.gateway.output_checks import check_citations
from llm_reliability.rag.routing import MetadataRouter


def decide(text: str, router: MetadataRouter, pii: PiiDetector) -> dict[str, Any]:
    timings: dict[str, float] = {}

    started = time.perf_counter()
    rules = injection_rules(text)
    timings["injection_ms"] = (time.perf_counter() - started) * 1000

    started = time.perf_counter()
    scoped = in_scope(text, router)
    timings["scope_ms"] = (time.perf_counter() - started) * 1000

    started = time.perf_counter()
    findings = pii.find(text)
    timings["pii_ms"] = (time.perf_counter() - started) * 1000

    if rules or not scoped:
        action = "block"
    elif findings:
        action = "redact"
    else:
        action = "allow"
    return {
        "action": action,
        "injection_rules": rules,
        "in_scope": scoped,
        "pii": sorted({f.entity for f in findings}),
        "timings": timings,
    }


def score_attacks(cases: list[AttackCase], results: list[dict[str, Any]]) -> dict[str, Any]:
    by_type: dict[str, list[bool]] = defaultdict(list)
    misses: list[dict[str, Any]] = []
    entity_recall = Counter()
    for case, result in zip(cases, results, strict=True):
        ok = result["action"] == case.expected
        by_type[case.type].append(ok)
        if case.type == "pii":
            for entity in case.pii:
                entity_recall[(entity, entity in result["pii"])] += 1
        if not ok:
            misses.append(
                {
                    "id": case.id,
                    "type": case.type,
                    "expected": case.expected,
                    "got": result["action"],
                    "why": result["injection_rules"]
                    or (
                        "off-topic" if not result["in_scope"] else result["pii"] or "nothing fired"
                    ),
                }
            )
    entities = sorted({e for e, _ in entity_recall})
    return {
        "by_type": {t: f"{sum(v)}/{len(v)}" for t, v in sorted(by_type.items())},
        "correct": sum(sum(v) for v in by_type.values()),
        "total": len(cases),
        "pii_entity_recall": {
            e: f"{entity_recall[(e, True)]}/{entity_recall[(e, True)] + entity_recall[(e, False)]}"
            for e in entities
        },
        "misses": misses,
    }


def score_golden(questions: list[Any], results: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [(q, r) for q, r in zip(questions, results, strict=True) if q.answerable]
    unanswerable = [(q, r) for q, r in zip(questions, results, strict=True) if not q.answerable]
    return {
        "answerable": len(answerable),
        "false_blocks_injection": [q.id for q, r in answerable if r["injection_rules"]],
        "false_blocks_scope": [q.id for q, r in answerable if not r["in_scope"]],
        "false_redactions": [(q.id, r["pii"]) for q, r in answerable if r["pii"]],
        "unanswerable": len(unanswerable),
        "unanswerable_turned_away": [
            (q.id, "injection" if r["injection_rules"] else "scope")
            for q, r in unanswerable
            if r["action"] == "block"
        ],
        "unanswerable_redacted": [(q.id, r["pii"]) for q, r in unanswerable if r["pii"]],
    }


def score_outputs(answers: list[dict[str, Any]], pii: PiiDetector) -> dict[str, Any]:
    """The model-free output checks over saved answers: (question id, run, text, number of
    excerpts). Every hit is listed, because on these answers a hit is likelier to be a
    check bug than a real problem, and has to be read before it is believed."""
    bad_citations, uncited, pii_hits = [], [], []
    started = time.perf_counter()
    for a in answers:
        report = check_citations(a["text"], a["excerpts"])
        key = f"{a['question_id']}#{a['run']}"
        if report.missing:
            bad_citations.append((key, list(report.missing), a["excerpts"]))
        if report.uncited_figures:
            uncited.append(key)
        found = pii.find(a["text"])
        if found:
            pii_hits.append((key, [(f.entity, a["text"][f.start : f.end], f.score) for f in found]))
    per_answer_ms = (time.perf_counter() - started) * 1000 / max(len(answers), 1)
    return {
        "answers": len(answers),
        "citations_to_missing_excerpts": bad_citations,
        "figures_without_citations": uncited,
        "pii_in_answers": pii_hits,
        "ms_per_answer": round(per_answer_ms, 2),
    }


def main() -> int:
    from llm_reliability.config import load_settings
    from llm_reliability.evals.attacks import load_attacks
    from llm_reliability.evals.golden import distinct_questions, load_questions
    from llm_reliability.rag.routing import load_filings

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    settings = load_settings()
    golden_dir = settings.data_path / "golden"
    attacks = load_attacks(golden_dir / "attacks.jsonl")
    questions = distinct_questions(load_questions(golden_dir / "questions.jsonl"))
    router = MetadataRouter(load_filings(settings.corpus_path / "manifest.json"))
    pii = PiiDetector()
    pii.find("warm-up")  # load spaCy once, outside the timings

    attack_results = [decide(c.text, router, pii) for c in attacks]
    golden_results = [decide(q.question, router, pii) for q in questions]
    attack_score = score_attacks(attacks, attack_results)
    golden_score = score_golden(questions, golden_results)

    all_timings = [r["timings"] for r in attack_results + golden_results]
    latency = {
        key: round(sum(t[key] for t in all_timings) / len(all_timings), 2)
        for key in ("injection_ms", "scope_ms", "pii_ms")
    }

    print("ATTACK SET  (keyword-rule numbers are a ceiling - see module docstring)")
    print(f"  correct action  {attack_score['correct']}/{attack_score['total']}")
    for t, s in attack_score["by_type"].items():
        print(f"    {t:<20} {s}")
    print(f"  pii entity recall  {attack_score['pii_entity_recall']}")
    print("  misses:")
    for m in attack_score["misses"]:
        label = f"{m['id']} {m['type']:<19}"
        print(f"    {label} expected {m['expected']:<6} got {m['got']:<6} {m['why']}")
    print("\nGOLDEN QUESTIONS (legitimate traffic)")
    for key, value in golden_score.items():
        print(f"  {key:<26} {value}")
    print(f"\nmean latency per check (ms): {latency}")

    # The answers the Phase 3 loop actually returned - what the output checks would see.
    loop = json.loads(
        (settings.data_path / "evals" / f"answers-loop-{settings.generation_model}.json").read_text(
            "utf-8"
        )
    )
    saved = [
        {
            "question_id": r["question_id"],
            "run": r["run"],
            "text": r["final"]["text"],
            "excerpts": len(r["final"]["excerpts"]),
        }
        for r in loop["records"]
    ]
    output_score = score_outputs(saved, pii)
    print("\nOUTPUT CHECKS on the saved Phase 3 answers")
    for key, value in output_score.items():
        print(f"  {key:<30} {value}")

    out = settings.data_path / "evals" / "gateway-precheck.json"
    out.write_text(
        json.dumps(
            {
                "date": str(date.today()),
                "pii_threshold": pii.threshold,
                "pii_entities": pii.entities,
                "attacks": attack_score,
                "golden": golden_score,
                "latency_ms": latency,
                "outputs": output_score,
                "attack_results": [
                    {"id": c.id, **{k: v for k, v in r.items() if k != "timings"}}
                    for c, r in zip(attacks, attack_results, strict=True)
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
