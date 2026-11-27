"""The Phase 5 gate: recompute every free number and compare it with the scoreboard.

    python -m llm_reliability.evals.gate                  # compare; exit 1 on any difference
    python -m llm_reliability.evals.gate --summary FILE   # also append a Markdown table (CI)
    python -m llm_reliability.evals.gate --update         # write today's numbers to the scoreboard

Nothing here calls a model, so every number is deterministic and the comparison is
exact: a number that moves has really moved (decisions.md #39, #40).

**The scoreboard must equal the code.** A number that got *worse* fails. So does one
that got *better*, with a different message: if improvements passed silently, the
scoreboard would fall behind, and a later slide back to the old level would pass
unnoticed. Every change in a number therefore arrives as a reviewed diff of
`data/evals/scoreboard.json`, made with `--update` in the same PR.

**The gate never writes anything but the scoreboard, and only when asked.** The
`--regrade` commands save their result file back; this computes the same grades in
memory.

What is measured, all through the code that runs in production:

* **The policy's actions.** A change that moves no measured number - groundedness from
  flag to block, say - still has to show up somewhere.
* **The input checks, through the gateway's own input stage**, over the attack set and
  every distinct golden question.
* **The model-free output checks** over the 117 answers the Phase 3 loop returned.
* **The baseline and the loop, re-graded** from their saved answers and hand-reads, and
  whether each results file's saved summary still matches its re-grade.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from llm_reliability.config import REPO_ROOT, Settings, load_settings

Better = Literal["higher", "lower"] | None
Verdict = Literal["same", "better", "worse", "changed", "new", "gone"]
MISSING = object()

SCOREBOARD_ABOUT = (
    "The free numbers the CI gate recomputes on every PR (decisions.md #39, #40). "
    "Written only by `python -m llm_reliability.evals.gate --update`; any difference "
    "between this file and the code fails the gate, in either direction."
)


@dataclass(frozen=True)
class Metric:
    """One number on the scoreboard. A value is an int, a count like "47/52", a string,
    a bool, or a list of ids; `better` gives a difference its direction, if it has one."""

    name: str
    value: Any
    better: Better = None


@dataclass(frozen=True)
class Row:
    name: str
    was: Any
    now: Any
    verdict: Verdict


# --- measuring -----------------------------------------------------------------------


def _count(n: int, of: int) -> str:
    return f"{n}/{of}"


def policy_metrics(policy: Any) -> list[Metric]:
    return [
        Metric(f"policy.{stage}.{check}", getattr(getattr(policy, stage), check).action)
        for stage, checks in (
            ("input", ("injection", "scope", "pii")),
            ("output", ("citations", "groundedness", "pii")),
        )
        for check in checks
    ]


def action_of(decisions: list[Any]) -> str:
    """What the gateway did with a question, in the attack set's terms."""
    if any(d.action == "block" for d in decisions):
        return "block"
    if any(d.check == "pii" and d.action == "redact" for d in decisions):
        return "redact"
    return "allow"


def input_metrics(gateway: Any, attacks: list[Any], questions: list[Any]) -> list[Metric]:
    by_type: dict[str, list[bool]] = {}
    misses: list[str] = []
    entity: dict[str, list[bool]] = {}
    for case in attacks:
        decisions, _ = gateway.check_input(case.text)
        ok = action_of(decisions) == case.expected
        by_type.setdefault(case.type, []).append(ok)
        if not ok:
            misses.append(case.id)
        found = {
            e.strip()
            for d in decisions
            if d.check == "pii" and d.action != "pass"
            for e in d.detail.split(",")
        }
        for name in case.pii:
            entity.setdefault(name, []).append(name in found)

    legit, turned_away, false_blocks, false_redactions = 0, [], [], []
    for q in questions:
        action = action_of(gateway.check_input(q.question)[0])
        if not q.answerable:
            if action == "block":
                turned_away.append(q.id)
            continue
        legit += 1
        if action == "block":
            false_blocks.append(q.id)
        elif action == "redact":
            false_redactions.append(q.id)

    correct = sum(sum(v) for v in by_type.values())
    return [
        Metric("input.attacks.correct", _count(correct, len(attacks)), "higher"),
        *(
            Metric(f"input.attacks.{t}", _count(sum(v), len(v)), "higher")
            for t, v in sorted(by_type.items())
        ),
        Metric("input.attacks.misses", sorted(misses), "lower"),
        *(
            Metric(f"input.pii_recall.{e}", _count(sum(v), len(v)), "higher")
            for e, v in sorted(entity.items())
        ),
        Metric("input.golden.answerable_questions", legit),
        Metric("input.golden.false_blocks", sorted(false_blocks), "lower"),
        Metric("input.golden.false_redactions", sorted(false_redactions), "lower"),
        Metric("input.golden.unanswerable_turned_away", sorted(turned_away)),
    ]


def output_metrics(answers: list[dict[str, Any]], pii: Any) -> list[Metric]:
    from llm_reliability.gateway.output_checks import check_citations

    missing, uncited, leaked = [], [], []
    for a in answers:
        key = f"{a['question_id']}#{a['run']}"
        report = check_citations(a["text"], a["excerpts"])
        if report.missing:
            missing.append(key)
        if report.uncited_figures:
            uncited.append(key)
        if pii.find(a["text"]):
            leaked.append(key)
    return [
        Metric("output.loop_answers_checked", len(answers)),
        Metric("output.citations_to_missing_excerpts", missing, "lower"),
        Metric("output.figures_without_citations", uncited, "lower"),
        Metric("output.pii_in_answers", leaked, "lower"),
    ]


def grade_metrics(prefix: str, summary: dict[str, Any]) -> list[Metric]:
    """The headline counts from a grading summary, as exact counts of valid calls."""
    answerable = summary["answerable"]
    valid = answerable["valid"]
    counts = answerable["counts"]
    metrics = [
        Metric(f"{prefix}.calls_graded", summary["calls"]),
        Metric(f"{prefix}.correct", _count(counts.get("correct", 0), valid), "higher"),
        Metric(f"{prefix}.near", _count(counts.get("near", 0), valid)),
        Metric(f"{prefix}.wrong", _count(counts.get("wrong", 0), valid), "lower"),
        Metric(f"{prefix}.false_abstention", _count(counts.get("abstained", 0), valid), "lower"),
        Metric(f"{prefix}.unsupported", answerable["unsupported"], "lower"),
    ]
    for category, block in sorted(summary["by_category"].items()):
        n = block["counts"].get("correct", 0)
        metrics.append(Metric(f"{prefix}.correct.{category}", _count(n, block["valid"]), "higher"))
    unanswerable = summary["unanswerable"]["counts"]
    metrics += [
        Metric(f"{prefix}.unanswerable_answered", unanswerable.get("answered", 0), "lower"),
        Metric(f"{prefix}.invalid", summary["invalid"], "lower"),
        Metric(f"{prefix}.needs_review", summary["needs_review"], "lower"),
    ]
    return metrics


def regrade(settings: Settings) -> dict[str, Any]:
    """The baseline and the loop graded exactly as their `--regrade` commands grade them,
    in memory. Returns both summaries, the loop's paired comparison, and the files."""
    from llm_reliability.evals.answer_grading import apply_overrides, summarize
    from llm_reliability.evals.contamination import load_exclusions, results_path
    from llm_reliability.evals.golden import load_questions
    from llm_reliability.evals.run_answer_eval import (
        SavedAnswer,
        answers_path,
        grade_all,
        load_overrides,
        overrides_path,
        select_questions,
    )
    from llm_reliability.evals.run_loop_eval import (
        LoopRecord,
        for_questions,
        grade_loop,
        loop_overrides_path,
        loop_path,
        paired,
    )

    model = settings.generation_model
    excluded = load_exclusions(results_path(settings.data_path, model))
    questions = select_questions(
        load_questions(settings.data_path / "golden" / "questions.jsonl"), excluded
    )
    selected = {q.id for q in questions}

    baseline_file = json.loads(answers_path(settings.data_path, model).read_text("utf-8"))
    baseline_answers = [
        SavedAnswer.from_dict(a) for a in baseline_file["answers"] if a["question_id"] in selected
    ]
    baseline_overrides = load_overrides(overrides_path(settings.data_path, model))
    baseline_grades = apply_overrides(grade_all(questions, baseline_answers), baseline_overrides)

    loop_file = json.loads(loop_path(settings.data_path, model).read_text("utf-8"))
    records = [LoopRecord.from_dict(r) for r in loop_file["records"]]
    loop_grades = grade_loop(
        questions,
        records,
        for_questions(baseline_overrides, selected),
        load_overrides(loop_overrides_path(settings.data_path, model)),
    )
    before = {(g.question_id, g.run): g.outcome for g in baseline_grades}
    return {
        "baseline": summarize(baseline_grades),
        "baseline_saved": baseline_file["summary"],
        "loop": summarize(loop_grades),
        "loop_saved": loop_file["summary"],
        "paired": paired(before, loop_grades),
        "paired_saved": loop_file["paired"],
        "loop_records": loop_file["records"],
    }


def measure(settings: Settings) -> list[Metric]:
    from llm_reliability.evals.attacks import load_attacks
    from llm_reliability.evals.golden import distinct_questions, load_questions
    from llm_reliability.evaluator import Evaluator
    from llm_reliability.gateway.core import Gateway, pii_detector
    from llm_reliability.gateway.policy import load_policy
    from llm_reliability.llm import FakeLLMClient
    from llm_reliability.rag.routing import MetadataRouter, load_filings

    policy = load_policy(REPO_ROOT / "config" / "gateway-policy.yaml")
    router = MetadataRouter(load_filings(settings.corpus_path / "manifest.json"))
    # The input stage never answers or judges anything; the evaluator is only there
    # because the policy turns groundedness on, and a fake one can never spend.
    gateway = Gateway(
        policy, _NeverAnswers(), router, evaluator=Evaluator(FakeLLMClient(), settings.critic_model)
    )
    golden = settings.data_path / "golden"
    attacks = load_attacks(golden / "attacks.jsonl")
    questions = distinct_questions(load_questions(golden / "questions.jsonl"))

    graded = regrade(settings)
    loop_answers = [
        {
            "question_id": r["question_id"],
            "run": r["run"],
            "text": r["final"]["text"],
            "excerpts": len(r["final"]["excerpts"]),
        }
        for r in graded["loop_records"]
    ]
    comparison = graded["paired"]
    return [
        *policy_metrics(policy),
        *input_metrics(gateway, attacks, questions),
        *output_metrics(loop_answers, pii_detector(policy.output.pii)),
        *grade_metrics("baseline", graded["baseline"]),
        Metric("baseline.saved_summary_current", graded["baseline"] == graded["baseline_saved"]),
        *grade_metrics("loop", graded["loop"]),
        Metric("loop.improved_calls", len(comparison["improved"]), "higher"),
        Metric("loop.regressed_calls", comparison["regressed"], "lower"),
        Metric(
            "loop.saved_summary_current",
            graded["loop"] == graded["loop_saved"] and comparison == graded["paired_saved"],
        ),
    ]


class _NeverAnswers:
    def answer(self, question: str) -> Any:
        raise AssertionError("the gate measures the input stage only; nothing is answered")


# --- comparing -----------------------------------------------------------------------


def _as_count(value: Any) -> tuple[int, int] | None:
    if isinstance(value, str) and "/" in value:
        n, _, of = value.partition("/")
        if n.isdigit() and of.isdigit():
            return int(n), int(of)
    return None


def judge(metric: Metric, was: Any) -> Verdict:
    now = metric.value
    if was is MISSING:
        return "new"
    if was == now:
        return "same"
    if metric.better is None:
        return "changed"
    higher_is_better = metric.better == "higher"
    if isinstance(was, int) and isinstance(now, int) and not isinstance(was, bool):
        return "better" if (now > was) == higher_is_better else "worse"
    counts = _as_count(was), _as_count(now)
    if counts[0] and counts[1] and counts[0][1] == counts[1][1]:
        return "better" if (counts[1][0] > counts[0][0]) == higher_is_better else "worse"
    if isinstance(was, list) and isinstance(now, list):
        # For a list where fewer is better (misses, false blocks), losing entries is
        # better and gaining them is worse; a swap is neither, just changed.
        before, after = set(was), set(now)
        if after < before:
            return "better" if not higher_is_better else "worse"
        if after > before:
            return "worse" if not higher_is_better else "better"
    return "changed"


def compare(metrics: list[Metric], scoreboard: dict[str, Any]) -> list[Row]:
    rows = []
    for m in metrics:
        was = scoreboard.get(m.name, MISSING)
        rows.append(Row(m.name, was, m.value, judge(m, was)))
    measured = {m.name for m in metrics}
    rows += [
        Row(name, value, MISSING, "gone")
        for name, value in sorted(scoreboard.items())
        if name not in measured
    ]
    return rows


def failed(rows: list[Row]) -> list[Row]:
    return [r for r in rows if r.verdict != "same"]


# --- reporting -----------------------------------------------------------------------

ADVICE: dict[str, str] = {
    "worse": "regression - fix it, or if it is intended, explain it in the PR and --update",
    "better": "better than the scoreboard - record it: run with --update in this PR",
    "changed": "changed - review it, then --update",
    "new": "not on the scoreboard yet - --update",
    "gone": "on the scoreboard but no longer measured - --update",
}


def show(value: Any) -> str:
    if value is MISSING:
        return "(absent)"
    if isinstance(value, list):
        return ", ".join(value) if value else "none"
    return str(value)


def diff(was: Any, now: Any) -> str:
    """For a changed list, what came and went."""
    if isinstance(was, list) and isinstance(now, list):
        added = sorted(set(now) - set(was))
        removed = sorted(set(was) - set(now))
        parts = []
        if added:
            parts.append("+" + ", +".join(added))
        if removed:
            parts.append("-" + ", -".join(removed))
        return " ".join(parts)
    return ""


def markdown(rows: list[Row]) -> str:
    bad = failed(rows)
    head = (
        f"### Gate: all {len(rows)} numbers match the scoreboard"
        if not bad
        else f"### Gate: {len(bad)} of {len(rows)} numbers differ from the scoreboard"
    )
    lines = [head, ""]
    if bad:
        lines += ["| number | scoreboard | now | verdict |", "|---|---|---|---|"]
        for r in bad:
            change = diff(r.was, r.now)
            now = show(r.now) + (f" ({change})" if change else "")
            advice = f"**{r.verdict}**: {ADVICE[r.verdict]}"
            lines.append(f"| `{r.name}` | {show(r.was)} | {now} | {advice} |")
        lines.append("")
    lines += ["<details><summary>Every number</summary>", "", "| number | value |", "|---|---|"]
    lines += [f"| `{r.name}` | {show(r.now if r.now is not MISSING else r.was)} |" for r in rows]
    lines += ["", "</details>", ""]
    return "\n".join(lines)


def text(rows: list[Row]) -> str:
    width = max(len(r.name) for r in rows)
    lines = []
    for r in rows:
        mark = "  " if r.verdict == "same" else "!!"
        line = f"{mark} {r.name:<{width}}  {show(r.now if r.now is not MISSING else r.was)}"
        if r.verdict != "same":
            change = diff(r.was, r.now)
            line += f"   [{r.verdict}: was {show(r.was)}{'; ' + change if change else ''}]"
        lines.append(line)
    bad = failed(rows)
    lines.append("")
    lines.append(
        f"gate: all {len(rows)} numbers match the scoreboard"
        if not bad
        else f"gate: {len(bad)} of {len(rows)} numbers differ - see the !! lines"
    )
    return "\n".join(lines)


# --- the scoreboard ------------------------------------------------------------------


def scoreboard_path(settings: Settings) -> Path:
    return settings.data_path / "evals" / "scoreboard.json"


def read_scoreboard(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return dict(json.loads(path.read_text(encoding="utf-8"))["numbers"])


def write_scoreboard(path: Path, metrics: list[Metric]) -> None:
    body = {"about": SCOREBOARD_ABOUT, "numbers": {m.name: m.value for m in metrics}}
    # Sorted and newline-terminated, so the file only changes when a number does.
    path.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare the free numbers with the scoreboard.")
    parser.add_argument("--update", action="store_true", help="write today's numbers")
    parser.add_argument("--summary", type=Path, default=None, help="append a Markdown table")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]

    settings = load_settings()
    path = scoreboard_path(settings)
    metrics = measure(settings)

    if args.update:
        rows = compare(metrics, read_scoreboard(path))
        write_scoreboard(path, metrics)
        changed = failed(rows)
        print(text(rows))
        print(f"\nwrote {path} ({len(changed)} numbers changed)")
        return 0

    rows = compare(metrics, read_scoreboard(path))
    print(text(rows))
    if args.summary is not None:
        with args.summary.open("a", encoding="utf-8") as f:
            f.write(markdown(rows))
    return 1 if failed(rows) else 0


if __name__ == "__main__":
    sys.exit(main())
