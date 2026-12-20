"""Fold a part's results into the main files: first answers, critic verdicts, loop.

    python -m llm_reliability.evals.merge_parts unseen --check    # would it work? writes nothing
    python -m llm_reliability.evals.merge_parts unseen

No model is called. The knowledge check is merged on its own, earlier, because it decides
which questions the other runs ask (`contamination --merge-from`).

Two valid runs over different questions are the same as one run over both, as long as they
were made the same way. So a merge is refused if the runs differ in model, prompt, settings
or tolerance, if either stopped early or holds an answer that did not finish, if an answer
appears in both, or if either no longer matches today's code. All of it is checked before
the first file is written.

The grades are not merged: they are worked out again over everything, by each runner's own
`--regrade`, so old and new are graded by the same code.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from llm_reliability.config import Settings, load_settings
from llm_reliability.evals.paid import PARTS, Journal, part_path
from llm_reliability.evals.staleness import merged_fingerprint, out_of_date, paid_result

# What has to be the same for two runs to count as one, and where each keeps its calls.
SAME = {
    "answers-baseline": ("model", "runs", "k", "max_tokens", "stack", "system_prompt", "tolerance"),
    "critic-check": ("critic_model",),
    "answers-loop": ("model", "critic_model"),
}
CALLS = {"answers-baseline": "answers", "critic-check": "checks", "answers-loop": "records"}


def _valid(name: str, call: dict[str, Any]) -> bool:
    if name == "critic-check":
        return bool(call["verdict"]["valid"])
    answer = call["final"] if name == "answers-loop" else call
    if not answer["model_called"]:
        return True
    return answer["stop_reason"] == "end_turn" and bool(answer["text"].strip())


def problems(name: str, settings: Settings, main: dict, part: dict) -> list[str]:
    """Every reason these two runs can't be treated as one; empty if they can."""
    found = [
        f"{name}: {field} differs ({main.get(field)!r} and {part.get(field)!r})"
        for field in SAME[name]
        if main.get(field) != part.get(field)
    ]
    for label, saved in (("main", main), ("part", part)):
        calls = saved[CALLS[name]]
        if saved.get("aborted"):
            found.append(f"{name}, {label}: stopped early ({saved['aborted']})")
        bad = [f"{c['question_id']}#{c['run']}" for c in calls if not _valid(name, c)]
        if bad:
            found.append(f"{name}, {label}: did not finish {bad}")
        changed = out_of_date(name, settings, saved)
        if changed is None:
            found.append(f"{name}, {label}: no fingerprint")
        elif changed:
            found.append(f"{name}, {label}: no longer matches the code ({', '.join(changed)})")
    keys = [{(c["question_id"], c["run"]) for c in s[CALLS[name]]} for s in (main, part)]
    if both := sorted(keys[0] & keys[1]):
        found.append(f"{name}: in both files {both}")
    return found


def _provenance(files: list[tuple[Path, dict[str, Any]]], name: str) -> list[dict[str, Any]]:
    return [{"file": p.name, "date": s["date"], "calls": len(s[CALLS[name]])} for p, s in files]


def merge_baseline(main: dict[str, Any], part: dict[str, Any]) -> dict[str, Any]:
    answers = main["answers"] + part["answers"]
    called = [a for a in answers if a["model_called"]]
    total = sum(a["cost_usd"] for a in answers)
    seconds = sum(a["retrieval_s"] + a["generation_s"] for a in answers)
    return main | {
        "date": max(main["date"], part["date"]),
        "question_ids": main["question_ids"] + part["question_ids"],
        "excluded_ids": sorted(set(main["excluded_ids"]) | set(part["excluded_ids"])),
        "answers": answers,
        "cost": {
            "total_usd": round(total, 6),
            "per_model_call_usd": round(total / len(called), 6),
            "mean_output_tokens": round(sum(a["output_tokens"] for a in called) / len(called), 1),
            "mean_latency_s": round(seconds / len(answers), 3),
        },
    }


def merge_critic(main: dict[str, Any], part: dict[str, Any]) -> dict[str, Any]:
    from llm_reliability.evals.critic_check import Check, summarize
    from llm_reliability.evals.run_loop_eval import verdict_from_dict

    checks = main["checks"] + part["checks"]
    rebuilt = [
        Check(
            **{k: v for k, v in c.items() if k not in ("verdict", "label")},
            verdict=verdict_from_dict(c["verdict"]),
        )
        for c in checks
    ]
    return main | {
        "date": max(main["date"], part["date"]),
        "summary": summarize(rebuilt),
        "checks": checks,
    }


def merge_loop(main: dict[str, Any], part: dict[str, Any]) -> dict[str, Any]:
    # Everything else in the file is worked out from the records by `--regrade`.
    return main | {
        "date": max(main["date"], part["date"]),
        "records": main["records"] + part["records"],
    }


MERGE = {
    "answers-baseline": merge_baseline,
    "critic-check": merge_critic,
    "answers-loop": merge_loop,
}


def main(argv: list[str] | None = None) -> int:
    from llm_reliability.evals import run_answer_eval, run_loop_eval

    parser = argparse.ArgumentParser(description="Fold one part's results into the main files.")
    parser.add_argument("part", choices=PARTS)
    parser.add_argument("--check", action="store_true", help="say whether it would work; no writes")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    settings = load_settings()

    paths = {name: paid_result(name).path(settings) for name in MERGE}
    parts = {name: part_path(path, args.part) for name, path in paths.items()}
    if missing := [p.name for p in parts.values() if not p.exists()]:
        raise SystemExit(f"not run yet: {missing}")
    if unfinished := [p.name for p in parts.values() if Journal(p).path.exists()]:
        raise SystemExit(f"still has a journal, so its run did not finish: {unfinished}")

    loaded = {
        name: (
            json.loads(paths[name].read_text("utf-8")),
            json.loads(parts[name].read_text("utf-8")),
        )
        for name in MERGE
    }
    found = [p for name, (a, b) in loaded.items() for p in problems(name, settings, a, b)]
    if found:
        print("not merged:\n  " + "\n  ".join(found))
        return 1
    if args.check:
        print("ready to merge: same settings, every answer finished, all current")
        return 0

    # In this order: the critic and the loop are fingerprinted with the first answers they
    # built on, read back from the file just written. The sources were all current above,
    # which is what makes a new fingerprint honest.
    for name, merge in MERGE.items():
        a, b = loaded[name]
        body = merge(a, b)
        body["merged_from"] = _provenance([(paths[name], a), (parts[name], b)], name)
        body["fingerprint"] = merged_fingerprint(name, settings, [], body, checked=True)
        paths[name].write_text(json.dumps(body, indent=2), encoding="utf-8")
        print(f"merged {parts[name].name} into {paths[name].name}")

    return run_answer_eval.main(["--regrade", "--quiet"]) or run_loop_eval.main(
        ["--regrade", "--quiet"]
    )


if __name__ == "__main__":
    sys.exit(main())
