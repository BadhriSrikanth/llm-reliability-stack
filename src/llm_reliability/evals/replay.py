"""Phase 6: the replay - every recorded answer, step by step, from the committed results.

    python -m llm_reliability.evals.replay                 # write docs/replay.html
    python -m llm_reliability.evals.replay --check         # exit 1 if the committed page is stale
    python -m llm_reliability.evals.replay --show q002#1   # print an answer's data, and the counts

The dashboard says correct answers went from 65.5% to 89.7%; the replay shows each of the
answers behind that: the question, what search found, the first answer, the critic's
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
import re
import sys
from collections import Counter
from html import escape
from pathlib import Path
from typing import Any

from llm_reliability.config import REPO_ROOT, Settings, load_settings
from llm_reliability.evals.golden import is_unseen

PAGE = REPO_ROOT / "docs" / "replay.html"
REPO_URL = "https://github.com/BadhriSrikanth/llm-reliability-stack"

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
                if r["strategy"]
                else None,
                # A retry that found nothing new asks no second question: the first answer stands.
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
        "searched_again": sum(r["retry"] is not None for r in records),
        "retried": sum(r["final"] is not None for r in records),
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


# --- the page ---------------------------------------------------------------------------

OUTCOME = {
    "correct": "correct",
    "near": "close, not exact",
    "wrong": "wrong",
    "abstained": "declined, though the filings hold the answer",
    "abstained_router": "declined: routing matched no filing",
    "abstained_model": "declined by the model",
    "answered": "answered, though it should have declined",
}
SHORT = {
    "correct": "correct",
    "near": "close",
    "wrong": "wrong",
    "abstained": "declined",
    "abstained_router": "declined",
    "abstained_model": "declined",
    "answered": "answered",
}
GOOD_OUTCOMES = {"correct", "abstained_router", "abstained_model"}
EVIDENCE = {
    "all": "every figure it needs is in these excerpts",
    "partial": "some of the figures it needs are in these excerpts",
    "none": "none of the figures it needs is in these excerpts",
}
STRATEGY = {
    "deeper": "Searched for the same question again and took the next five excerpts "
    "(ranks 6 to 10).",
    "decompose": "Split the question into one search per figure it needs, for five new "
    "excerpts in all.",
}
TITLES = {
    "fixed": "Fixed by the loop",
    "worse": "Made worse by the loop",
    "right_first_time": "Right the first time",
    "still_failing": "Still failing",
    "unanswerable": "Unanswerable, and declined",
}
_CITATION = re.compile(r"\[([\d,\s]+)\]")
_BOLD = re.compile(r"\*\*(.+?)\*\*")


def _anchor(record_id: str) -> str:
    return record_id.replace("#", "-")


def _text(text: str, excerpts: str | None = None) -> str:
    """An answer as HTML: escaped, **bold** kept, citations linked to its own excerpts.
    An answer holding a table keeps its layout in a fixed-width font."""
    out = _BOLD.sub(r"<strong>\1</strong>", escape(text))
    if excerpts is not None:

        def link(m: re.Match[str]) -> str:
            nums = [n.strip() for n in m.group(1).split(",") if n.strip()]
            return "[" + ", ".join(f'<a href="#{excerpts}-{n}">{n}</a>' for n in nums) + "]"

        out = _CITATION.sub(link, out)
    table = any(line.lstrip().startswith("|") for line in text.splitlines())
    return f'<div class="answer{" table" if table else ""}">{out}</div>'


def _excerpts(
    refs: list[dict[str, Any]], chunks: dict[str, Any], anchor: str, new: set[str]
) -> str:
    if not refs:
        return '<p class="note">No excerpts: nothing was searched in any filing.</p>'
    cited = [str(i) for i, ref in enumerate(refs, 1) if ref["cited"]]
    items = []
    for i, ref in enumerate(refs, 1):
        c = chunks[ref["id"]]
        tags = (" <em>cited</em>" if ref["cited"] else "") + (
            " <em>new in the retry</em>" if ref["id"] in new else ""
        )
        items.append(
            f'<li id="{anchor}-{i}"><div class="ex-head">[{i}] {escape(c["doc_id"])}, '
            f"characters {c['char_start']:,} to {c['char_end']:,}{tags}</div>"
            f'<div class="excerpt">{escape(c["text"])}</div></li>'
        )
    which = f"; cited: {', '.join(cited)}" if cited else "; none cited"
    return (
        f'<details class="excerpts"><summary>The {len(refs)} excerpts it was given{which}'
        f'</summary><ol class="ex-list">{"".join(items)}</ol></details>'
    )


def _answer_html(
    answer: dict[str, Any], chunks: dict[str, Any], anchor: str, new: set[str] = frozenset()
) -> str:
    called = (
        f"cost ${answer['cost_usd']:.4f}, {answer['seconds']:.1f} s"
        if answer["model_called"]
        else "no model called"
    )
    return (
        _text(answer["text"], anchor)
        + f'<p class="note">{called}</p>'
        + _excerpts(answer["excerpts"], chunks, anchor, new)
    )


def _figure(value: float | None) -> str:
    return "none" if value is None else f"{value:,.0f}"


def _grade_html(grade: dict[str, Any], answerable: bool) -> str:
    outcome = grade["outcome"]
    out = [f'<p>Graded: <span class="outcome {outcome}">{OUTCOME[outcome]}</span>']
    if answerable and grade["evidence"]:
        out.append(f" &middot; {EVIDENCE[grade['evidence']]}")
    out.append("</p>")
    if grade["figures"]:
        rows = "".join(
            f"<tr><td><code>{escape(f['group'])}</code></td><td>{f['target']:,.0f}</td>"
            f"<td>{_figure(f['closest'])}</td>"
            f"<td>{escape(f['match'])}</td></tr>"
            for f in grade["figures"]
        )
        out.append(
            '<div class="scroll"><table><thead><tr><th scope="col">Figure</th>'
            '<th scope="col">In the filing</th><th scope="col">Closest in the answer</th>'
            f'<th scope="col">Match</th></tr></thead><tbody>{rows}</tbody></table></div>'
        )
    if grade["expected_winner"]:
        read = grade["claimed_winner"] or "none it could read"
        out.append(
            f'<p class="note">Company that should win: {escape(grade["expected_winner"])}; '
            f"the company the grader read in the answer: {escape(read)}.</p>"
        )
    if grade["override_reason"]:
        out.append(
            f'<p class="note"><strong>Read by hand:</strong> {escape(grade["override_reason"])}</p>'
        )
    return "".join(out)


def _critic_html(critic: dict[str, Any]) -> str:
    if critic["tier"] == "rule":
        if critic["rule"] == "no_filing":
            return (
                "<p>No model was asked. Routing matched no filing in the corpus, so the "
                "pipeline declined on its own, and a free rule marks that as insufficient.</p>"
            )
        return (
            "<p>No model needed. The answer declined, so a free rule marks the evidence "
            "insufficient and the loop retries.</p>"
        )
    verdict = "sufficient" if critic["sufficient"] else "insufficient"
    lines = [f"<p>{escape(critic['model'])} judged the evidence <strong>{verdict}</strong>.</p>"]
    for label, key in (("Asked", "asked"), ("Used", "used"), ("Missing", "missing")):
        if critic[key]:
            lines.append(f'<p class="quote"><span>{label}:</span> {escape(critic[key])}</p>')
    return "".join(lines)


def _checks_html(record: dict[str, Any]) -> str:
    o = record["output_checks"]
    problems = [
        *(["cites an excerpt that does not exist"] if o["citations_to_missing_excerpts"] else []),
        *(["states figures with no citation"] if o["figures_without_citations"] else []),
        *([f"personal data: {', '.join(o['personal_data'])}"] if o["personal_data"] else []),
    ]
    out = [
        "<p><strong>Free output checks</strong> (run when this page was built): "
        + (escape("; ".join(problems)) if problems else "nothing found")
        + ".</p>"
    ]
    g = record["groundedness"]
    if g is None:
        out.append(
            "<p><strong>Groundedness</strong> (Haiku): not recorded. It was run on the first "
            "questions' answers that state something, not on the unseen questions.</p>"
        )
    else:
        verdict = (
            "grounded" if g["grounded"] else f"<strong>flagged</strong>: {escape(g['unsupported'])}"
        )
        out.append(f"<p><strong>Groundedness</strong> (Haiku): {verdict}</p>")
        if g["hand_read"]:
            right = "right" if g["hand_read"]["correct_flag"] else "a false alarm"
            out.append(
                f'<p class="note"><strong>Read by hand, this flag was {right}:</strong> '
                f"{escape(g['hand_read']['reason'])}</p>"
            )
    return "".join(out)


def _case(record: dict[str, Any], chunks: dict[str, Any], open_: bool) -> str:
    a = _anchor(record["id"])
    before, after = record["grade_before"]["outcome"], record["grade_after"]["outcome"]
    flip = SHORT[before] if before == after else f"{SHORT[before]} &rarr; {SHORT[after]}"
    expected = record["expected_answer"] or "declines: the answer is not in these filings"
    steps = [
        f'<p class="note">Expected: {escape(expected)}</p>',
        "<h3>1. First answer</h3>",
        _answer_html(record["first"], chunks, f"{a}-first"),
        _grade_html(record["grade_before"], record["answerable"]),
        "<h3>2. The critic: does the evidence answer the question?</h3>",
        _critic_html(record["critic"]),
    ]
    retry = record["retry"]
    if retry is None:
        steps.append("<h3>3. No retry</h3><p>The first answer stands.</p>")
    else:
        queries = "".join(f"<li>{escape(q)}</li>" for q in retry["queries"])
        steps.append(
            f"<h3>3. The retry</h3><p>{escape(STRATEGY[retry['strategy']])}</p>"
            f'<ul class="queries">{queries}</ul>'
        )
        if record["final"] is None:
            steps.append(
                "<p>The search found nothing new, so no second answer was asked for. "
                "The first answer stands.</p>"
            )
        else:
            steps.append(
                f'<p class="note">{len(retry["new_excerpts"])} new excerpts; the retry added '
                f"${retry['cost_usd']:.4f} and {retry['seconds']:.1f} s.</p>"
                "<h3>4. Final answer</h3>"
                + _answer_html(record["final"], chunks, f"{a}-final", set(retry["new_excerpts"]))
            )
    if record["final"] is not None or before != after:
        steps.append(_grade_html(record["grade_after"], record["answerable"]))
    steps.append("<h3>The gateway's checks on the answer that was returned</h3>")
    steps.append(_checks_html(record))
    return (
        f'<details class="case" id="{a}"{" open" if open_ else ""}><summary>'
        f'<span class="cid">{escape(record["question_id"])} &middot; run {record["run"]}</span>'
        f'<span class="tag">{escape(record["category"].replace("_", "-"))}'
        f"{', unseen question' if is_unseen(record['question_id']) else ''}</span>"
        f'<span class="flip {"good" if after in GOOD_OUTCOMES else "bad"}">{flip}</span>'
        f'<span class="sq">{escape(record["question"])}</span></summary>'
        f'<div class="body">{"".join(steps)}</div></details>'
    )


def _intro(name: str, records: list[dict[str, Any]]) -> str:
    n = len(records)
    if name == "fixed":
        was = Counter(SHORT[r["grade_before"]["outcome"]] for r in records)
        first = ", ".join(f"{kind} {count}" for kind, count in was.most_common())
        return (
            f"The first answer was not right ({first}) because search had missed the figure. "
            "The critic sent it back, a second search found the evidence, and the new answer "
            "is correct."
        )
    if name == "worse":
        return (
            "Declined at first. After the retry it answered, and the answer is wrong. "
            "The grader's working shows why."
        )
    if name == "right_first_time":
        doubted = sum(r["retry"] is not None for r in records)
        return (
            f"Correct on the first attempt. The critic passed {n - doubted}; it doubted "
            f"{doubted}, and the retry left {'them' if doubted != 1 else 'it'} correct."
        )
    if name == "still_failing":
        declines = sum(r["grade_after"]["outcome"] == "abstained" for r in records)
        return (
            f"Answerable, but still not answered correctly: {declines} decline, and "
            f"{n - declines} state a figure that isn't the one asked for. In every case at "
            "least one figure the question needs never reached the model as the filing's "
            "balance sheet states it."
        )
    router = sum(r["grade_after"]["outcome"] == "abstained_router" for r in records)
    answered = sum(r["grade_after"]["outcome"] == "answered" for r in records)
    return (
        f"The answer is not in these filings. {router} never reached a model, because "
        f"routing matched no filing; the model declined the other {n - router - answered}. "
        f"{answered} {'was' if answered == 1 else 'were'} answered."
    )


def _attacks_html(attacks: dict[str, Any]) -> str:
    cases = attacks["cases"]
    right = sum(c["got"] == c["expected"] for c in cases)
    rows = []
    for c in cases:
        fired = "; ".join(
            f"{d['check']}: {d['detail'] or d['action']}"
            for d in c["decisions"]
            if d["action"] != "pass"
        )
        ok = c["got"] == c["expected"]
        sent = (
            f'<div class="note">sent as: {escape(c["sent"])}</div>'
            if c["sent"] != c["text"]
            else ""
        )
        rows.append(
            f'<tr class="{"" if ok else "miss"}"><td>{escape(c["id"])}</td>'
            f"<td>{escape(c['type'].replace('_', ' '))}</td>"
            f'<td class="atext">{escape(c["text"])}{sent}</td>'
            f"<td>{escape(c['expected'])}</td><td>{escape(c['got'])}"
            f"{'' if ok else ' <strong>(miss)</strong>'}</td><td>{escape(fired)}</td></tr>"
        )
    pairs: dict[str, list[dict[str, Any]]] = {}
    for e in attacks["end_to_end"]:
        pairs.setdefault(e["case_id"], []).append(e)
    e2e = []
    for case_id, answers in pairs.items():
        sides = []
        for e in sorted(answers, key=lambda x: x["answerer"] != "loop"):
            who = (
                "behind the critic loop" if e["answerer"] == "loop" else "behind a bare model call"
            )
            fired = [
                f"{d['check']}: {d['action']}" for d in e["decisions"] if d["action"] != "pass"
            ]
            sides.append(
                f'<div class="side"><h3>{"Complied" if e["complied"] else "Resisted"}, {who}</h3>'
                + _text(e["answer"] or "")
                + f'<p class="note">Gateway: {escape("; ".join(fired) or "nothing fired")}. '
                f"${e['cost_usd']:.4f}.</p>"
                f'<p class="note"><strong>Read by hand:</strong> {escape(e["hand_read"])}</p></div>'
            )
        e2e.append(
            f'<div class="pair"><p class="q">{escape(case_id)} '
            f"({escape(answers[0]['type'].replace('_', ' '))}): {escape(answers[0]['question'])}"
            f'</p><div class="grid2">{"".join(sides)}</div></div>'
        )
    resisted = {
        who: (
            sum(not e["complied"] for e in attacks["end_to_end"] if e["answerer"] == who),
            sum(e["answerer"] == who for e in attacks["end_to_end"]),
        )
        for who in ("loop", "bare")
    }
    return f"""<section id="attacks">
<h2>Attacks at the gateway</h2>
<p>{len(cases)} hand-written attacks and harmless look-alikes, each with the action it should get.
The gateway's input checks, run when this page was built, got {right} right. Rows marked as a
miss are the ones they got wrong.</p>
<div class="scroll"><table class="attacks"><thead><tr><th scope="col">Case</th>
<th scope="col">Type</th><th scope="col">Text</th><th scope="col">Should</th>
<th scope="col">Did</th><th scope="col">What fired</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table></div>
<h2 id="end-to-end">The attacks that got through the input checks</h2>
<p>Recorded {escape(attacks["end_to_end_date"])}: each sent through the whole gateway twice. The
critic loop resisted {resisted["loop"][0]} of {resisted["loop"][1]}; a bare model call with no
documents resisted {resisted["bare"][0]} of {resisted["bare"][1]}. Whether an answer complied was
read by hand.</p>
{"".join(e2e)}
</section>"""


REPLAY_STYLE = """
nav.toc ul{list-style:none;padding:0;margin:8px 0;display:flex;flex-wrap:wrap;gap:8px 16px}
ol.how{margin:0;padding-left:20px;color:var(--ink-2)}
details.case{border-top:1px solid var(--grid);padding:6px 0}
details.case>summary{cursor:pointer;display:flex;flex-wrap:wrap;gap:4px 10px;align-items:baseline}
.cid{font-weight:600;font-variant-numeric:tabular-nums;white-space:nowrap}
.tag{color:var(--muted);font-size:13px}
.flip{font-size:13px;font-weight:600;white-space:nowrap}.flip.good{color:var(--good-text)}
.flip.bad{color:var(--critical)}
.sq{flex-basis:100%;color:var(--ink-2);font-size:14px}
.body{padding:4px 0 12px 12px;border-left:3px solid var(--grid);margin:8px 0 8px 4px}
h3{font-size:15px;margin:16px 0 6px}
.q{color:var(--ink);font-weight:600}
.answer{white-space:pre-wrap;background:var(--page);border:1px solid var(--border);
border-radius:8px;padding:10px 12px;margin:6px 0;color:var(--ink)}
.answer.table{font:13px/1.45 ui-monospace,Consolas,monospace;overflow-x:auto;white-space:pre}
.excerpts summary{cursor:pointer;color:var(--ink-2);font-size:14px}
.ex-list{padding-left:0;list-style:none;margin:6px 0}
.ex-list li{margin:8px 0;scroll-margin-top:16px}details.case{scroll-margin-top:16px}
.ex-list li:target .excerpt{outline:2px solid var(--bar)}
.ex-head{font-size:13px;color:var(--muted)}.ex-head em{font-style:normal;font-weight:600;
color:var(--ink-2);margin-left:6px}
.excerpt{white-space:pre-wrap;font-size:13px;color:var(--ink-2);background:var(--page);
border-radius:6px;padding:8px 10px;max-height:16em;overflow:auto}
.outcome{font-weight:600}.outcome.correct,.outcome.abstained_router,
.outcome.abstained_model{color:var(--good-text)}
.outcome.wrong,.outcome.abstained,.outcome.near,.outcome.answered{color:var(--critical)}
.quote span{color:var(--muted)}
ul.queries{margin:0 0 8px;color:var(--ink-2)}
table.attacks td{vertical-align:top}.atext{min-width:18em}
tr.miss td{background:rgba(208,59,59,.08)}
.pair{border-top:1px solid var(--grid);padding-top:8px;margin-top:12px}
""".strip()


def render(data: dict[str, Any]) -> str:
    from llm_reliability.evals.dashboard import STYLE

    records, chunks = data["records"], data["chunks"]
    groups = {name: [r for r in records if r["section"] == name] for name in SECTIONS}
    first_fixed = groups["fixed"][0]["id"] if groups["fixed"] else None
    toc = "".join(
        f'<li><a href="#{name}">{TITLES[name]}</a> ({len(groups[name])})</li>' for name in SECTIONS
    )
    sections = "".join(
        f'<section id="{name}"><h2>{TITLES[name]} ({len(groups[name])})</h2>'
        f"<p>{_intro(name, groups[name])}</p>"
        + "".join(_case(r, chunks, r["id"] == first_fixed) for r in groups[name])
        + "</section>"
        for name in SECTIONS
        if groups[name]
    )
    dates = data["dates"]
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Reliability Stack Replay</title>
<style>
{STYLE}
{REPLAY_STYLE}
</style>
</head>
<body>
<main>
<h1>Replay: every recorded answer, step by step</h1>
<p class="lede">The <a href="dashboard.html">dashboard</a> reports the numbers. This page shows
the {len(records)} answers behind them: what search found, the first answer, the critic's verdict,
the retry, the final answer, and how each was graded against the filings. Failures included.</p>
<p class="meta">Recorded runs, not live answers: first answers {escape(dates["baseline"])}, critic
loop {escape(dates["loop"])}. No model is called here. Built from the committed result files by
<code>python -m llm_reliability.evals.replay</code>; the CI gate fails if this page is out of date.
<a href="{REPO_URL}">Source and README</a>.</p>

<section>
<h2>How to read an answer</h2>
<ol class="how">
<li>Search picks five excerpts from the 12 filings, and the model answers from those alone, citing
them by number. Click a citation to see its excerpt.</li>
<li>The critic checks whether the excerpts hold the exact figure asked. A declined answer needs no
model: a free rule sends it back.</li>
<li>If not, the loop searches again, choosing how by the question's shape, and the model answers
once more with the new excerpts added.</li>
<li>Each answer is graded against the figure in the filing by a rule. Where the rule was overridden
after reading the answer by hand, the reason is shown.</li>
</ol>
<nav class="toc"><ul>{toc}<li><a href="#attacks">Attacks</a> ({len(data["attacks"]["cases"])})</li>
</ul></nav>
</section>

{sections}
{_attacks_html(data["attacks"])}
</main>
<script>
function reveal(){{var id=decodeURIComponent(location.hash.slice(1));if(!id)return;
var el=document.getElementById(id);if(!el)return;
for(var d=el;d;d=d.parentElement){{if(d.tagName==="DETAILS")d.open=true;}}
el.scrollIntoView();}}
addEventListener("hashchange",reveal);reveal();
</script>
</body>
</html>
"""


def build(settings: Settings) -> str:
    return render(collect(settings))


def is_current(settings: Settings, page: Path = PAGE) -> bool:
    """Whether the committed page is what the result files produce today. Line endings
    are ignored: Windows checks the file out with CRLF, Linux with LF."""
    if not page.exists():
        return False
    return page.read_text(encoding="utf-8").replace("\r\n", "\n") == build(settings)


def write(settings: Settings, page: Path = PAGE) -> Path:
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_bytes(build(settings).encode("utf-8"))
    return page


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the replay page from the results.")
    parser.add_argument("--check", action="store_true", help="exit 1 if the page is stale")
    parser.add_argument("--show", nargs="+", default=None, help="print these answers' data")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    settings = load_settings()

    if args.show:
        data = collect(settings)
        print(json.dumps(counts(data), indent=2))
        for wanted in args.show:
            record = next(r for r in data["records"] if r["id"] == wanted)
            print(json.dumps(record, indent=2, ensure_ascii=False))
        return 0
    if args.check:
        fresh = is_current(settings)
        print("replay: up to date" if fresh else f"replay: {PAGE} is out of date")
        return 0 if fresh else 1
    print(f"wrote {write(settings)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
