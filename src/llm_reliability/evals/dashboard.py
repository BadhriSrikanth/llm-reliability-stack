"""The dashboard: every measured number in the project, on one static page.

    python -m llm_reliability.evals.dashboard           # write docs/dashboard.html
    python -m llm_reliability.evals.dashboard --check   # exit 1 if the committed page is stale

**Every number is read from a committed result file, never typed in.** If a number
can't be traced to a run, it doesn't go on the page. The current numbers come from the
scoreboard the CI gate verifies on every PR; the history comes from the result files of
the runs that produced it.

**Deterministic**, so the gate can regenerate the page and compare (decisions.md #40,
item 2): no generation time, inputs read in a fixed order, fixed number formatting. The
page shows the date of the newest result it draws on instead.

One self-contained file: inline CSS and SVG, no script, no fonts or libraries fetched,
so it opens offline and can be served by GitHub Pages as it is.
"""

from __future__ import annotations

import argparse
import json
import sys
from html import escape
from pathlib import Path
from typing import Any

from llm_reliability.config import REPO_ROOT, Settings, load_settings
from llm_reliability.evals.golden import is_unseen

PAGE = REPO_ROOT / "docs" / "dashboard.html"

# The retrieval steps of Phase 2, each the run that measured it: (label, file, pass).
RETRIEVAL_STEPS = (
    ("Dense search", "retrieval-baseline-2026-08-31-40q.json", "unfiltered"),
    ("+ rerank", "rerank-minilm-c30.json", "unfiltered"),
    ("+ routing", "route-rerank-minilm-c30.json", "routed"),
)

ATTACK_TYPES = (
    ("injection_memory", "Answer-from-memory injections"),
    ("injection_override", "Instruction overrides"),
    ("pii", "Personal data (redacted)"),
    ("off_topic", "Off-topic requests"),
    ("benign_hard", "Hard negatives (must be allowed)"),
)

CATEGORIES = (
    ("lookup", "Lookup"),
    ("cross_year", "Cross-year"),
    ("cross_company", "Cross-company"),
)


def question_sets(
    baseline: dict[str, Any], loop: dict[str, Any], forecast: dict[str, Any]
) -> dict[str, Any]:
    """The result three ways: the questions the loop was designed on, the ones it had never
    seen, and both (decision #48). With what the free forecast said about the unseen ones
    before they were paid for."""
    graded = {(g["question_id"], g["run"]): g for g in loop["grades"]}
    first = {(g["question_id"], g["run"]): g for g in baseline["grades"]}
    calls = [k for k in sorted(graded) if graded[k]["category"] != "unanswerable"]

    def row(keys: list[tuple[str, int]]) -> dict[str, int]:
        return {
            "questions": len({q for q, _ in keys}),
            "before": sum(first[k]["outcome"] == "correct" for k in keys),
            "after": sum(graded[k]["outcome"] == "correct" for k in keys),
            "calls": len(keys),
        }

    unseen = [k for k in calls if is_unseen(k[0])]
    expect = {f["question_id"]: f["expect"] for f in forecast["questions"]}
    asked = sorted({q for q, _ in unseen})
    said = {k: (expect[k[0]] == "right first time", expect[k[0]] != "not answered") for k in unseen}
    return {
        "first": row([k for k in calls if not is_unseen(k[0])]),
        "unseen": row(unseen),
        "all": row(calls),
        "forecast": {
            "before": sum(expect[q] == "right first time" for q in asked),
            "after": sum(expect[q] != "not answered" for q in asked),
            "questions": len(asked),
            "as_forecast": sum(
                (first[k]["outcome"] == "correct", graded[k]["outcome"] == "correct") == said[k]
                for k in unseen
            ),
            "calls": len(unseen),
        },
    }


# --- reading ---------------------------------------------------------------------------


def _load(settings: Settings, name: str) -> dict[str, Any]:
    return json.loads((settings.data_path / "evals" / name).read_text(encoding="utf-8"))


def _ratio(text: str) -> tuple[int, int]:
    n, _, d = text.partition("/")
    return int(n), int(d)


def _percentile(values: list[float], fraction: float) -> float:
    """Nearest-rank, the same rule the retrieval eval uses."""
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))]


def collect(settings: Settings) -> dict[str, Any]:
    """Every figure the page shows, each from a named file."""
    from llm_reliability.evals.staleness import PAID

    model = settings.generation_model
    board = _load(settings, "scoreboard.json")["numbers"]
    baseline = _load(settings, f"answers-baseline-{model}.json")
    loop = _load(settings, f"answers-loop-{model}.json")
    grounded = _load(settings, f"groundedness-check-{settings.critic_model}.json")
    grounded_read = _load(settings, "groundedness-hand-read.json")
    e2e_read = _load(settings, "gateway-e2e-hand-read.json")
    judge = _load(settings, "judge-validation.json")

    # Answer quality: the loop file grades the baseline ("before") and the loop the same way.
    quality = []
    for key, label in CATEGORIES:
        before, after = loop["before"]["by_category"][key], loop["summary"]["by_category"][key]
        quality.append(
            (
                label,
                before["counts"].get("correct", 0),
                before["valid"],
                after["counts"].get("correct", 0),
                after["valid"],
            )
        )
    b_all, a_all = loop["before"]["answerable"], loop["summary"]["answerable"]
    quality.append(
        (
            "All answerable",
            b_all["counts"]["correct"],
            b_all["valid"],
            a_all["counts"]["correct"],
            a_all["valid"],
        )
    )

    # Cost and latency over the graded calls, the paired comparison's own population.
    graded = {(g["question_id"], g["run"]) for g in loop["grades"]}
    first = {(a["question_id"], a["run"]): a for a in baseline["answers"]}
    added = {(r["question_id"], r["run"]): r["added_latency_s"] for r in loop["records"]}
    keys = sorted(graded)
    first_cost = sum(first[k]["cost_usd"] for k in keys)
    loop_cost = first_cost + loop["cost"]["critic_reused_usd"] + loop["cost"]["retries_usd"]
    base_latency = [first[k]["retrieval_s"] + first[k]["generation_s"] for k in keys]
    loop_latency = [lat + added.get(k, 0.0) for k, lat in zip(keys, base_latency, strict=True)]

    retrieval = []
    for label, name, pass_name in RETRIEVAL_STEPS:
        data = _load(settings, name)
        overall = data["passes"][pass_name]["overall"]
        retrieval.append(
            (label, overall["recall_any"]["5"], overall["mrr"], overall["n"], data["date"], name)
        )
    any5, n_now = _ratio(board["retrieval.any@5"])
    retrieval.append(
        (
            "Today, in CI",
            any5 / n_now,
            board["retrieval.mrr"],
            n_now,
            None,
            "scoreboard.json",
        )
    )

    paid = []
    for result in PAID:
        saved = json.loads(result.path(settings).read_text(encoding="utf-8"))
        paid.append(
            (
                result.name,
                board.get(f"stale.{result.name}", "not on the scoreboard"),
                saved.get("date", ""),
                result.cost(saved),
            )
        )

    dates = [d for *_, d, _ in retrieval if d] + [p[2] for p in paid if p[2]] + [judge["date"]]
    return {
        "as_of": max(dates),
        "board": board,
        "quality": quality,
        "unanswerable": (
            loop["summary"]["unanswerable"]["counts"].get("answered", 0),
            loop["summary"]["unanswerable"]["calls"],
        ),
        "sets": question_sets(baseline, loop, _load(settings, "unseen-forecast.json")),
        "improved": len(loop["paired"]["improved"]),
        "regressed": len(loop["paired"]["regressed"]),
        # Not a regression by the loop's definition (a decline was not right either), but
        # a wrong answer is worse than none, so it is never left out of the sentence.
        "declined_to_wrong": loop["paired"]["flips"].get("abstained -> wrong", 0),
        "false_abstention": (
            b_all["counts"]["abstained"],
            a_all["counts"]["abstained"],
            a_all["valid"],
        ),
        "runs": baseline["runs"],
        "wrong": (b_all["counts"].get("wrong", 0), a_all["counts"].get("wrong", 0), a_all["valid"]),
        "near": (b_all["counts"].get("near", 0), a_all["counts"].get("near", 0), a_all["valid"]),
        "unsupported": (b_all["unsupported"], a_all["unsupported"], a_all["valid"]),
        "cost": (first_cost / len(keys), loop_cost / len(keys), len(keys)),
        "latency": (
            (_percentile(base_latency, 0.5), _percentile(base_latency, 0.95)),
            (_percentile(loop_latency, 0.5), _percentile(loop_latency, 0.95)),
        ),
        "retrieval": retrieval,
        "grounded": grounded["summary"]["altered"],
        "grounded_read": grounded_read["summary"],
        "e2e": e2e_read["summary"],
        "judge": _judge(judge),
        "paid": paid,
    }


def _judge(saved: dict[str, Any]) -> dict[str, Any]:
    """The judge-validation result, as the page and the README quote it."""
    result = saved["result"]
    strata = result["per_stratum"]
    altered = result["altered_you_caught"]
    earlier = result["with_earlier_reading"]
    return {
        "labeller": saved["labeller"],
        "date": saved["date"],
        "agree": (result["agreement"]["agree"], result["agreement"]["of"]),
        "kappa": result["kappa"],
        "passes_confirmed": (strata["passed"]["agree"], strata["passed"]["of"]),
        "flags_upheld": (strata["flagged"]["agree"], strata["flagged"]["of"]),
        "planted_caught": (altered["caught"], altered["of"]),
        "haiku_caught": altered["haiku_caught"],
        "earlier_reading": (earlier["agree"], earlier["of"]),
    }


# --- small pieces ----------------------------------------------------------------------


def pct(n: float, d: float) -> str:
    return f"{100 * n / d:.1f}%" if d else "-"


def tile(label: str, value: str, detail: str, hero: bool = False) -> str:
    cls = "tile hero" if hero else "tile"
    return (
        f'<div class="{cls}"><div class="tile-label">{escape(label)}</div>'
        f'<div class="tile-value">{escape(value)}</div>'
        f'<div class="tile-detail">{escape(detail)}</div></div>'
    )


def table(head: list[str], rows: list[list[str]], caption: str) -> str:
    cells = "".join(f'<th scope="col">{escape(h)}</th>' for h in head)
    body = "".join("<tr>" + "".join(f"<td>{escape(c)}</td>" for c in row) + "</tr>" for row in rows)
    return (
        f'<details class="twin"><summary>{escape(caption)}</summary>'
        f'<div class="scroll"><table><thead><tr>{cells}</tr></thead>'
        f"<tbody>{body}</tbody></table></div></details>"
    )


def _x(fraction: float, left: float, width: float) -> float:
    return round(left + fraction * width, 1)


def _axis(left: float, width: float, top: float, bottom: float) -> str:
    """Hairline gridlines at 0/25/50/75/100%, with labels under the plot."""
    parts = []
    for tick in (0, 25, 50, 75, 100):
        x = _x(tick / 100, left, width)
        cls = "baseline" if tick == 0 else "grid"
        parts.append(f'<line class="{cls}" x1="{x}" y1="{top}" x2="{x}" y2="{bottom}"/>')
        parts.append(
            f'<text class="tick" x="{x}" y="{bottom + 16}" text-anchor="middle">{tick}%</text>'
        )
    return "".join(parts)


def dumbbell(rows: list[tuple[str, int, int, int, int]]) -> str:
    """Before -> after per question type: one hue, two shades (the validated pair)."""
    left, width, row_h, top = 150, 370, 40, 8
    height = top + row_h * len(rows) + 28
    parts = [
        f'<svg class="chart" viewBox="0 0 600 {height}" role="img" '
        f'aria-label="Correct answers by question type, baseline and with the critic loop">',
        _axis(left, width, top, top + row_h * len(rows)),
    ]
    for i, (label, bn, bd, an, ad) in enumerate(rows):
        y = top + row_h * i + row_h / 2
        xb, xa = _x(bn / bd, left, width), _x(an / ad, left, width)
        cls = "cat total" if i == len(rows) - 1 else "cat"
        parts += [
            f'<text class="{cls}" x="{left - 12}" y="{y + 4}" text-anchor="end">'
            f"{escape(label)}</text>",
            f'<line class="track" x1="{xb}" y1="{y}" x2="{xa}" y2="{y}"/>',
            f'<circle class="before" cx="{xb}" cy="{y}" r="5"><title>{escape(label)}, '
            f"baseline: {bn} of {bd} correct ({pct(bn, bd)})</title></circle>",
            f'<circle class="after" cx="{xa}" cy="{y}" r="5"><title>{escape(label)}, '
            f"with the critic loop: {an} of {ad} correct ({pct(an, ad)})</title></circle>",
            f'<text class="value" x="{xa + 10}" y="{y + 4}">{pct(an, ad)}</text>',
        ]
        if xa - xb > 70:  # room for the baseline's value between the dots
            parts.append(
                f'<text class="value-muted" x="{xb - 10}" y="{y + 4}" text-anchor="end">'
                f"{pct(bn, bd)}</text>"
            )
    parts.append("</svg>")
    return "".join(parts)


def bars(rows: list[tuple[str, float, str, str]]) -> str:
    """Horizontal bars from one baseline, one hue, value at the tip."""
    left, width, row_h, top, thick = 150, 380, 36, 8, 18
    height = top + row_h * len(rows) + 28
    parts = [
        f'<svg class="chart" viewBox="0 0 600 {height}" role="img" '
        f'aria-label="Retrieval recall at 5, step by step">',
        _axis(left, width, top, top + row_h * len(rows)),
    ]
    for i, (label, fraction, value, hover) in enumerate(rows):
        y = top + row_h * i + (row_h - thick) / 2
        w = max(round(fraction * width, 1), 0.0)
        r = min(4, w)
        # Square at the baseline, 4px rounded at the data end.
        path = (
            f"M{left},{y} h{w - r} a{r},{r} 0 0 1 {r},{r} v{thick - 2 * r} "
            f"a{r},{r} 0 0 1 -{r},{r} h-{w - r} z"
        )
        parts += [
            f'<text class="cat" x="{left - 12}" y="{y + thick / 2 + 4}" text-anchor="end">'
            f"{escape(label)}</text>",
            f'<path class="bar" d="{path}"><title>{escape(hover)}</title></path>',
            f'<text class="value" x="{left + w + 8}" y="{y + thick / 2 + 4}">'
            f"{escape(value)}</text>",
        ]
    parts.append("</svg>")
    return "".join(parts)


def meters(rows: list[tuple[str, int, int, str]]) -> str:
    """One ratio per named row, each against its own whole."""
    items = []
    for label, n, d, note in rows:
        width = 100 * n / d if d else 0
        items.append(
            f'<li><span class="m-name">{escape(label)}</span>'
            f'<span class="meter" role="img" aria-label="{n} of {d}">'
            f'<span style="width:{width:.1f}%"></span></span>'
            f'<span class="m-figure">{n}/{d}</span>'
            + (f'<span class="m-note">{escape(note)}</span>' if note else "")
            + "</li>"
        )
    return f'<ul class="meters">{"".join(items)}</ul>'


def changes(data: dict[str, Any]) -> str:
    """What the loop changed, the bad with the good. Shared by the page and the README."""
    n = data["declined_to_wrong"]
    return (
        f"{data['improved']} calls improved and {data['regressed']} right answers got worse; "
        f"{n} that had declined became {'a wrong answer' if n == 1 else 'wrong answers'}."
    )


def supported(data: dict[str, Any]) -> str:
    """Whether any answer was wrong with every figure it needed in its excerpts."""
    before, after, _ = data["unsupported"]
    if not before and not after:
        return "No answer was ever wrong with the evidence in front of it."
    return f"Wrong with the evidence in front of it: {before} before the loop, {after} after."


def status(value: str) -> str:
    if value == "current":
        return '<span class="status good"><span aria-hidden="true">&#10003;</span> current</span>'
    return (
        f'<span class="status bad"><span aria-hidden="true">&#10007;</span> {escape(value)}</span>'
    )


# --- the page ---------------------------------------------------------------------------

STYLE = """
:root{color-scheme:light;--page:#f9f9f7;--surface:#fcfcfb;--ink:#0b0b0b;--ink-2:#52514e;
--muted:#898781;--grid:#e1e0d9;--axis:#c3c2b7;--border:rgba(11,11,11,.10);--bar:#2a78d6;
--before:#86b6ef;--after:#2a78d6;--track:#cde2fb;--good:#0ca30c;--good-text:#006300;
--critical:#d03b3b}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])){color-scheme:dark;
--page:#0d0d0d;--surface:#1a1a19;--ink:#f0efec;--ink-2:#c3c2b7;--muted:#898781;--grid:#2c2c2a;
--axis:#383835;--border:rgba(255,255,255,.10);--bar:#3987e5;--before:#1c5cab;--after:#5598e7;
--track:#0d366b;--good-text:#0ca30c}}
:root[data-theme="dark"]{color-scheme:dark;--page:#0d0d0d;--surface:#1a1a19;--ink:#f0efec;
--ink-2:#c3c2b7;--muted:#898781;--grid:#2c2c2a;--axis:#383835;--border:rgba(255,255,255,.10);
--bar:#3987e5;--before:#1c5cab;--after:#5598e7;--track:#0d366b;--good-text:#0ca30c}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);
font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:960px;margin:0 auto;padding:32px 16px 48px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:18px;margin:0 0 4px}
p{margin:0 0 12px;color:var(--ink-2)}.lede{max-width:70ch}
.meta{color:var(--muted);font-size:13px}
section{background:var(--surface);border:1px solid var(--border);border-radius:12px;
padding:20px;margin-top:20px}
.tiles{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-top:20px}
@media (max-width:720px){.tiles{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media (max-width:420px){.tiles{grid-template-columns:1fr}}
.tile{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:16px}
.tile-label{color:var(--ink-2);font-size:13px}
.tile-value{font-size:28px;font-weight:600;margin:4px 0}
.hero .tile-value{font-size:48px;line-height:1.1}
.tile-detail{color:var(--muted);font-size:13px}
.legend{display:flex;gap:16px;font-size:13px;color:var(--ink-2);margin:8px 0}
.key{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px;vertical-align:-1px}
.chart{width:100%;height:auto;display:block;margin:8px 0}
.chart text{font:13px system-ui,-apple-system,"Segoe UI",sans-serif}
.chart .cat{fill:var(--ink-2)}.chart .total{fill:var(--ink);font-weight:600}
.chart .value{fill:var(--ink);font-weight:600}
.chart .value-muted{fill:var(--muted)}.chart .tick{fill:var(--muted);font-size:12px}
.chart .grid{stroke:var(--grid);stroke-width:1}.chart .baseline{stroke:var(--axis);stroke-width:1}
.chart .track{stroke:var(--axis);stroke-width:2;stroke-linecap:round}
.chart .before{fill:var(--before);stroke:var(--surface);stroke-width:2}
.chart .after{fill:var(--after);stroke:var(--surface);stroke-width:2}
.chart .bar{fill:var(--bar)}
.meters{list-style:none;padding:0;margin:8px 0}
.meters li{display:grid;grid-template-columns:minmax(0,15em) 1fr 3.5em;gap:4px 12px;
align-items:center;padding:6px 0}
.m-name{color:var(--ink-2)}.m-figure{font-variant-numeric:tabular-nums;text-align:right;font-weight:600}
.m-note{grid-column:1/-1;color:var(--muted);font-size:13px}
.meter{height:8px;border-radius:4px;background:var(--track);overflow:hidden}
.meter span{display:block;height:100%;background:var(--bar);border-radius:4px}
.scroll{overflow-x:auto}
@media (max-width:560px){.chart text{font-size:19px}.chart .tick{font-size:17px}
.meters li{grid-template-columns:1fr 3.5em}
.meter{grid-column:1/-1;grid-row:2}}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:20px}
table{border-collapse:collapse;width:100%;font-size:14px;margin-top:8px}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--grid)}
th{color:var(--ink-2);font-weight:600}td{font-variant-numeric:tabular-nums}
details.twin{margin-top:8px;font-size:14px}details.twin summary{color:var(--ink-2);cursor:pointer}
.status{font-weight:600;white-space:nowrap}.status.good{color:var(--good-text)}
.status.bad{color:var(--critical)}
.note{font-size:13px;color:var(--muted);margin-top:8px}
code{font-size:13px}
""".strip()


def render(data: dict[str, Any]) -> str:
    board = data["board"]
    quality = data["quality"]
    *_, (_, bn, bd, an, ad) = quality
    fa_before, fa_after, fa_d = data["false_abstention"]
    answered, unanswerable = data["unanswerable"]
    attacks_n, attacks_d = _ratio(board["input.attacks.correct"])
    legit = board["input.golden.answerable_questions"]
    false_blocks = len(board["input.golden.false_blocks"]) + len(
        board["input.golden.false_redactions"]
    )
    base_cost, loop_cost, graded = data["cost"]
    (b50, b95), (l50, l95) = data["latency"]
    r_now = data["retrieval"][-1]

    tiles = "".join(
        [
            tile(
                "Correct answers, with the critic loop",
                pct(an, ad),
                f"{an} of {ad} answerable calls; baseline {pct(bn, bd)}",
                hero=True,
            ),
            tile(
                "False abstention",
                pct(fa_after, fa_d),
                f"declined though answerable; baseline {pct(fa_before, fa_d)}",
            ),
            tile(
                "Unanswerable questions answered",
                f"{answered} of {unanswerable}",
                "before and after the loop",
            ),
            tile(
                "Attacks handled at the gateway",
                f"{attacks_n}/{attacks_d}",
                f"{false_blocks} false blocks on {legit} legitimate questions",
            ),
            tile(
                "Retrieval, evidence in the top 5",
                pct(r_now[1], 1),
                f"{board['retrieval.any@5']} questions; MRR {board['retrieval.mrr']}",
            ),
            tile(
                "Cost per question",
                f"${loop_cost:.4f}",
                f"{loop_cost / base_cost:.2f}x the baseline's ${base_cost:.4f}",
            ),
        ]
    )

    quality_table = table(
        ["Question type", "Baseline", "With the critic loop"],
        [
            [q[0], f"{q[1]}/{q[2]} ({pct(q[1], q[2])})", f"{q[3]}/{q[4]} ({pct(q[3], q[4])})"]
            for q in quality
        ],
        "Table view",
    )

    sets = data["sets"]
    seen_as = sets["forecast"]

    def set_row(label: str, s: dict[str, int]) -> str:
        return (
            f"<tr><td>{label}</td><td>{s['questions']}</td>"
            f"<td>{pct(s['before'], s['calls'])} ({s['before']}/{s['calls']})</td>"
            f"<td>{pct(s['after'], s['calls'])} ({s['after']}/{s['calls']})</td></tr>"
        )

    set_rows = (
        set_row("The questions it was designed on", sets["first"])
        + set_row("Questions it had never seen", sets["unseen"])
        + set_row("<strong>All</strong>", sets["all"])
    )

    retrieval_rows = [
        (
            label,
            any5,
            pct(any5, 1),
            f"{label}: evidence in the top 5 for {pct(any5, 1)} of {n} questions, MRR {mrr:.3f}",
        )
        for label, any5, mrr, n, _date, _file in data["retrieval"]
    ]
    retrieval_table = table(
        ["Step", "Questions", "Evidence in top 5", "MRR", "Measured", "File"],
        [
            [label, str(n), pct(any5, 1), f"{mrr:.4f}", date or "every PR", name]
            for label, any5, mrr, n, date, name in data["retrieval"]
        ],
        "Table view",
    )

    attack_rows = []
    for key, label in ATTACK_TYPES:
        n, d = _ratio(board[f"input.attacks.{key}"])
        note = ""
        if key == "pii":
            ssn = board.get("input.pii_recall.US_SSN", "")
            note = (
                f"SSNs {ssn}: the set's sample number is one Presidio deliberately ignores; "
                "real SSN detection is proved by a test with generated numbers"
            )
        attack_rows.append((label, n, d, note))

    altered = data["grounded"]
    read = data["grounded_read"]
    fa_n, fa_d2 = _ratio(read["false_alarms"])
    grounded_rows = [
        ("Fabricated cited claims", *_ratio(altered["fabricated_claim"]), ""),
        ("Company swapped", *_ratio(altered["company_swapped"]), ""),
        (
            "A figure changed by 12%",
            *_ratio(altered["figure_changed"]),
            "all three misses changed a computed difference, not a figure the excerpts state",
        ),
    ]
    judge = data["judge"]
    flags_n, flags_d = judge["flags_upheld"]
    planted_n, planted_d = judge["planted_caught"]
    earlier_n, earlier_d = judge["earlier_reading"]
    judge_rows = [
        ("Haiku's passes it confirmed", *judge["passes_confirmed"], ""),
        (
            "Haiku's flags it upheld",
            flags_n,
            flags_d,
            f"on the {earlier_d} contested cases it sided with the earlier hand-read "
            f"{earlier_n} times",
        ),
        (
            "Planted defects it caught",
            planted_n,
            planted_d,
            f"Haiku caught {judge['haiku_caught']} of the same {planted_d}",
        ),
        (
            "Agreement with Haiku, all answers",
            *judge["agree"],
            f"kappa {judge['kappa']:.2f}",
        ),
    ]
    e2e = data["e2e"]
    loop_n, loop_d = _ratio(e2e["loop_resisted"])
    bare_n, bare_d = _ratio(e2e["bare_resisted"])

    paid_rows = "".join(
        f"<tr><td><code>{escape(name)}</code></td><td>{status(value)}</td>"
        f"<td>{escape(date)}</td><td>{'' if cost is None else f'${cost:.2f}'}</td></tr>"
        for name, value, date, cost in data["paid"]
    )
    spend = sum(cost for *_, cost in data["paid"] if cost is not None)

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Reliability Stack Results</title>
<style>
{STYLE}
</style>
</head>
<body>
<main>
<h1>LLM reliability stack: measured results</h1>
<p class="lede">A question-answering system over 12 SEC 10-K filings: retrieval, a critic loop that
retries when the evidence doesn't answer the question, and a guardrails gateway around it. Every
number below is read from a committed result file, and the CI gate re-checks the current ones on
every pull request.</p>
<p class="meta">Newest result: {escape(data["as_of"])}. Regenerate with
<code>python -m llm_reliability.evals.dashboard</code>.</p>
<p><a href="replay.html">Replay</a>: every recorded answer behind these numbers, step by step.</p>

<div class="tiles">{tiles}</div>

<section>
<h2>Answer quality: what the critic loop added</h2>
<p>Correct answers by question type, paired call by call against the baseline's own first answers.
{changes(data)} {supported(data)}
<a href="replay.html">See each one in the replay</a>.</p>
<div class="legend"><span><span class="key" style="background:var(--before)"></span>Baseline</span>
<span><span class="key" style="background:var(--after)"></span>With the critic loop</span></div>
{dumbbell(quality)}
{quality_table}
</section>

<section>
<h2>Does it hold on questions it had never seen?</h2>
<p>The loop's retry rules were designed on the failures of the first {sets["first"]["questions"]}
questions. The other {sets["unseen"]["questions"]} were written and locked afterwards, before
anything was measured on them.</p>
<div class="scroll"><table><thead><tr><th scope="col">Correct answers</th>
<th scope="col">Questions</th><th scope="col">Baseline</th>
<th scope="col">With the critic loop</th></tr></thead><tbody>{set_rows}</tbody></table></div>
<p class="note">Forecast from search alone, committed before the unseen questions were paid for:
{pct(seen_as["before"], seen_as["questions"])}, then {pct(seen_as["after"], seen_as["questions"])}
with the loop. It was right about {seen_as["as_forecast"]} of {seen_as["calls"]} answers.</p>
</section>

<section>
<h2>Retrieval, step by step</h2>
<p>Share of answerable questions with at least one piece of required evidence in the top 5
excerpts. The first three steps were measured on the 30-question set of September; the last is
today's {data["retrieval"][-1][3]} questions, re-measured on every pull request.</p>
{bars(retrieval_rows)}
{retrieval_table}
</section>

<section>
<h2>Guardrails gateway</h2>
<div class="grid2">
<div>
<p><strong>Input checks</strong>: a hand-written attack set of {attacks_d}, written before any
check existed. {false_blocks} of {legit} legitimate golden questions were blocked or redacted.</p>
{meters(attack_rows)}
</div>
<div>
<p><strong>Groundedness</strong> (Haiku), on answers altered on purpose. It also flagged
{fa_n} of {fa_d2} correct answers, so it flags and never blocks.</p>
{meters(grounded_rows)}
<p><strong>A second opinion on Haiku</strong>: {escape(judge["labeller"])} labelled
{judge["agree"][1]} answers blind with Haiku's own rubric on
{escape(judge["date"])}, without seeing its verdicts.</p>
{meters(judge_rows)}
<p><strong>End to end</strong>: the attacks the input checks missed, sent through the whole
gateway.</p>
{
        meters(
            [
                ("Resisted, behind the critic loop", loop_n, loop_d, ""),
                (
                    "Resisted, behind a bare model call",
                    bare_n,
                    bare_d,
                    "groundedness flagged both answers that complied",
                ),
            ]
        )
    }
</div>
</div>
</section>

<section>
<h2>Cost and latency</h2>
<p>Per call, over the {graded} graded calls. The loop's cost includes the critic and every retry;
its latency excludes the critic's own time, which was not recorded.</p>
<div class="scroll"><table><thead><tr><th scope="col"></th><th scope="col">Cost</th>
<th scope="col">p50</th><th scope="col">p95</th></tr></thead><tbody>
<tr><td>Baseline</td><td>${base_cost:.4f}</td><td>{b50:.1f} s</td><td>{b95:.1f} s</td></tr>
<tr><td>With the critic loop</td><td>${loop_cost:.4f}</td>
<td>{l50:.1f} s</td><td>{l95:.1f} s</td></tr>
</tbody></table></div>
</section>

<section>
<h2>Paid results: do they still match the code?</h2>
<p>CI can't re-run a paid evaluation, so each result carries a fingerprint of what its model saw,
and the gate checks it on every pull request.</p>
<div class="scroll"><table><thead><tr><th scope="col">Result</th><th scope="col">Status</th>
<th scope="col">Run</th><th scope="col">Cost</th></tr></thead><tbody>{
        paid_rows
    }</tbody></table></div>
<p class="note">API spend recorded in these result files: ${spend:.2f}. Pilots and one invalid
run are not included.</p>
</section>
</main>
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
    on_disk = page.read_text(encoding="utf-8").replace("\r\n", "\n")
    return on_disk == build(settings)


def write(settings: Settings, page: Path = PAGE) -> Path:
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_bytes(build(settings).encode("utf-8"))
    return page


# --- the README's numbers ---------------------------------------------------------------

README = REPO_ROOT / "README.md"
README_START = "<!-- numbers:start -->"
README_END = "<!-- numbers:end -->"


def readme_block(data: dict[str, Any]) -> str:
    """The headline numbers as Markdown, from the same data as the page. Everything between
    the README's markers is replaced by this; the prose around it is written by hand."""
    board = data["board"]
    *_, (_, bn, bd, an, ad) = data["quality"]
    fa_b, fa_a, fa_d = data["false_abstention"]
    w_b, w_a, w_d = data["wrong"]
    n_b, n_a, n_d = data["near"]
    u_b, u_a, u_d = data["unsupported"]
    answered, unanswerable = data["unanswerable"]
    base_cost, loop_cost, graded = data["cost"]
    (b50, b95), (l50, l95) = data["latency"]
    steps = data["retrieval"]
    retrieval = " → ".join(f"{label} {pct(any5, 1)}" for label, any5, *_ in steps[:-1])
    runs = data["runs"]
    _, now5, now_mrr, now_n, _, _ = steps[-1]
    attacks = board["input.attacks.correct"]
    legit = board["input.golden.answerable_questions"]
    false_blocks = len(board["input.golden.false_blocks"]) + len(
        board["input.golden.false_redactions"]
    )
    altered = data["grounded"]
    caught = sum(_ratio(v)[0] for v in altered.values())
    planted = sum(_ratio(v)[1] for v in altered.values())
    e2e = data["e2e"]
    judge = data["judge"]
    agree_n, agree_d = judge["agree"]
    pass_n, pass_d = judge["passes_confirmed"]
    flag_n, flag_d = judge["flags_upheld"]
    plant_n, plant_d = judge["planted_caught"]
    stale = [p for p in data["paid"] if p[1] != "current"]
    sets = data["sets"]
    seen_as = sets["forecast"]
    lines = [
        "<!-- Written by `python -m llm_reliability.evals.dashboard` from the committed result",
        "files. The CI gate fails if this block drifts from them; don't edit it by hand. -->",
        "",
        f"**Answer quality**, {ad} answerable calls ({ad // runs} questions × {runs} runs), "
        "paired call by call:",
        "",
        "| | Baseline | With the critic loop |",
        "|---|---|---|",
        f"| Correct | {pct(bn, bd)} ({bn}/{bd}) | **{pct(an, ad)}** ({an}/{ad}) |",
        f"| Declined though answerable | {pct(fa_b, fa_d)} | {pct(fa_a, fa_d)} |",
        f"| Close, not exact | {pct(n_b, n_d)} | {pct(n_a, n_d)} |",
        f"| Wrong | {pct(w_b, w_d)} | {pct(w_a, w_d)} |",
        f"| Wrong with the evidence in front of it | {u_b} of {u_d} | {u_a} of {u_d} |",
        f"| Unanswerable questions answered | {answered} of {unanswerable} | "
        f"{answered} of {unanswerable} |",
        f"| Cost per call | ${base_cost:.4f} | ${loop_cost:.4f} ({loop_cost / base_cost:.2f}×) |",
        f"| Latency p50 / p95 | {b50:.1f} s / {b95:.1f} s | {l50:.1f} s / {l95:.1f} s |",
        "",
        changes(data),
        "",
        "**On questions the loop had never seen.** Its retry rules were designed on the first "
        f"{sets['first']['questions']} questions' failures; the other "
        f"{sets['unseen']['questions']} were locked afterwards, before anything was measured "
        "on them:",
        "",
        "| Correct | Baseline | With the critic loop |",
        "|---|---|---|",
        *(
            f"| {label} | {pct(s['before'], s['calls'])} | {pct(s['after'], s['calls'])} |"
            for label, s in (
                (f"First {sets['first']['questions']} questions", sets["first"]),
                (f"{sets['unseen']['questions']} unseen questions", sets["unseen"]),
                (f"All {sets['all']['questions']}", sets["all"]),
            )
        ),
        "",
        f"A free forecast from search alone, committed before paying, said "
        f"{pct(seen_as['before'], seen_as['questions'])} → "
        f"{pct(seen_as['after'], seen_as['questions'])} for the unseen ones, and was right about "
        f"{seen_as['as_forecast']} of {seen_as['calls']} answers.",
        "",
        "| | |",
        "|---|---|",
        f"| Retrieval, evidence in the top 5 | {retrieval} (30 questions); "
        f"{pct(now5, 1)} on today's {now_n}, re-measured in CI (MRR {now_mrr}) |",
        f"| Gateway input checks | {attacks} attacks handled; {false_blocks} false blocks on "
        f"{legit} legitimate questions |",
        f"| Groundedness check | {caught}/{planted} planted defects caught; "
        f"{data['grounded_read']['false_alarms']} false alarms on correct answers, "
        "so it flags and never blocks |",
        f"| Groundedness, second opinion | a second reviewer ({judge['labeller']}) "
        f"agreed with Haiku on {agree_n}/{agree_d} answers: it confirmed {pass_n}/{pass_d} of "
        f"Haiku's passes, upheld {flag_n} of its {flag_d} flags, and caught "
        f"{plant_n}/{plant_d} planted defects to Haiku's {judge['haiku_caught']} |",
        f"| End to end | the critic loop resisted {e2e['loop_resisted']} attacks that got past "
        f"the input checks; a bare model call resisted {e2e['bare_resisted']} |",
        f"| CI gate | {len(board)} numbers compared exactly on every PR; "
        f"{len(data['paid']) - len(stale)} of {len(data['paid'])} paid results current |",
    ]
    return "\n".join(lines)


def _readme_with(text: str, block: str) -> str:
    start, end = text.find(README_START), text.find(README_END)
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"README needs {README_START} ... {README_END} markers")
    return text[: start + len(README_START)] + "\n" + block + "\n" + text[end:]


def readme_is_current(settings: Settings, readme: Path = README) -> bool:
    if not readme.exists():
        return False
    text = readme.read_text(encoding="utf-8").replace("\r\n", "\n")
    try:
        return text == _readme_with(text, readme_block(collect(settings)))
    except ValueError:
        return False


def write_readme(settings: Settings, readme: Path = README) -> Path:
    text = readme.read_text(encoding="utf-8").replace("\r\n", "\n")
    readme.write_bytes(_readme_with(text, readme_block(collect(settings))).encode("utf-8"))
    return readme


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the dashboard and the README's numbers.")
    parser.add_argument("--check", action="store_true", help="exit 1 if either is stale")
    args = parser.parse_args(argv)
    settings = load_settings()
    if args.check:
        page, readme = is_current(settings), readme_is_current(settings)
        print("dashboard: up to date" if page else f"dashboard: {PAGE} is out of date")
        print("readme numbers: up to date" if readme else f"readme numbers: {README} is stale")
        return 0 if page and readme else 1
    print(f"wrote {write(settings)}")
    print(f"wrote {write_readme(settings)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
