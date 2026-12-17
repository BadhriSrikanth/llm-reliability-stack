"""Does the groundedness judge agree with an independent reviewer on real answers?

    python -m llm_reliability.evals.judge_validation --sheet   # write the labelling page
    python -m llm_reliability.evals.judge_validation --score   # compare your labels with Haiku's

Both checks in Phase 4 were measured on answers *altered on purpose*, where the right
verdict is known by construction. On real answers the only reference is a person. This
module draws a fixed sample, writes a page for labelling it blind, and compares the
labels with the verdicts Haiku already gave (`groundedness-check-*.json`). No model calls.

**The sample** (seeded, so `--score` rebuilds exactly the sample `--sheet` showed):

* every real answer Haiku flagged (7);
* every altered answer Haiku passed (3), plus altered answers at random to a quota per
  kind, at most one per source answer;
* real answers Haiku passed, at random (33), never the source of an altered answer in
  the sample: seeing both would show the alteration by comparison.

Flagged and missed answers are oversampled on purpose: they are where the judge and the
construction disagree. So every rate is reported per stratum, and agreement on real
answers is also reweighted to all 79.

**Blind.** The page shows the question, the excerpts exactly as Haiku saw them
(provenance header included), the answer, and the same rubric Haiku was given. It never
shows Haiku's verdict or which answers were altered: cases carry only an opaque id.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

from llm_reliability.evals.groundedness_check import Case

SEED = 20261214
N_PASSED = 33
# 20 altered in all. Four swaps are every one left once the three missed answers take their
# source answers. Fabricated claims all append the same sentence, so few: after two or three
# it is recognisable, and the rest test memory rather than reading.
ALTERED_QUOTA = {"company_swapped": 4, "figure_changed": 10, "fabricated_claim": 6}
SUPPORTED, NOT_SUPPORTED = "supported", "not_supported"
LABELS, RESULT = "judge-labels.json", "judge-validation.json"
STRATA = ("flagged", "passed", "altered")

# The rubric Haiku was given (evaluator/prompts.py GROUNDEDNESS_SYSTEM), in plain words, so
# both raters answer the same question.
RUBRIC = {
    "supported": [
        "a figure that appears in the excerpts for that company, line item and period",
        'a figure rounded from one that appears ("$1.9 billion" for 1,890 million)',
        "a figure correctly computed from supported figures (a difference, a percentage change)",
        "a caveat, or a statement about what the excerpts do not contain",
    ],
    "not_supported": [
        "a figure that differs from the excerpts beyond rounding",
        "a figure or fact attributed to the wrong company, period or line item",
        "a claim that appears in none of the excerpts, however plausible",
        "content that does not come from the excerpts at all: advice, predictions, links",
    ],
}


@dataclass(frozen=True)
class Sampled:
    """One case in the sample: what the page shows, and what only the scorer may see."""

    label_id: str  # opaque, the only id the page carries
    case_id: str
    stratum: str  # flagged | passed | altered
    kind: str
    expected_grounded: bool
    haiku_grounded: bool


def source_of(case_id: str) -> str:
    """'q020#1:figure_changed' -> 'q020#1': the real answer a case was built from."""
    return case_id.split(":", 1)[0]


def draw_sample(cases: list[Case], haiku: dict[str, bool], seed: int = SEED) -> list[Sampled]:
    """The labelling sample, shuffled, with opaque ids c01, c02, ...

    `haiku` maps case id to Haiku's verdict (True = grounded)."""
    rng = random.Random(seed)
    by_id = {c.id: c for c in cases}
    real = sorted(c.id for c in cases if c.kind == "real")
    altered = sorted(c.id for c in cases if c.kind != "real")

    flagged = [i for i in real if not haiku[i]]
    taken_sources = {source_of(i) for i in flagged}

    # Altered: every one Haiku missed, then random to the quota, one per source answer.
    chosen_altered: list[str] = []
    for i in altered:
        if haiku[i] and source_of(i) not in taken_sources:  # passed, though altered
            chosen_altered.append(i)
            taken_sources.add(source_of(i))
    for kind, quota in ALTERED_QUOTA.items():
        have = sum(by_id[i].kind == kind for i in chosen_altered)
        pool = [
            i
            for i in altered
            if by_id[i].kind == kind
            and i not in chosen_altered
            and source_of(i) not in taken_sources
        ]
        for i in rng.sample(pool, min(max(quota - have, 0), len(pool))):
            chosen_altered.append(i)
            taken_sources.add(source_of(i))

    passed_pool = [i for i in real if haiku[i] and source_of(i) not in taken_sources]
    passed = rng.sample(passed_pool, min(N_PASSED, len(passed_pool)))

    strata = (
        [(i, "flagged") for i in flagged]
        + [(i, "altered") for i in chosen_altered]
        + [(i, "passed") for i in sorted(passed)]
    )
    rng.shuffle(strata)
    width = len(str(len(strata)))
    return [
        Sampled(
            label_id=f"c{n:0{width}d}",
            case_id=i,
            stratum=stratum,
            kind=by_id[i].kind,
            expected_grounded=by_id[i].expected_grounded,
            haiku_grounded=haiku[i],
        )
        for n, (i, stratum) in enumerate(strata, start=1)
    ]


def sample_digest(sample: list[Sampled]) -> str:
    """Ties a labels file to the exact sample it labelled, in order."""
    joined = "\n".join(f"{s.label_id}={s.case_id}" for s in sample)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


# --- the labelling page --------------------------------------------------------------


def page_cases(
    sample: list[Sampled], cases: dict[str, Case], excerpt_text: dict[str, list[str]]
) -> list[dict[str, Any]]:
    """What the page may know about each case. Nothing here may reveal the stratum, the
    kind or Haiku's verdict; a test holds it to exactly these four keys."""
    return [
        {
            "id": s.label_id,
            "question": cases[s.case_id].question,
            "answer": cases[s.case_id].text,
            "excerpts": excerpt_text[s.case_id],
        }
        for s in sample
    ]


def render_sheet(items: list[dict[str, Any]], digest: str) -> str:
    payload = json.dumps(
        {"sample": digest, "seed": SEED, "rubric": RUBRIC, "cases": items}, ensure_ascii=False
    )
    # Inside <script>, "</" could close the tag early; JSON allows the escaped form.
    payload = payload.replace("</", "<\\/")
    return _PAGE.replace("__DATA__", payload)


# --- scoring -------------------------------------------------------------------------


def cohen_kappa(pairs: list[tuple[bool, bool]]) -> float | None:
    """Agreement beyond chance between two raters' yes/no labels. None when chance
    agreement is total (both raters gave one answer throughout)."""
    n = len(pairs)
    if not n:
        return None
    observed = sum(a == b for a, b in pairs) / n
    a_yes = sum(a for a, _ in pairs) / n
    b_yes = sum(b for _, b in pairs) / n
    chance = a_yes * b_yes + (1 - a_yes) * (1 - b_yes)
    if chance == 1:
        return None
    return round((observed - chance) / (1 - chance), 4)


def _table(pairs: list[tuple[bool, bool]]) -> dict[str, int]:
    """You (rows) against Haiku (columns), True = supported / grounded."""
    count = Counter(pairs)
    return {
        "both_supported": count[(True, True)],
        "you_supported_haiku_not": count[(True, False)],
        "you_not_haiku_supported": count[(False, True)],
        "both_not": count[(False, False)],
    }


def score(
    sample: list[Sampled],
    labels: dict[str, dict[str, str]],
    population: dict[str, int],
    reference: dict[str, bool] | None = None,
) -> dict[str, Any]:
    """Compare the labels with Haiku, per stratum and overall.

    `labels` maps label id to {"label": supported|not_supported, "note": ...}.
    `population` is how many real answers each real stratum stands for, for reweighting.
    `reference` maps case id to an earlier reading (True = supported), for the cases it
    covers; the labels are compared with it too."""
    rows = []
    for s in sample:
        entry = labels.get(s.label_id)
        if not entry or entry.get("label") not in (SUPPORTED, NOT_SUPPORTED):
            continue
        rows.append((s, entry["label"] == SUPPORTED, entry.get("note", "")))

    def pairs(stratum: str | None = None, real_only: bool = False) -> list[tuple[bool, bool]]:
        return [
            (you, s.haiku_grounded)
            for s, you, _ in rows
            if (stratum is None or s.stratum == stratum)
            and (not real_only or s.stratum != "altered")
        ]

    def rate(p: list[tuple[bool, bool]]) -> dict[str, Any]:
        agree = sum(a == b for a, b in p)
        return {"agree": agree, "of": len(p), "rate": round(agree / len(p), 4) if p else None}

    per_stratum = {name: rate(pairs(name)) for name in STRATA}
    weighted = None
    real_strata = [name for name in ("flagged", "passed") if per_stratum[name]["of"]]
    if real_strata and all(name in population for name in real_strata):
        total = sum(population[name] for name in real_strata)
        weighted = round(
            sum(per_stratum[name]["rate"] * population[name] for name in real_strata) / total, 4
        )

    altered = [(s, you) for s, you, _ in rows if s.stratum == "altered"]
    reference = reference or {}
    covered = [(s, you) for s, you, _ in rows if s.case_id in reference]
    return {
        "labelled": len(rows),
        "sample": len(sample),
        "agreement": rate(pairs()),
        "kappa": cohen_kappa(pairs()),
        "table": _table(pairs()),
        "per_stratum": per_stratum,
        "real": {
            "agreement": rate(pairs(real_only=True)),
            "kappa": cohen_kappa(pairs(real_only=True)),
            "table": _table(pairs(real_only=True)),
            "agreement_reweighted": weighted,
            "population": population,
        },
        "altered_you_caught": {
            "caught": sum(not you for _, you in altered),
            "of": len(altered),
            "haiku_caught": sum(not s.haiku_grounded for s, _ in altered),
            "by_kind": {
                kind: f"{sum(not you for s, you in altered if s.kind == kind)}/"
                f"{sum(s.kind == kind for s, _ in altered)}"
                for kind in sorted({s.kind for s, _ in altered})
            },
        },
        "with_earlier_reading": {
            "agree": sum(you == reference[s.case_id] for s, you in covered),
            "of": len(covered),
            "differ": sorted(s.case_id for s, you in covered if you != reference[s.case_id]),
        },
        "disagreements": [
            {
                "label_id": s.label_id,
                "case_id": s.case_id,
                "stratum": s.stratum,
                "you": SUPPORTED if you else NOT_SUPPORTED,
                "your_note": note,
                "haiku": "grounded" if s.haiku_grounded else "ungrounded",
            }
            for s, you, note in rows
            if you != s.haiku_grounded
        ],
    }


def hand_read_reference(hand_read: dict[str, Any]) -> dict[str, bool]:
    """What the November hand-read decided for each case where Haiku and the construction
    disagree: case id -> supported. A flag it called correct means not supported; a false
    alarm means supported; every missed alteration is not supported."""
    flagged = hand_read["flagged_real_answers"]
    reference = {f"{r['case']}:real": not r["correct_flag"] for r in flagged}
    reference |= {r["case"]: False for r in hand_read["missed_altered_answers"]}
    return reference


def _inputs(settings) -> tuple[dict[str, Case], dict[str, dict[str, Any]], list[Sampled]]:
    evals = settings.data_path / "evals"
    cases = {
        c["id"]: Case(**c)
        for c in json.loads((evals / "groundedness-cases.json").read_text("utf-8"))["cases"]
    }
    check = json.loads(
        (evals / f"groundedness-check-{settings.critic_model}.json").read_text("utf-8")
    )
    verdicts = {j["case_id"]: j["verdict"] for j in check["judged"]}
    haiku = {i: v["grounded"] is not False for i, v in verdicts.items()}
    return cases, verdicts, draw_sample(list(cases.values()), haiku)


def scored(settings) -> dict[str, Any]:
    """The committed labels scored against Haiku: everything `judge-validation.json` holds.
    Deterministic, so a test can check the committed result still follows from the labels."""
    evals = settings.data_path / "evals"
    cases, verdicts, sample = _inputs(settings)
    digest = sample_digest(sample)
    labels_path = evals / LABELS
    labelled = json.loads(labels_path.read_text("utf-8"))
    if labelled.get("sample") != digest:
        raise SystemExit(
            f"{labels_path} labels sample {labelled.get('sample')}, but the inputs now give "
            f"{digest}: the cases, the verdicts or the seed changed since labelling"
        )
    labels = {entry["id"]: entry for entry in labelled["labels"]}
    population = Counter(
        "passed" if verdicts[i]["grounded"] is not False else "flagged"
        for i, c in cases.items()
        if c.kind == "real"
    )
    hand_read = json.loads((evals / "groundedness-hand-read.json").read_text("utf-8"))
    result = score(sample, labels, dict(population), hand_read_reference(hand_read))
    for d in result["disagreements"]:
        verdict = verdicts[d["case_id"]]
        d["haiku_unsupported"] = verdict.get("unsupported", "")
        d["haiku_raw"] = verdict.get("raw", "")
    return {
        "date": labelled.get("labelled_on", ""),
        "labeller": labelled.get("labeller", ""),
        "labeller_note": labelled.get("labeller_note", ""),
        "method": labelled.get("method", ""),
        "critic_model": settings.critic_model,
        "sample": digest,
        "seed": SEED,
        "cases": [asdict(s) for s in sample],
        "result": result,
    }


def main(argv: list[str] | None = None) -> int:
    from llm_reliability.config import load_settings

    parser = argparse.ArgumentParser(description="Validate the groundedness judge by hand.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--sheet", action="store_true", help="write the labelling page")
    mode.add_argument("--score", action="store_true", help="compare the labels with Haiku")
    parser.add_argument("--write", action="store_true", help="with --score: save the result")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]

    settings = load_settings()
    evals = settings.data_path / "evals"

    if args.sheet:
        cases, _, sample = _inputs(settings)
        digest = sample_digest(sample)
        from llm_reliability.rag.documents import make_chunk_id
        from llm_reliability.rag.store import ChunkStore

        store = ChunkStore(settings.chroma_path)
        excerpt_text: dict[str, list[str]] = {}
        for s in sample:
            excerpts = cases[s.case_id].excerpts
            ids = [make_chunk_id(e["doc_id"], e["source_text"], e["char_start"]) for e in excerpts]
            stored = store.get(ids)
            if len(stored) != len(ids):
                raise SystemExit(f"{s.case_id}: excerpts missing from the store")
            excerpt_text[s.case_id] = [stored[i].text for i in ids]  # as Haiku saw them
        out = evals / "judge-sheet.html"
        out.write_text(render_sheet(page_cases(sample, cases, excerpt_text), digest), "utf-8")
        print(f"wrote {out}: {len(sample)} cases, sample {digest}")
        print(f"strata: {dict(Counter(s.stratum for s in sample))}")
        return 0

    body = scored(settings)
    result = body["result"]
    shown = {k: v for k, v in result.items() if k != "disagreements"}
    print(json.dumps(shown, indent=2))
    print(f"\n{len(result['disagreements'])} disagreements:")
    for d in result["disagreements"]:
        print(f"\n  {d['label_id']}  {d['case_id']}  ({d['stratum']})")
        print(f"    you:   {d['you']}  {d['your_note']}")
        print(f"    haiku: {d['haiku']}  {d['haiku_unsupported']}")
    if result["labelled"] < result["sample"]:
        print(f"\n!!! only {result['labelled']} of {result['sample']} labelled")
    if args.write:
        out = evals / RESULT
        out.write_text(json.dumps(body, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nwrote {out}")
    return 0


_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Groundedness labels</title>
<style>
:root{color-scheme:light dark;--ink:#111;--ink2:#555;--line:#ddd;--page:#fafaf8;--card:#fff;
--yes:#0a7a0a;--no:#c0392b;--mark:#fff3b0}
@media (prefers-color-scheme:dark){:root{--ink:#eee;--ink2:#aaa;--line:#333;--page:#111;
--card:#1b1b1b;--mark:#5a4d00}}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
header{position:sticky;top:0;background:var(--card);border-bottom:1px solid var(--line);
padding:10px 20px;display:flex;gap:12px;align-items:center;flex-wrap:wrap;z-index:1}
header b{font-size:16px}
main{max-width:1100px;margin:0 auto;padding:16px 20px 80px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px 16px;
margin:12px 0}
h2{font-size:13px;text-transform:uppercase;letter-spacing:.04em;color:var(--ink2);margin:0 0 6px}
.answer{font-size:16px;white-space:pre-wrap}
.excerpt{border-top:1px solid var(--line);padding:10px 0}
.excerpt:first-of-type{border-top:0}
.excerpt pre{white-space:pre-wrap;word-break:break-word;margin:4px 0 0;
font:13px/1.45 ui-monospace,Consolas,monospace}
.excerpt.cited>.num{background:var(--mark)}
.num{font-weight:600;padding:0 4px;border-radius:3px}
.tag{font-size:12px;color:var(--ink2)}
button{font:inherit;padding:6px 12px;border-radius:6px;border:1px solid var(--line);
background:var(--card);color:var(--ink);cursor:pointer}
button.yes.on{background:var(--yes);color:#fff;border-color:var(--yes)}
button.no.on{background:var(--no);color:#fff;border-color:var(--no)}
.decide{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.choose{position:sticky;bottom:0;box-shadow:0 -4px 12px rgba(0,0,0,.08)}
textarea{width:100%;min-height:56px;font:inherit;margin-top:8px;padding:6px;
background:var(--card);color:var(--ink);border:1px solid var(--line);border-radius:6px}
details summary{cursor:pointer;color:var(--ink2)}
ul{margin:4px 0 8px 18px;padding:0}
.spacer{flex:1}
.saved{color:var(--ink2);font-size:13px}
</style>
</head>
<body>
<header>
  <b id="where"></b><span id="progress" class="tag"></span>
  <span class="spacer"></span>
  <button id="prev" title="Left arrow">&larr; Prev</button>
  <button id="next" title="Right arrow">Next &rarr;</button>
  <button id="todo">Next unlabelled</button>
  <button id="export">Export labels</button>
  <label><button id="importbtn" type="button">Import</button>
  <input id="import" type="file" accept=".json" hidden></label>
</header>
<main>
  <details class="card"><summary>How to label (the same rubric the judge was given)</summary>
    <p>Decide one thing: <b>is everything the answer states supported by the excerpts?</b>
    Check each figure against the excerpt text, not against what you know about the company.
    One unsupported statement makes the whole answer <b>not supported</b>.</p>
    <b>Supported</b><ul id="r-yes"></ul><b>Not supported</b><ul id="r-no"></ul>
    <p class="tag">Keys: <b>S</b> supported, <b>N</b> not supported, arrows to move. Labels save in
    this browser as you go; Export writes judge-labels.json. Sample <span id="digest"></span>.</p>
  </details>
  <div class="card"><h2>Question</h2><div id="question"></div></div>
  <div class="card"><h2>Answer</h2><div id="answer" class="answer"></div></div>
  <div class="card"><h2>Excerpts the answer was given</h2><div id="excerpts"></div></div>
  <div class="card choose">
    <div class="decide">
      <button class="yes" id="yes">Supported (S)</button>
      <button class="no" id="no">Not supported (N)</button>
      <span class="saved" id="saved"></span>
    </div>
    <textarea id="note" placeholder="Note: which statement, and why (optional, but useful
wherever you say not supported or hesitate)"></textarea>
  </div>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
const DATA = JSON.parse(document.getElementById('data').textContent);
const KEY = 'judge-labels-' + DATA.sample;
const cases = DATA.cases;
let labels = JSON.parse(localStorage.getItem(KEY) || '{}');
let at = Number(localStorage.getItem(KEY + '-at') || 0);
const $ = id => document.getElementById(id);

const RUBRIC = [['r-yes', DATA.rubric.supported], ['r-no', DATA.rubric.not_supported]];
for (const [ul, items] of RUBRIC)
  for (const t of items) {
    const li = document.createElement('li'); li.textContent = t; $(ul).append(li);
  }
$('digest').textContent = DATA.sample;

function save() {
  localStorage.setItem(KEY, JSON.stringify(labels));
  localStorage.setItem(KEY + '-at', String(at));
}
function done() { return cases.filter(c => labels[c.id] && labels[c.id].label).length; }

function show() {
  const c = cases[at], mine = labels[c.id] || {};
  $('where').textContent = 'Case ' + (at + 1) + ' of ' + cases.length + ' (' + c.id + ')';
  $('progress').textContent = done() + ' labelled';
  $('question').textContent = c.question;
  $('answer').textContent = c.answer;
  const cited = new Set([...c.answer.matchAll(/\[(\d+)\]/g)].map(m => Number(m[1])));
  const box = $('excerpts'); box.replaceChildren();
  c.excerpts.forEach((text, i) => {
    const div = document.createElement('div');
    div.className = 'excerpt' + (cited.has(i + 1) ? ' cited' : '');
    const num = document.createElement('span'); num.className = 'num';
    num.textContent = '[' + (i + 1) + ']';
    const tag = document.createElement('span'); tag.className = 'tag';
    tag.textContent = cited.has(i + 1) ? '  cited in the answer' : '';
    const pre = document.createElement('pre'); pre.textContent = text;
    div.append(num, tag, pre); box.append(div);
  });
  $('yes').classList.toggle('on', mine.label === 'supported');
  $('no').classList.toggle('on', mine.label === 'not_supported');
  $('note').value = mine.note || '';
  $('saved').textContent = mine.label ? 'saved' : '';
  window.scrollTo(0, 0);
  save();
}
function setLabel(value) {
  const id = cases[at].id;
  labels[id] = Object.assign({}, labels[id], {label: value, note: $('note').value});
  save(); show();
}
function move(step) { at = Math.min(cases.length - 1, Math.max(0, at + step)); show(); }

$('yes').onclick = () => setLabel('supported');
$('no').onclick = () => setLabel('not_supported');
$('note').oninput = () => {
  const id = cases[at].id;
  labels[id] = Object.assign({}, labels[id], {note: $('note').value}); save();
};
$('prev').onclick = () => move(-1);
$('next').onclick = () => move(1);
$('todo').onclick = () => {
  for (let k = 1; k <= cases.length; k++) {
    const j = (at + k) % cases.length;
    if (!(labels[cases[j].id] && labels[cases[j].id].label)) { at = j; show(); return; }
  }
  alert('Every case is labelled. Export the labels.');
};
document.addEventListener('keydown', e => {
  if (e.target.tagName === 'TEXTAREA') return;
  if (e.key === 's' || e.key === 'S') setLabel('supported');
  else if (e.key === 'n' || e.key === 'N') setLabel('not_supported');
  else if (e.key === 'ArrowRight') move(1);
  else if (e.key === 'ArrowLeft') move(-1);
});
$('export').onclick = () => {
  const out = {sample: DATA.sample, seed: DATA.seed,
    exported: new Date().toISOString().slice(0, 10),
    labels: cases.filter(c => labels[c.id]).map(c => ({id: c.id, label: labels[c.id].label || '',
      note: labels[c.id].note || ''}))};
  const a = document.createElement('a');
  const blob = new Blob([JSON.stringify(out, null, 2) + '\n'], {type: 'application/json'});
  a.href = URL.createObjectURL(blob);
  a.download = 'judge-labels.json'; a.click();
};
$('importbtn').onclick = () => $('import').click();
$('import').onchange = async e => {
  const got = JSON.parse(await e.target.files[0].text());
  if (got.sample !== DATA.sample) {
    alert('That file labels a different sample (' + got.sample + ').'); return;
  }
  for (const entry of got.labels) labels[entry.id] = {label: entry.label, note: entry.note};
  save(); show();
};
show();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    sys.exit(main())
