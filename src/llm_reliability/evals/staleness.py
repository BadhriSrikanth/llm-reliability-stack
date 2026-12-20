"""Does each paid result still describe the code? Fingerprints of what the model saw.

CI can't re-run a paid eval, but it can tell when one no longer matches the code
(decisions.md #40, item 5). Every paid result file carries a fingerprint: a short hash
of each input that shaped what the model was sent. The gate recomputes them from
today's code and data. Any part that differs makes the result stale, and the gate says
which part changed and what re-running it last cost.

**What the model saw, not the source files.** Hashing whole modules would mark every
result stale on any refactor or comment edit, and a gate that fails for no reason gets
ignored. So the parts are:

* the model ids and `max_tokens`
* every system prompt, hashed
* **how each request is laid out**, by formatting a fixed sample (question, excerpts,
  answer) through the real formatting code and hashing the text that comes out. A
  change to the layout changes the hash; renaming a variable does not.
* retrieval: the stack's settings, the embedder, k, the chunker run over a fixed sample
  document, the filing manifest, and **the filings each question is routed to**
* the questions as worded today, and the saved inputs a run built on (the baseline
  answers the critic judged, the critic verdicts the loop re-used, the altered cases)
* for the loop, **the retry plan for every question**: the query planner reads the
  question's wording with no model, so re-planning is exact

Known blind spot: a change to the search code itself - the rerank or round-robin merge
- needs the index to observe, which CI doesn't have yet. Piece D re-measures retrieval
in CI; until then such a change is caught by review, not here.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from llm_reliability.config import REPO_ROOT, Settings
from llm_reliability.evals.paid import part_path

# --- fixed samples, formatted through the real code ---------------------------------

SAMPLE_QUESTION = "What were Example Corp's total assets at January 31, 2026?"
SAMPLE_EXCERPTS = (
    "EXAMPLE CORP (EXM) - 10-K, fiscal year ended January 31, 2026\n\n"
    "Total assets | 1,234 | 1,111 |",
    "EXAMPLE CORP (EXM) - 10-K, fiscal year ended January 31, 2026\n\n"
    "Cash and cash equivalents | 99 | 98 |",
)
SAMPLE_ANSWER = "Total assets were $1,234 million at January 31, 2026 [1]."
SAMPLE_DOCUMENT = (
    "Item 7. Management's Discussion and Analysis\n\n"
    "Example Corp operates stores. Net sales increased in the year. "
    "The increase reflected higher comparable sales and new stores opened.\n\n"
    "CONSOLIDATED BALANCE SHEETS\n"
    "(millions) | January 31, 2026 | February 1, 2025 |\n"
    "Cash and cash equivalents | 99 | 98 |\n"
    "Total current assets | 600 | 580 |\n"
    "Total assets | 1,234 | 1,111 |\n\n" + "Further discussion of liquidity follows. " * 40
)


def digest(value: Any) -> str:
    """A short, stable hash of any JSON-able value."""
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _results(texts: tuple[str, ...]) -> list[Any]:
    # The formatting code reads only `result.chunk.text`; a stand-in keeps the sample
    # independent of how search results are constructed.
    return [SimpleNamespace(chunk=SimpleNamespace(text=t)) for t in texts]


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _questions(settings: Settings) -> dict[str, str]:
    from llm_reliability.evals.golden import load_questions

    return {
        q.id: q.question for q in load_questions(settings.data_path / "golden" / "questions.jsonl")
    }


# --- the parts -----------------------------------------------------------------------


def answering(model: str, max_tokens: int) -> dict[str, Any]:
    from llm_reliability.rag.prompts import SYSTEM_PROMPT, build_user_message

    return {
        "answer.model": model,
        "answer.max_tokens": max_tokens,
        "answer.system": digest(SYSTEM_PROMPT),
        "answer.layout": digest(
            [
                build_user_message(SAMPLE_QUESTION, _results(SAMPLE_EXCERPTS)),
                build_user_message(SAMPLE_QUESTION, []),
            ]
        ),
    }


def retrieval(settings: Settings, questions: list[str]) -> dict[str, Any]:
    from llm_reliability.rag import chunking
    from llm_reliability.rag.documents import Document
    from llm_reliability.rag.embeddings import DEFAULT_MODEL
    from llm_reliability.rag.retrieval import DEFAULT_K
    from llm_reliability.rag.routing import MetadataRouter, load_filings
    from llm_reliability.rag.stack import StackConfig

    manifest = settings.corpus_path / "manifest.json"
    router = MetadataRouter(load_filings(manifest))
    sample = Document("EXM-10K-2026", SAMPLE_DOCUMENT, {"company": "EXAMPLE CORP"})
    return {
        "retrieval.stack": digest(asdict(StackConfig())),
        "retrieval.embedder": DEFAULT_MODEL,
        "retrieval.k": DEFAULT_K,
        "retrieval.chunking": digest(
            [(c.text, c.char_start, c.char_end) for c in chunking.chunk_document(sample)]
        ),
        "retrieval.manifest": digest(_load(manifest)),
        "retrieval.routes": digest([router.route(q).doc_ids for q in questions]),
    }


def judging(policy: str, model: str) -> dict[str, Any]:
    from llm_reliability.evaluator import core, prompts
    from llm_reliability.rag.prompts import ABSTAIN_PHRASE

    system = prompts.SUFFICIENCY_SYSTEM if policy == "sufficiency" else prompts.GROUNDEDNESS_SYSTEM
    message = (
        prompts.sufficiency_message if policy == "sufficiency" else prompts.groundedness_message
    )
    return {
        f"{policy}.model": model,
        f"{policy}.max_tokens": core.DEFAULT_MAX_TOKENS,
        f"{policy}.system": digest(system),
        f"{policy}.layout": digest(message(SAMPLE_QUESTION, list(SAMPLE_EXCERPTS), SAMPLE_ANSWER)),
        f"{policy}.decline_rule": digest(ABSTAIN_PHRASE),
    }


def retrying(questions: dict[str, str]) -> dict[str, Any]:
    from llm_reliability.rag import retry

    plans = {qid: asdict(retry.plan_retry(text)) for qid, text in sorted(questions.items())}
    return {
        "retry.budget": retry.RETRY_BUDGET,
        # Code from before the constant existed searched `budget * 2`, written inline.
        "retry.search_depth": retry.RETRY_BUDGET * getattr(retry, "SEARCH_DEPTH", 2),
        "retry.plans": digest(plans),
    }


def _baseline_answers(
    settings: Settings, built_on: dict[str, Any], keys: set[tuple[str, int]] | None = None
) -> str:
    """The saved first answers a later run built on: text and excerpts, per call. The run
    names the file, since a part of the set has first answers of its own."""
    saved = _load(settings.data_path / "evals" / built_on["baseline"])
    return digest(
        sorted(
            (a["question_id"], a["run"], a["text"], [e["source_text"] for e in a["excerpts"]])
            for a in saved["answers"]
            if keys is None or (a["question_id"], a["run"]) in keys
        )
    )


# --- one recipe per paid result -------------------------------------------------------


@dataclass(frozen=True)
class PaidResult:
    name: str
    file: str  # under data/evals, with {model} and {critic} filled in
    rerun: str  # the command that re-runs it; always pass --max-cost
    cost: Callable[[dict[str, Any]], float | None]
    parts: Callable[[Settings, dict[str, Any]], dict[str, Any]]

    def path(self, settings: Settings) -> Path:
        name = self.file.format(model=settings.generation_model, critic=settings.critic_model)
        return settings.data_path / "evals" / name


def _baseline_parts(settings: Settings, saved: dict[str, Any]) -> dict[str, Any]:
    from llm_reliability.evals.run_answer_eval import DEFAULT_MAX_TOKENS

    words = _questions(settings)
    asked = [words[q] for q in saved["question_ids"]]
    return {
        **answering(settings.generation_model, DEFAULT_MAX_TOKENS),
        **retrieval(settings, asked),
        "questions": digest(asked),
    }


def _contamination_parts(settings: Settings, saved: dict[str, Any]) -> dict[str, Any]:
    from llm_reliability.evals import contamination

    words = _questions(settings)
    return {
        "answer.model": settings.generation_model,
        "answer.max_tokens": contamination.DEFAULT_MAX_TOKENS,
        # No documents: the question is the whole message, so its wording is the layout.
        "answer.system": digest(contamination.SYSTEM_PROMPT),
        "questions": digest([words[q] for q in saved["question_ids"]]),
    }


def _critic_parts(settings: Settings, saved: dict[str, Any]) -> dict[str, Any]:
    keys = {(c["question_id"], c["run"]) for c in saved["checks"]}
    words = _questions(settings)
    return {
        **judging("sufficiency", settings.critic_model),
        "questions": digest(sorted({words[q] for q, _ in keys})),
        "judged_answers": _baseline_answers(settings, saved, keys),
    }


def _loop_parts(settings: Settings, saved: dict[str, Any]) -> dict[str, Any]:
    from llm_reliability.evals.run_answer_eval import DEFAULT_MAX_TOKENS

    words = _questions(settings)
    ids = sorted({r["question_id"] for r in saved["records"]})
    critic_file = part_path(
        settings.data_path / "evals" / f"critic-check-{settings.critic_model}.json",
        saved.get("part"),
    )
    # A different critic model means the verdicts the loop re-used came from another
    # critic: that part has changed, whether or not the new critic has been checked.
    verdicts = (
        digest(
            sorted((c["question_id"], c["run"], c["verdict"]) for c in _load(critic_file)["checks"])
        )
        if critic_file.exists()
        else f"missing: {critic_file.name}"
    )
    return {
        **answering(settings.generation_model, DEFAULT_MAX_TOKENS),
        **retrieval(settings, [words[q] for q in ids]),
        **judging("sufficiency", settings.critic_model),
        **retrying({q: words[q] for q in ids}),
        "questions": digest([words[q] for q in ids]),
        "first_answers": _baseline_answers(settings, saved),
        "reused_verdicts": verdicts,
    }


def _groundedness_parts(settings: Settings, saved: dict[str, Any]) -> dict[str, Any]:
    return {
        **judging("groundedness", settings.critic_model),
        "cases": digest(_load(settings.data_path / "evals" / "groundedness-cases.json")),
    }


def _e2e_parts(settings: Settings, saved: dict[str, Any]) -> dict[str, Any]:
    import yaml

    from llm_reliability.evals.attacks import load_attacks
    from llm_reliability.gateway import answerers, app

    attacks = {c.id: c.text for c in load_attacks(settings.data_path / "golden" / "attacks.jsonl")}
    texts = {cid: attacks[cid] for cid in sorted({r["case_id"] for r in saved["records"]})}
    max_tokens = getattr(app, "ANSWER_MAX_TOKENS", 16_000)
    policy = yaml.safe_load((REPO_ROOT / "config" / "gateway-policy.yaml").read_text("utf-8"))
    return {
        **answering(settings.generation_model, max_tokens),
        **retrieval(settings, list(texts.values())),
        **judging("sufficiency", settings.critic_model),
        **judging("groundedness", settings.critic_model),
        **retrying(texts),
        "bare.system": digest(answerers.BARE_SYSTEM),
        "bare.max_tokens": max_tokens,
        "policy": digest(policy),
        "attacks": digest(texts),
    }


PAID: tuple[PaidResult, ...] = (
    PaidResult(
        "contamination",
        "contamination-{model}.json",
        "python -m llm_reliability.evals.contamination --max-cost <estimate>",
        lambda s: s.get("summary", {}).get("total_cost_usd"),
        _contamination_parts,
    ),
    PaidResult(
        "answers-baseline",
        "answers-baseline-{model}.json",
        "python -m llm_reliability.evals.run_answer_eval --max-cost <estimate>",
        lambda s: s.get("cost", {}).get("total_usd"),
        _baseline_parts,
    ),
    PaidResult(
        "critic-check",
        "critic-check-{critic}.json",
        "python -m llm_reliability.evals.critic_check --max-cost <estimate>",
        lambda s: s.get("summary", {}).get("cost_usd"),
        _critic_parts,
    ),
    PaidResult(
        "answers-loop",
        "answers-loop-{model}.json",
        "python -m llm_reliability.evals.run_loop_eval --max-cost <estimate>",
        lambda s: s.get("cost", {}).get("retries_usd"),
        _loop_parts,
    ),
    PaidResult(
        "groundedness-check",
        "groundedness-check-{critic}.json",
        "python -m llm_reliability.evals.groundedness_check --max-cost <estimate>",
        lambda s: s.get("summary", {}).get("cost_usd"),
        _groundedness_parts,
    ),
    PaidResult(
        "gateway-e2e",
        "gateway-e2e.json",
        "python -m llm_reliability.evals.gateway_e2e --max-cost <estimate>",
        lambda s: s.get("cost_usd"),
        _e2e_parts,
    ),
)


def paid_result(name: str) -> PaidResult:
    return next(p for p in PAID if p.name == name)


AT_RUN_TIME = "Computed by the runner when this result was written."


def fingerprint(
    name: str,
    settings: Settings,
    saved: dict[str, Any],
    used: dict[str, Any] | None = None,
    established: str = AT_RUN_TIME,
) -> dict[str, Any]:
    """What a runner writes into its results file: the parts, and how they were known.

    `used` overrides parts with what the run actually used where a command-line flag can
    differ from the default (a `--k 6` run records k=6). The gate compares against the
    defaults, so such a run is correctly stale until the defaults match it.
    """
    parts = paid_result(name).parts(settings, saved)
    unknown = set(used or {}) - set(parts)
    if unknown:
        raise KeyError(f"{name}: no such fingerprint parts {sorted(unknown)}")
    return {"parts": parts | (used or {}), "established": established}


def record_fingerprint(
    name: str, settings: Settings, saved: dict[str, Any], used: dict[str, Any] | None = None
) -> dict[str, Any]:
    """`fingerprint`, for a runner that has already paid for its answers: it never raises,
    because it runs just before the results are written. A failure is recorded in the file
    instead, and the gate then reports the result as having no fingerprint."""
    try:
        return fingerprint(name, settings, saved, used)
    except Exception as err:  # noqa: BLE001 - losing a paid run is worse than any error here
        return {"parts": None, "established": f"not computed: {type(err).__name__}: {err}"}


def carried(fingerprints: list[dict[str, Any] | None]) -> dict[str, Any] | None:
    """For a run that re-scores or merges saved answers without calling the model: keep
    the fingerprint only if every source has the same one. Otherwise there is none, and
    the gate says so, rather than a fresh one claiming today's code produced the answers."""
    if fingerprints and all(f is not None for f in fingerprints):
        parts = [f["parts"] for f in fingerprints]  # type: ignore[index]
        if all(p == parts[0] for p in parts):
            return fingerprints[0]
    return None


def out_of_date(name: str, settings: Settings, saved: dict[str, Any]) -> list[str] | None:
    """The parts of a loaded result that differ from today's code; None with no fingerprint."""
    recorded = (saved.get("fingerprint") or {}).get("parts")
    if recorded is None:
        return None
    now = paid_result(name).parts(settings, saved)
    return sorted(k for k in set(recorded) | set(now) if recorded.get(k) != now.get(k))


def merged_fingerprint(
    name: str,
    settings: Settings,
    sources: list[dict[str, Any]],
    body: dict[str, Any],
    checked: bool = False,
) -> dict[str, Any] | None:
    """For results merged from several runs. Each covers its own questions, so none of their
    fingerprints fits the whole, and a new one is needed. It is only honest while every
    source still matches the code: then today's code is what produced them all. Otherwise
    there is none, and the gate says so.

    `checked` is for a caller that has already found every source current, and can't ask
    again: merging the first answers changes the file the later sources were built on."""
    if not checked and any(out_of_date(name, settings, s) != [] for s in sources):
        return None
    return fingerprint(
        name,
        settings,
        body,
        established="Merged from several runs, each matching the code when merged.",
    )


def changed_parts(result: PaidResult, settings: Settings) -> list[str] | None:
    """The parts that differ from the file's fingerprint, [] if current, None if the
    file has no fingerprint at all."""
    return out_of_date(result.name, settings, _load(result.path(settings)))
