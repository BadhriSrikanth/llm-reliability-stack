"""The whole paid chain for a new part of the set, rehearsed with a fake model.

    python -m llm_reliability.evals.rehearsal

Before money is spent, every step runs in order on a temporary copy of `data/`: the
knowledge check in half-price batches, its merge, the first answers, the critic, the
retries, the merge, and then the gate's staleness check and both pages built from the
result. Search is real, so the excerpts and retries are the ones the paid run will see.

Nothing can be spent or damaged: the real client is replaced before any runner is imported,
the API key is overridden, and every write goes to the copy. The fake answers are nonsense,
so no score printed here means anything. Only that each step finishes does.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

from llm_reliability.config import load_settings
from llm_reliability.llm.base import LLMResponse, Message
from llm_reliability.llm.fake import FakeLLMClient

PILOT = "q056,q074,q090"  # one question of each type


class RehearsalClient(FakeLLMClient):
    """Answers in the shape each runner expects. About a third of first answers decline, and
    the critic doubts about a quarter, so both roads to a retry are taken."""

    sent = 0.0

    def __init__(self, *_: Any, **__: Any) -> None:
        super().__init__()

    def complete(
        self,
        messages: list[Message],
        *,
        model: str,  # type: ignore[override]
        system: str | None = None,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        from llm_reliability.evals.contamination import SYSTEM_PROMPT as FROM_MEMORY
        from llm_reliability.evaluator.prompts import SUFFICIENCY_SYSTEM
        from llm_reliability.rag.prompts import ABSTAIN_PHRASE

        pick = zlib.crc32(messages[-1].content.encode("utf-8"))
        if system == FROM_MEMORY:
            reply = "I don't know that figure."
        elif system == SUFFICIENCY_SYSTEM:
            verdict = "insufficient" if pick % 4 == 0 else "sufficient"
            reply = json.dumps(
                {"asked": "a figure", "used": "a figure", "verdict": verdict, "missing": ""}
            )
        elif pick % 3 == 0:
            reply = f"{ABSTAIN_PHRASE}. The excerpts do not show it."
        else:
            reply = "The figure was $1,234 million [1]."
        self.queue(reply)
        response = super().complete(messages, model=model, system=system, max_tokens=max_tokens)
        RehearsalClient.sent += response.cost_usd
        return response


class _Remembered:
    """Search is deterministic and each question is asked three times."""

    def __init__(self, backend: Any) -> None:
        self._backend, self._seen = backend, {}

    def search(self, query: str, k: int = 5, where: Any = None) -> Any:
        key = (query, k, json.dumps(where, sort_keys=True, default=str))
        if key not in self._seen:
            self._seen[key] = self._backend.search(query, k=k, where=where)
        return self._seen[key]


def _steps() -> list[tuple[str, Callable[[], int]]]:
    from llm_reliability.evals import (
        contamination,
        critic_check,
        merge_parts,
        run_answer_eval,
        run_loop_eval,
    )

    settings = load_settings()
    known = contamination.results_path(settings.data_path, settings.generation_model)
    part = ["--part", "unseen"]
    both = [str(known), str(known.with_name(f"{known.stem}-unseen.json"))]
    asking = [*part, "--max-cost", "50", "--quiet"]
    return [
        (
            "knowledge check, pilot",
            lambda: contamination.main([*asking, "--batch", "--only", PILOT]),
        ),
        ("knowledge check, the rest", lambda: contamination.main([*asking, "--batch"])),
        (
            "knowledge check, merged",
            lambda: contamination.main(["--merge-from", *both, "--out", str(known), "--quiet"]),
        ),
        ("first answers, pilot", lambda: run_answer_eval.main([*asking, "--only", PILOT])),
        ("first answers, the rest", lambda: run_answer_eval.main(asking)),
        ("critic, pilot", lambda: critic_check.main([*part, "--max-cost", "50", "--limit", "3"])),
        ("critic, the rest", lambda: critic_check.main([*part, "--max-cost", "50"])),
        ("loop, pilot", lambda: run_loop_eval.main([*asking, "--only", PILOT])),
        ("loop, the rest", lambda: run_loop_eval.main(asking)),
        ("merge, checked", lambda: merge_parts.main(["unseen", "--check"])),
        ("merge", lambda: merge_parts.main(["unseen"])),
    ]


def check_result() -> list[str]:
    """What has to be true of the merged files, whatever the fake model said."""
    from llm_reliability.evals import dashboard, replay
    from llm_reliability.evals.gate import regrade
    from llm_reliability.evals.staleness import PAID, changed_parts

    settings = load_settings()
    wrong = [f"{r.name}: {changed}" for r in PAID if (changed := changed_parts(r, settings)) != []]
    graded = regrade(settings)
    for name in ("baseline", "loop"):
        if graded[name] != graded[f"{name}_saved"]:
            wrong.append(f"{name}: the saved summary is not what re-grading gives")
    calls = len(graded["loop_records"])
    if calls != 117 + 45 * 3:
        wrong.append(f"{calls} calls in the merged loop file, not {117 + 45 * 3}")
    if left := [p.name for p in (settings.data_path / "evals").glob("*.journal.jsonl")]:
        wrong.append(f"journals left behind: {left}")
    dashboard.build(settings)
    page = replay.build(settings)
    if page.count('<details class="case"') != calls:
        wrong.append("the replay page does not show every call")
    return wrong


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    real = load_settings().data_path

    import llm_reliability.llm.anthropic_client as client_module
    import llm_reliability.rag.stack as stack

    client_module.AnthropicClient = RehearsalClient  # type: ignore[misc,assignment]
    build = stack.build_retriever
    remembered: list[_Remembered] = []

    def build_once(*args: Any, **kwargs: Any) -> Any:
        if not remembered:
            remembered.append(_Remembered(build(*args, **kwargs)))
        return remembered[0]

    stack.build_retriever = build_once  # type: ignore[assignment]
    os.environ["ANTHROPIC_API_KEY"] = "rehearsal-only"

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        copy = Path(tmp) / "data"
        for name in ("corpus", "golden", "evals", "chroma"):
            shutil.copytree(real / name, copy / name)
        os.environ["DATA_DIR"] = str(copy)
        for title, step in _steps():
            print(f"\n{'#' * 20} {title}", flush=True)
            if code := step():
                print(f"\nFAILED at: {title} (exit {code})")
                return 1
        wrong = check_result()
    print("\n" + "=" * 70)
    if wrong:
        print("the chain finished, but:\n  " + "\n  ".join(wrong))
        return 1
    print("every step finished; merged files are current and both pages build from them")
    print(f"pretend spend ${RehearsalClient.sent:.2f}; real spend $0.00")
    return 0


if __name__ == "__main__":
    sys.exit(main())
