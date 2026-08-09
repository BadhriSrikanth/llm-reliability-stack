"""Record real model responses once; replay them forever.

This solves two problems with one mechanism (decisions.md #7):

* development proceeds offline against responses recorded earlier, and
* CI replays instead of paying for a full eval run on every pull request.

The cassette key is a SHA-256 of the request that produced it — model, system
prompt, messages, and max_tokens. Change a prompt and the key changes, so the
cassette misses and records fresh rather than silently replaying a stale answer.
That sensitivity is the point; watch the hit rate once real calls start.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from .base import LLMClient, LLMResponse, Message, Usage

logger = logging.getLogger(__name__)

CassetteMode = Literal["auto", "replay", "record"]


class CassetteMiss(RuntimeError):
    """Raised when a request has no recording and the mode forbids calling out."""


def cassette_key(
    *, model: str, system: str | None, messages: list[Message], max_tokens: int
) -> str:
    payload = json.dumps(
        {
            "model": model,
            "system": system,
            "messages": [m.as_dict() for m in messages],
            "max_tokens": max_tokens,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


class CassetteClient:
    """Wraps another `LLMClient`, persisting its responses to disk.

    Modes:
        auto    replay on hit, call through and record on miss (default)
        replay  replay on hit, raise `CassetteMiss` otherwise — use this in CI
        record  always call through and overwrite the recording
    """

    def __init__(
        self,
        inner: LLMClient | None,
        cassette_dir: Path,
        mode: CassetteMode = "auto",
    ) -> None:
        self._inner = inner
        self._dir = Path(cassette_dir)
        self._mode: CassetteMode = mode
        self.hits = 0
        self.misses = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        system: str | None = None,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        key = cassette_key(model=model, system=system, messages=messages, max_tokens=max_tokens)
        path = self._dir / f"{key}.json"

        if self._mode != "record" and path.exists():
            self.hits += 1
            return self._load(path)

        self.misses += 1

        if self._mode == "replay":
            raise CassetteMiss(
                f"No cassette for key {key} at {path}. Re-record with "
                f"LLM_MODE=cassette and an API key present, or check whether a prompt changed."
            )

        if self._inner is None:
            raise CassetteMiss(f"No cassette for key {key} and no inner client to record from.")

        response = self._inner.complete(messages, model=model, system=system, max_tokens=max_tokens)
        self._save(path, response)
        return response

    def _load(self, path: Path) -> LLMResponse:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return LLMResponse(
            text=raw["text"],
            model=raw["model"],
            usage=Usage(**raw.get("usage", {})),
            cost_usd=raw.get("cost_usd", 0.0),
            stop_reason=raw.get("stop_reason"),
            latency_s=raw.get("latency_s", 0.0),
        )

    def _save(self, path: Path, response: LLMResponse) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        record = asdict(response)
        path.write_text(
            json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False),
            encoding="utf-8",
        )
        logger.debug("Recorded cassette %s", path.name)
