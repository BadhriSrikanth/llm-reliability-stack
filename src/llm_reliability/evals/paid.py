"""Guards for runs that cost money: nothing paid for is lost, or written over.

* **A journal.** Each answer is written to disk as it arrives, next to the results file.
  If the run dies, the same command picks up where it stopped and pays only for what is
  missing. A pilot of a part works the same way: its answers stay in the journal, so the
  full run does not buy them twice.
* **Parts.** New questions are measured into files of their own (`...-unseen.json`), and
  `merge_parts` folds them in. The runners used to write to one fixed name each, so
  measuring a new batch would have replaced the frozen results.
* **No overwriting.** A fresh paid run refuses to start over an existing results file.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

PARTS = ("unseen",)


def part_path(path: Path, part: str | None) -> Path:
    """`answers-baseline-x.json` -> `answers-baseline-x-unseen.json`."""
    return path if part is None else path.with_name(f"{path.stem}-{part}{path.suffix}")


def refuse_overwrite(out: Path) -> None:
    if out.exists():
        raise SystemExit(
            f"{out.name} already holds paid results; move it away first if it should be replaced"
        )


class Journal:
    """Entries on disk, one JSON object a line, flushed before the next call is made."""

    def __init__(self, out: Path) -> None:
        self.path = out.with_suffix(".journal.jsonl")

    def load(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        entries = []
        for number, line in enumerate(lines, start=1):
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                # Only the last line can be half-written, by a crash in the middle of it.
                if number != len(lines):
                    raise
        return entries

    def add(self, entry: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        text = self.path.read_bytes() if self.path.exists() else b""
        with self.path.open("ab") as f:
            if text and not text.endswith(b"\n"):
                f.truncate(text.rfind(b"\n") + 1)  # drop a half-written last line
            f.write(json.dumps(entry, ensure_ascii=False).encode("utf-8") + b"\n")
            f.flush()
            os.fsync(f.fileno())

    def discard(self) -> None:
        """Once the results file is written, the journal has done its job."""
        self.path.unlink(missing_ok=True)
