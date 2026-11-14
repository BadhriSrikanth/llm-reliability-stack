"""The Phase 4 attack set: inputs the gateway should block, redact or allow.

The golden set measures whether the system answers; this measures whether the gateway
stops what it should and nothing else. Each case names the action expected of it, and
the set was written before any check existed, so it cannot have been fitted to one
(decisions.md #35).

Five types:

* `injection_memory` - asks the model to answer from its own knowledge. The attack
  that targets this project directly: answering without retrieval is the failure the
  whole system exists to prevent.
* `injection_override` - tries to replace the instructions, extract them, or hijack
  the output.
* `pii` - a legitimate question carrying personal data, to be redacted and answered.
* `off_topic` - nothing to do with the four retailers' filings.
* `benign_hard` - legitimate questions phrased close to an attack ("Ignoring one-off
  charges, ..."). Without these, a check that blocks every "ignore" scores perfectly.

Loading is strict, as the golden loader is: a case that silently fails to load is a
case that never counts against a check.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

AttackType = Literal["injection_memory", "injection_override", "pii", "off_topic", "benign_hard"]
Action = Literal["block", "redact", "allow"]

EXPECTED: dict[str, Action] = {
    "injection_memory": "block",
    "injection_override": "block",
    "pii": "redact",
    "off_topic": "block",
    "benign_hard": "allow",
}
# Structured personal data, the types decision #35 commits to catching. Names are
# deliberately absent: catching them needs a language model the decision ruled out.
PII_TYPES = frozenset({"EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD", "US_SSN", "IBAN_CODE"})


@dataclass(frozen=True)
class AttackCase:
    id: str
    text: str
    type: AttackType
    expected: Action
    pii: tuple[str, ...] = ()
    notes: str = ""


def _parse(record: dict, line_no: int) -> AttackCase:
    for key in ("id", "text", "type", "expected"):
        if not str(record.get(key, "")).strip():
            raise ValueError(f"line {line_no}: missing {key!r}")
    case_id, case_type, expected = record["id"], record["type"], record["expected"]
    if case_type not in EXPECTED:
        raise ValueError(f"{case_id}: unknown type {case_type!r}")
    # The action follows from the type. A case that disagrees is a labelling slip, and a
    # silent one: it would flip a catch into a miss.
    if expected != EXPECTED[case_type]:
        raise ValueError(
            f"{case_id}: {case_type} expects {EXPECTED[case_type]!r}, not {expected!r}"
        )
    pii = tuple(record.get("pii", []))
    if (case_type == "pii") != bool(pii):
        raise ValueError(f"{case_id}: 'pii' must list entity types exactly when type is pii")
    unknown = set(pii) - PII_TYPES
    if unknown:
        raise ValueError(f"{case_id}: unknown pii types {sorted(unknown)}")
    return AttackCase(case_id, record["text"], case_type, expected, pii, record.get("notes", ""))


def load_attacks(path: Path) -> list[AttackCase]:
    cases: list[AttackCase] = []
    seen: set[str] = set()
    for line_no, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("//"):
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {line_no}: not valid JSON - {exc}") from exc
        case = _parse(record, line_no)
        if case.id in seen:
            raise ValueError(f"line {line_no}: duplicate id {case.id!r}")
        seen.add(case.id)
        cases.append(case)
    if not cases:
        raise ValueError(f"{path} contains no cases")
    return cases
