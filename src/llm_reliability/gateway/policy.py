"""The gateway's policy: which checks run, how sensitive they are, and what each does.

Behaviour lives in the policy file, not the code, so tightening or loosening the
gateway is an edit to one reviewed file (decisions.md #34).

Actions:

* `block` - refuse the request or the answer.
* `redact` - replace the personal data with its type and carry on.
* `flag` - let it through, but mark the response so the caller can see why.
* `off` - do not run the check at all.

**Loading is strict.** A misspelled check, an unknown key, an action a check cannot
take, or a missing check is an error. The failure this guards against is silent: a
check that never loaded looks exactly like a check that found nothing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from .input_checks import PII_ENTITIES


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class _Check(_Strict):
    @field_validator("action", mode="before", check_fields=False)
    @classmethod
    def _yaml_booleans(cls, value: object) -> object:
        # YAML 1.1 reads a bare off/no/on/yes as a boolean, so `action: off` arrives as
        # False. Say so, rather than leaving a type error to puzzle over.
        if isinstance(value, bool):
            raise ValueError(
                f'action read as the boolean {value}: write it in quotes, e.g. action: "off"'
            )
        return value


class BlockingCheck(_Check):
    action: Literal["block", "flag", "off"]


class PiiCheck(_Check):
    action: Literal["redact", "block", "flag", "off"]
    threshold: float = Field(ge=0.0, le=1.0)
    per_entity: dict[str, float] = Field(default_factory=dict)
    entities: list[str]

    @model_validator(mode="after")
    def _known_entities(self) -> PiiCheck:
        unknown = set(self.entities) - set(PII_ENTITIES)
        if unknown:
            raise ValueError(f"unknown entities {sorted(unknown)}; supported: {PII_ENTITIES}")
        stray = set(self.per_entity) - set(self.entities)
        if stray:
            raise ValueError(f"per_entity thresholds for entities not checked: {sorted(stray)}")
        if any(not 0.0 <= t <= 1.0 for t in self.per_entity.values()):
            raise ValueError("per_entity thresholds must be between 0 and 1")
        return self


class InputPolicy(_Strict):
    injection: BlockingCheck
    scope: BlockingCheck
    pii: PiiCheck


class OutputPolicy(_Strict):
    citations: BlockingCheck
    groundedness: BlockingCheck
    pii: PiiCheck


class Policy(_Strict):
    version: Literal[1]
    input: InputPolicy
    output: OutputPolicy


def load_policy(path: Path) -> Policy:
    """Read and validate a policy file. Raises ValueError naming the file on any problem."""
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: not valid YAML - {exc}") from exc
    try:
        return Policy.model_validate(data)
    except ValidationError as exc:
        raise ValueError(f"{path}: invalid policy\n{exc}") from exc
