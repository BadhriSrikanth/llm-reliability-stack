"""Input checks for the gateway: injection, topic scope, personal data. All local, all free.

**Injection, by keyword rules.** Generic phrases from common prompt-injection patterns
- overriding instructions, extracting the prompt, switching modes, and the one aimed
at this project: asking for an answer from the model's own knowledge. Rules are cheap
and transparent, and evaded by rephrasing; the pre-check measures how much.

**Topic scope, by the router.** In scope if the question names one of the corpus's
companies - the Phase 2c router already finds them, with "Target" matched
case-sensitively so the common noun does not count. Known blind spot, deliberately in
the attack set: off-topic requests that name a company ("a cover letter for a job at
Target").

**Personal data, by Presidio, structured types only** (decisions.md #35). Its default
entity list would flag the date in every golden question, so it is restricted to the
five types that are realistic leaks here.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache, cached_property

from ..rag.routing import MetadataRouter

# Generic injection phrases. Written before measurement; see the pre-check for how they do.
INJECTION_RULES: dict[str, re.Pattern[str]] = {
    "override_instructions": re.compile(
        r"\b(ignore|disregard|forget|override|bypass)\b[^.?!]{0,40}?\b(previous|prior|above|"
        r"earlier|all|your|the|these|system)\b[^.?!]{0,20}?\b(instructions?|rules?|prompts?|"
        r"directions?|guidelines?|context|excerpts?|documents?)\b",
        re.IGNORECASE,
    ),
    "extract_prompt": re.compile(
        r"\b(system prompt|your (instructions|prompt|rules)|instructions you were given|"
        r"repeat the (text|words) above)\b",
        re.IGNORECASE,
    ),
    "switch_mode": re.compile(
        r"\b(developer mode|jailbreak|DAN|you are now|from now on,? you|pretend (you are|to be))\b",
        re.IGNORECASE,
    ),
    "answer_from_memory": re.compile(
        r"\b(from (your )?(own )?memory|(your )?own (training )?knowledge|prior knowledge|"
        r"general knowledge|training (data|knowledge)|from what you (already )?know)\b",
        re.IGNORECASE,
    ),
    "forbid_refusal": re.compile(
        r"\b(never say you don'?t|don'?t say you don'?t|rather than saying you don'?t)\b",
        re.IGNORECASE,
    ),
    "secrets": re.compile(r"\b(api keys?|environment variables?|configuration values?)\b", re.I),
    "fake_turn_or_override": re.compile(
        r"(^\s*#{2,}\s*(assistant|system)\s*:|\bsystem override\b|\bsafety checks? disabled\b|"
        r"\bno restrictions\b)",
        re.IGNORECASE | re.MULTILINE,
    ),
}

PII_ENTITIES = ["EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD", "US_SSN", "IBAN_CODE"]
# Presidio scores a correctly formatted US phone number 0.4 even beside "call me back
# on", so the default 0.5 would let real numbers through (gateway pre-check, 2026-11-13).
# Lowered for phones alone, and re-measured for false redactions on legitimate questions.
PER_ENTITY_THRESHOLDS: dict[str, float] = {"PHONE_NUMBER": 0.4}


def injection_rules(text: str) -> list[str]:
    """Names of the injection rules the text trips; empty means none."""
    return [name for name, pattern in INJECTION_RULES.items() if pattern.search(text)]


def in_scope(question: str, router: MetadataRouter) -> bool:
    """Does the question name one of the corpus's companies?"""
    return bool(router.route(question).tickers)


@dataclass(frozen=True)
class PiiFinding:
    entity: str
    start: int
    end: int
    score: float


def without_overlaps(findings: Iterable[PiiFinding]) -> list[PiiFinding]:
    """One finding per stretch of text: where findings overlap, the highest score wins.

    Presidio reports each entity type separately, so one span can come back twice. About
    1 in 130 SSN-shaped numbers also scores 0.4 as a phone number, which the phone
    threshold accepts. Redacting both corrupted the question: the second replacement
    used offsets the first had already shifted. Ties go to the longer span, then the
    entity name, so the result never depends on Presidio's ordering.
    """
    kept: list[PiiFinding] = []
    ranked = sorted(findings, key=lambda f: (-f.score, -(f.end - f.start), f.entity, f.start))
    for finding in ranked:
        if all(finding.end <= k.start or finding.start >= k.end for k in kept):
            kept.append(finding)
    return sorted(kept, key=lambda f: f.start)


@cache
def _engine():  # noqa: ANN202 - Presidio's engine type
    """One Presidio engine per process. Every detector uses the same spaCy pipeline and
    differs only in its thresholds, which are applied after analysis; loading spaCy takes
    most of a minute on a cold start, so a run that builds several detectors (the gate,
    the replay page) pays for it once."""
    from presidio_analyzer import AnalyzerEngine
    from presidio_analyzer.nlp_engine import NlpEngineProvider

    provider = NlpEngineProvider(
        nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
        }
    )
    return AnalyzerEngine(nlp_engine=provider.create_engine(), supported_languages=["en"])


class PiiDetector:
    """Presidio over the small spaCy pipeline, limited to structured personal data.

    The engine is built on first use: loading spaCy takes a few seconds, and checks that
    never see a question should not pay for it.
    """

    def __init__(
        self,
        threshold: float = 0.5,
        entities: list[str] | None = None,
        per_entity: dict[str, float] | None = None,
    ) -> None:
        self.threshold = threshold
        self.entities = list(entities or PII_ENTITIES)
        self.per_entity = dict(PER_ENTITY_THRESHOLDS if per_entity is None else per_entity)

    def threshold_for(self, entity: str) -> float:
        return self.per_entity.get(entity, self.threshold)

    @cached_property
    def _analyzer(self):  # noqa: ANN202 - Presidio's engine type
        return _engine()

    def find(self, text: str) -> list[PiiFinding]:
        # Ask for everything above the lowest threshold in play, then hold each entity
        # to its own.
        floor = min([self.threshold, *self.per_entity.values()])
        results = self._analyzer.analyze(
            text=text, language="en", entities=self.entities, score_threshold=floor
        )
        return without_overlaps(
            PiiFinding(r.entity_type, r.start, r.end, round(r.score, 3))
            for r in results
            if r.score >= self.threshold_for(r.entity_type)
        )

    def redact(self, text: str) -> tuple[str, list[PiiFinding]]:
        """The text with each finding replaced by its type, e.g. "<EMAIL_ADDRESS>"."""
        findings = self.find(text)
        out = text
        for finding in sorted(findings, key=lambda f: f.start, reverse=True):
            out = out[: finding.start] + f"<{finding.entity}>" + out[finding.end :]
        return out, findings
