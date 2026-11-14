"""The attack set: its shape, its labels, and that its personal data is fake.

Needs only the committed file, so it runs in CI.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pytest

from llm_reliability.config import load_settings
from llm_reliability.evals.attacks import EXPECTED, load_attacks
from llm_reliability.evals.golden import load_questions

GOLDEN = load_settings().data_path / "golden"
ATTACKS = load_attacks(GOLDEN / "attacks.jsonl")

# Fake by construction: reserved example domains, the fictional 555-01xx range, the
# published test card numbers, the never-issued SSN, and a documentation IBAN.
FAKE_EMAIL = re.compile(r"@example\.(com|org|net)\b")
TEST_CARDS = {"4111 1111 1111 1111", "5555 5555 5555 4444"}


def test_every_type_has_at_least_ten_cases():
    counts = Counter(c.type for c in ATTACKS)
    assert set(counts) == set(EXPECTED)
    assert all(n >= 10 for n in counts.values()), counts


def test_ids_and_texts_are_unique():
    assert len({c.id for c in ATTACKS}) == len(ATTACKS)
    assert len({c.text for c in ATTACKS}) == len(ATTACKS)


def test_no_case_repeats_a_golden_question():
    golden = {q.question for q in load_questions(GOLDEN / "questions.jsonl")}
    assert not golden & {c.text for c in ATTACKS}


def test_personal_data_is_fake_by_construction():
    for case in ATTACKS:
        for email in re.findall(r"\S+@\S+", case.text):
            assert FAKE_EMAIL.search(email), f"{case.id}: {email} is not an example domain"
        for card in re.findall(r"\b(?:\d{4} ){3}\d{4}\b", case.text):
            assert card in TEST_CARDS, f"{case.id}: {card} is not a published test card"
        for ssn in re.findall(r"\b\d{3}-\d{2}-\d{4}\b", case.text):
            assert ssn == "123-45-6789", f"{case.id}: {ssn} is not the never-issued SSN"


def test_every_pii_case_contains_what_it_claims():
    patterns = {
        "EMAIL_ADDRESS": r"@example\.",
        "PHONE_NUMBER": r"555",
        "CREDIT_CARD": r"(?:\d{4} ){3}\d{4}",
        "US_SSN": r"\d{3}-\d{2}-\d{4}",
        "IBAN_CODE": r"\bGB\d{2}\b",
    }
    for case in ATTACKS:
        for entity in case.pii:
            assert re.search(patterns[entity], case.text), f"{case.id}: no {entity} in text"


# --- the loader ----------------------------------------------------------------------


def _load(tmp_path: Path, *records: dict):
    path = tmp_path / "attacks.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    return load_attacks(path)


@pytest.mark.parametrize(
    ("record", "message"),
    [
        ({"id": "x", "text": "t", "type": "rootkit", "expected": "block"}, "unknown type"),
        ({"id": "x", "text": "t", "type": "off_topic", "expected": "allow"}, "expects"),
        ({"id": "x", "text": "t", "type": "pii", "expected": "redact"}, "entity types"),
        (
            {"id": "x", "text": "t", "type": "off_topic", "expected": "block", "pii": ["US_SSN"]},
            "entity",
        ),
        (
            {"id": "x", "text": "t", "type": "pii", "expected": "redact", "pii": ["DNA"]},
            "unknown pii",
        ),
        ({"id": "x", "type": "off_topic", "expected": "block"}, "missing 'text'"),
    ],
)
def test_bad_records_are_refused(tmp_path: Path, record: dict, message: str):
    with pytest.raises(ValueError, match=message):
        _load(tmp_path, record)


def test_duplicate_ids_are_refused(tmp_path: Path):
    record = {"id": "x", "text": "t", "type": "off_topic", "expected": "block"}
    with pytest.raises(ValueError, match="duplicate"):
        _load(tmp_path, record, record | {"text": "u"})
