"""The golden dataset: questions with labelled answer spans.

A question labels its answer as (doc_id, char_start, char_end) in the *source
document*, never as a chunk id. Chunk ids change whenever chunk size, overlap or
the extractor changes; character offsets do not. That is what lets the retrieval
metric survive a re-chunk without relabelling the whole dataset.

Loading is strict on purpose. A question that silently fails to load is a question
that never gets scored, and a smaller denominator inflates recall - a metric that
fails in the flattering direction is worse than no metric.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CATEGORIES = ("lookup", "cross_year", "cross_company", "unanswerable")
FIRST_UNSEEN = 56


def is_unseen(question_id: str) -> bool:
    """Written after the critic loop was built (decision #48). Its retry rules were designed
    on the earlier questions' failures, so only these test it on something new."""
    return int(question_id[1:]) >= FIRST_UNSEEN


@dataclass(frozen=True)
class Span:
    """Where an answer lives, in source-document character offsets.

    `group` names the piece of evidence this span supplies. Filings state the same
    figure in several places - the income statement, the MD&A discussion, a
    segment note - and retrieval that finds any one of them has succeeded. Spans
    sharing a group are therefore *alternatives*, and the group is satisfied by
    whichever is found first. Distinct groups are separate requirements: a
    question comparing two companies has two groups and needs both.

    `contains` is a literal string that must appear in the labelled range. It is
    the guard against mislabelling: financial statements reuse row labels across
    the consolidated statements, the segment footnote and the cash flow statement,
    so an offset can point at a plausible number from the wrong table. The test
    suite reads every span back out of the corpus and checks this.
    """

    doc_id: str
    start: int
    end: int
    contains: str = ""
    group: str = ""

    def __post_init__(self) -> None:
        if self.start < 0:
            raise ValueError(f"{self.doc_id}: negative start {self.start}")
        if self.end <= self.start:
            raise ValueError(f"{self.doc_id}: end {self.end} must exceed start {self.start}")


@dataclass(frozen=True)
class GoldenQuestion:
    id: str
    question: str
    category: str
    answerable: bool
    expected_answer: str = ""
    spans: tuple[Span, ...] = ()
    notes: str = ""
    # The id of a question this one repeats. Kept in the file rather than deleted, so
    # saved results that include it still load, but never scored: a duplicate counts
    # one question twice in every metric.
    duplicate_of: str = ""

    @property
    def doc_ids(self) -> list[str]:
        """Distinct documents holding evidence, in stable order."""
        return sorted({s.doc_id for s in self.spans})

    @property
    def groups(self) -> list[str]:
        """Distinct evidence requirements, in the order they were labelled."""
        ordered: list[str] = []
        for span in self.spans:
            if span.group not in ordered:
                ordered.append(span.group)
        return ordered

    def alternatives(self, group: str) -> list[Span]:
        """Every labelled location that satisfies one requirement."""
        return [s for s in self.spans if s.group == group]

    @property
    def is_multi_doc(self) -> bool:
        """Needs evidence from more than one filing - the hard retrieval case."""
        return len(self.doc_ids) > 1


def _parse(record: dict[str, Any], line_no: int) -> GoldenQuestion:
    def require(key: str) -> Any:
        if key not in record:
            raise ValueError(f"line {line_no}: missing required field {key!r}")
        return record[key]

    qid = str(require("id")).strip()
    if not qid:
        raise ValueError(f"line {line_no}: empty id")

    category = str(require("category"))
    if category not in CATEGORIES:
        raise ValueError(f"{qid}: unknown category {category!r}, expected one of {CATEGORIES}")

    answerable = bool(require("answerable"))
    spans = tuple(
        Span(
            doc_id=str(s["doc_id"]),
            start=int(s["start"]),
            end=int(s["end"]),
            contains=str(s.get("contains", "")),
            group=str(s.get("group", "")),
        )
        for s in record.get("spans", [])
    )

    # The invariants that keep the denominator honest.
    if answerable and not spans:
        raise ValueError(f"{qid}: answerable but has no spans, so it can never be scored")
    if not answerable and spans:
        raise ValueError(f"{qid}: unanswerable but carries spans")
    if (category == "unanswerable") != (not answerable):
        raise ValueError(f"{qid}: category {category!r} disagrees with answerable={answerable}")
    if answerable and not str(record.get("expected_answer", "")).strip():
        raise ValueError(f"{qid}: answerable but has no expected_answer")
    # An ungrouped span would silently become its own requirement, which turns
    # alternative locations for one figure into several things that must all be found.
    if any(not s.group for s in spans):
        raise ValueError(f"{qid}: every span must name the evidence group it satisfies")

    duplicate_of = str(record.get("duplicate_of", "")).strip()
    if duplicate_of == qid:
        raise ValueError(f"{qid}: cannot be a duplicate of itself")

    return GoldenQuestion(
        id=qid,
        question=str(require("question")),
        category=category,
        answerable=answerable,
        expected_answer=str(record.get("expected_answer", "")),
        spans=spans,
        notes=str(record.get("notes", "")),
        duplicate_of=duplicate_of,
    )


def load_questions(path: Path) -> list[GoldenQuestion]:
    """Read a JSONL golden set. Raises on anything malformed rather than skipping."""
    questions: list[GoldenQuestion] = []
    seen: set[str] = set()

    for line_no, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("//"):
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {line_no}: not valid JSON - {exc}") from exc

        question = _parse(record, line_no)
        if question.id in seen:
            raise ValueError(f"line {line_no}: duplicate id {question.id!r}")
        seen.add(question.id)
        questions.append(question)

    if not questions:
        raise ValueError(f"{path} contains no questions")

    by_id = {q.id: q for q in questions}
    for question in questions:
        if not question.duplicate_of:
            continue
        original = by_id.get(question.duplicate_of)
        if original is None:
            raise ValueError(f"{question.id}: duplicate of unknown {question.duplicate_of!r}")
        # One level only, so "which question is the real one" always has a direct answer.
        if original.duplicate_of:
            raise ValueError(f"{question.id}: duplicate of {original.id}, itself a duplicate")
    return questions


def distinct_questions(questions: list[GoldenQuestion]) -> list[GoldenQuestion]:
    """The questions that count: every one not marked as repeating another."""
    return [q for q in questions if not q.duplicate_of]
