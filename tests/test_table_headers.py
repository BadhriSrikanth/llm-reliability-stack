"""Header selection for split tables.

Both behaviours here were bugs found by benchmarking against LangChain's splitter
rather than by any test - the repeat mechanism was running and conveying nothing.
"""

from __future__ import annotations

from llm_reliability.rag.chunking import chunk_document, group_blocks, split_lines
from llm_reliability.rag.documents import Document
from llm_reliability.rag.loaders.html_extract import extract_text

META = {"company": "Kroger Co.", "ticker": "KR", "form": "10-K", "period_end": "2026-01-31"}


def _blocks(text: str):
    return group_blocks(split_lines(text))


def test_header_prefers_the_row_with_period_labels():
    # The first row is a spanning title; the second carries the years. Ranking by
    # pipe count picked the first, because every row is padded to equal width.
    table = "\n".join(
        [
            "| Fiscal Years Ended | | | |",
            "| (Amounts in millions) | 2026 | 2025 | 2024 |",
            "| Net sales | 706,413 | 674,538 | 642,637 |",
        ]
    )
    assert _blocks(table)[0].header == "| (Amounts in millions) | 2026 | 2025 | 2024 |"


def test_blank_spacer_rows_are_never_chosen_as_the_header():
    table = "\n".join(
        [
            "| | | | |",
            "| | | | |",
            "| Balances at February 3, 2024 | 1,918 | 3,922 | 11,601 |",
            "| Stock options exercised | 127 | 84 | 92 |",
        ]
    )
    header = _blocks(table)[0].header
    assert header is None or header.strip("| ").strip() != ""


def test_header_is_none_rather_than_meaningless():
    # Better to carry nothing than to repeat an empty row on every part.
    table = "| | |\n| | |"
    assert _blocks(table)[0].header is None


def test_split_table_parts_carry_the_caption_when_no_header_exists():
    rows = "\n".join(f"| Row {i} | {i}00 | {i}10 |" for i in range(200))
    document = Document(
        doc_id="KR-10K-2026",
        text=f"Consolidated Statements of Shareholders' Equity\n{rows}",
        metadata=META,
    )
    chunks = chunk_document(document)
    assert len(chunks) > 1
    for chunk in chunks[1:]:
        assert "Consolidated Statements of Shareholders' Equity" in chunk.text


def test_zero_width_spacers_do_not_survive_extraction():
    # Filings use U+200B as an invisible spacer inside cells. It is not whitespace,
    # so .strip() leaves it and the cell counts as populated - which defeats
    # spacer-column removal and inflates the table's width several times over.
    html = (
        "<table><tr><td>Stock options exercised</td><td>​</td><td>127</td>"
        "<td>​</td><td>84</td></tr></table>"
    )
    assert extract_text(html) == "| Stock options exercised | 127 | 84 |"


def test_other_invisible_characters_are_stripped_too():
    html = "<p>Total­ revenues‍ were﻿ $713.2 billion.</p>"
    assert extract_text(html) == "Total revenues were $713.2 billion."
