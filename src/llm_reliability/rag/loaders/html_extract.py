"""HTML to text, without losing what tables were showing.

The naive approach — `soup.get_text()` — flattens a financial table into a column
of bare numbers with the year headings stranded somewhere above:

    Cost of sales
    535,395
    511,753
    490,142

Which figure is which year is unrecoverable from that. A chunk containing it looks
perfectly relevant to "cost of sales in fiscal 2024" and the model has to guess.
The retrieved evidence is real, the answer is wrong, and nothing about the output
reveals why — the failure is invisible from the metrics.

So tables are rendered as pipe-delimited rows with their header row attached,
which is what the rendered page showed a human reader anyway. Nothing is
summarised, reworded, or invented; only layout the text conversion destroyed is
restored, identically for every document.
"""

from __future__ import annotations

import re

from bs4 import BeautifulSoup, Tag

# Inline XBRL metadata: machine-readable accounting tags carrying no prose. In a
# Walmart 10-K this is the first ~6% of the extracted characters — namespace URLs,
# date fragments, security identifiers such as "wmt:A2550NotesDue2026Member".
HIDDEN_TAGS = ("ix:header", "ix:hidden")

BLOCK_TAGS = {"p", "div", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "br"}

# Zero-width spaces, joiners, bidi marks, soft hyphens, BOMs. Filings use these as
# invisible spacers inside table cells. They are not whitespace, so `.strip()`
# leaves them behind and the cell counts as populated - which defeats the
# spacer-column removal below and inflates a table to several times its real
# width. Kroger's statement of shareholders' equity came out 25 columns wide,
# almost all of it these.
INVISIBLE = re.compile(r"[­​-‏ -‮⁠-⁯﻿]")


def _strip_invisible(text: str) -> str:
    return INVISIBLE.sub("", text)


def _clean_cell(cell: Tag) -> str:
    text = cell.get_text(" ", strip=True)
    text = _strip_invisible(text).replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip()


def _compact(cells: list[str]) -> list[str]:
    """Strip the spacer cells SEC tables use for visual alignment.

    Filings put currency symbols, percent signs and blank padding in cells of
    their own. Left in place they shift each data row relative to the header, so
    "Net sales" ends up under "2026" while its first figure sits under "2025" —
    which reintroduces exactly the year ambiguity this module exists to prevent.
    Currency is dropped (the header states the units), percent signs are folded
    back onto the number they belong to, and blanks are removed.
    """
    out: list[str] = []
    for cell in cells:
        if not cell or cell in {"$", "(", ")"}:
            continue
        if cell == "%" and out:
            out[-1] = f"{out[-1]}%"
            continue
        out.append(cell)
    return out


def _table_rows(table: Tag) -> list[list[str]]:
    rows: list[list[str]] = []
    for tr in table.find_all("tr"):
        cells = _compact([_clean_cell(td) for td in tr.find_all(["td", "th"])])
        if cells:
            rows.append(cells)
    if not rows:
        return []

    width = max(len(r) for r in rows)
    return [r + [""] * (width - len(r)) for r in rows]


def render_table(table: Tag) -> str:
    """A table as pipe-delimited rows, header first. Empty string if it holds no data."""
    rows = _table_rows(table)
    if not rows:
        return ""
    # A single-column table is a layout wrapper, not data — emit it as plain lines.
    if len(rows[0]) == 1:
        return "\n".join(r[0] for r in rows if r[0])
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


def extract_text(html: str | bytes) -> str:
    """Readable text for one HTML filing, with table structure preserved."""
    soup = BeautifulSoup(html, "html.parser")

    for name in HIDDEN_TAGS:
        for tag in soup.find_all(name):
            tag.decompose()
    for tag in soup(["script", "style"]):
        tag.decompose()
    for tag in soup.find_all(style=re.compile(r"display\s*:\s*none", re.I)):
        tag.decompose()

    parts: list[str] = []
    for table in soup.find_all("table"):
        rendered = render_table(table)
        placeholder = soup.new_tag("p")
        placeholder.string = f"\x00TABLE{len(parts)}\x00"
        parts.append(rendered)
        table.replace_with(placeholder)

    for tag in soup.find_all(BLOCK_TAGS):
        tag.insert_before("\n")
        tag.insert_after("\n")

    text = soup.get_text()
    text = _strip_invisible(text).replace("\xa0", " ")

    def restore(match: re.Match[str]) -> str:
        rendered = parts[int(match.group(1))]
        return f"\n{rendered}\n" if rendered else ""

    text = re.sub(r"\x00TABLE(\d+)\x00", restore, text)

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
