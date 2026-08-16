"""Cut documents into retrievable chunks without destroying what tables mean.

Two rules exist because of what the corpus is:

**Tables are atomic where possible.** Splitting one mid-way strands its header
row, which puts us back to bare numbers with no year attached - the exact failure
the extractor was rewritten to prevent. When a table genuinely exceeds the budget
it is split, and the header row is repeated on every part, the way a spreadsheet
reprints column headings on each printed page.

**Every chunk is prefixed with its provenance** - company, form, fiscal year. The
corpus is four retailers describing near-identical businesses across overlapping
years, and Costco's fiscal year does not even line up with the others', so a bare
paragraph about "inventory turnover" is genuinely ambiguous about who and when.
The prefix costs a few tokens and removes a whole class of confusion.

Both additions live in `Chunk.text` (what gets embedded and shown to the model).
`Chunk.source_text` stays a verbatim contiguous span, so the invariant

    document.span(chunk.char_start, chunk.char_end) == chunk.source_text

holds for every chunk including split tables. That is what lets Phase 2 label
answers by document span instead of chunk id, and survive re-chunking.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .documents import Chunk, Document, make_chunk_id

# bge-small-en-v1.5 truncates at 512 tokens, and truncation is silent - the tail
# of an over-long chunk is simply not represented in its embedding, so it becomes
# unfindable while still appearing in the index.
#
# A chunk's span can reach max_chars + overlap_chars. Table rows tokenise far
# worse than prose ("| 706,413 |" is mostly separators and digit groups), so the
# budget is set against that worst case rather than the prose average. `ingest`
# measures the real token counts and refuses to proceed if any chunk would be
# truncated, so these numbers are checked rather than trusted.
DEFAULT_MAX_CHARS = 1_100
DEFAULT_OVERLAP_CHARS = 180
MIN_CHUNK_CHARS = 80

# How far into a table to look for the row carrying column labels. Filings often
# lead with a spanning title row and one or two blank spacer rows before it.
HEADER_SEARCH_ROWS = 4

# What a column-label row looks like: a year, or period wording.
PERIOD_LABEL = re.compile(r"\b(19|20)\d{2}\b|\b(fiscal|quarter|period|weeks|months)\b", re.I)

# A table's caption ("Consolidated Statements of Income") sits in the prose line
# immediately above it. Carried onto split parts so a chunk says what table it is
# even when no column-label row can be identified.
MAX_TABLE_TITLE_CHARS = 120


def _populated_cells(line_text: str) -> int:
    return sum(1 for cell in line_text.strip("|").split("|") if cell.strip())


@dataclass(frozen=True)
class Line:
    text: str
    start: int
    end: int

    @property
    def is_table(self) -> bool:
        return self.text.startswith("|")


@dataclass(frozen=True)
class Block:
    """Consecutive lines of one kind. Tables are kept together for as long as possible."""

    lines: list[Line]
    is_table: bool

    @property
    def start(self) -> int:
        return self.lines[0].start

    @property
    def end(self) -> int:
        return self.lines[-1].end

    @property
    def n_chars(self) -> int:
        return self.end - self.start

    @property
    def header(self) -> str | None:
        """The row carrying the column labels, repeated when a table must split.

        Selection is by *period label* first - a year, or wording like "Fiscal" or
        "Quarter" - because that is the information a split part actually loses.
        Among candidates, the one with the most populated cells wins.

        The previous version ranked by pipe count, which is identical for every row
        in a table (they are padded to equal width), so `max` always returned the
        first row. On Kroger's statement of shareholders' equity that was a blank
        spacer row, and every split part carried an empty "header" - the repeat
        mechanism running but conveying nothing.
        """
        if not self.is_table:
            return None

        candidates = self.lines[:HEADER_SEARCH_ROWS]
        dated = [line for line in candidates if PERIOD_LABEL.search(line.text)]
        pool = dated or candidates

        best = max(pool, key=lambda line: _populated_cells(line.text))
        return best.text if _populated_cells(best.text) >= 2 else None


def _split_long_line(raw: str, offset: int, max_chars: int) -> list[Line]:
    """Break an over-long line on whitespace, keeping offsets exact."""
    words = list(re.finditer(r"\S+", raw))
    if not words:
        return []

    pieces: list[Line] = []
    first = words[0]
    last = first
    for word in words[1:]:
        if word.end() - first.start() > max_chars:
            pieces.append(
                Line(raw[first.start() : last.end()], offset + first.start(), offset + last.end())
            )
            first = word
        last = word
    pieces.append(
        Line(raw[first.start() : last.end()], offset + first.start(), offset + last.end())
    )
    return pieces


def split_lines(text: str, max_chars: int = DEFAULT_MAX_CHARS) -> list[Line]:
    """Lines with their source offsets, breaking any line too long to fit a chunk.

    Filings contain single paragraphs well past the chunk budget, and a line is
    the smallest unit the packer moves - so without this a long paragraph becomes
    one oversized chunk that the embedder silently truncates.
    """
    lines: list[Line] = []
    offset = 0
    for raw in text.split("\n"):
        stripped = raw.strip()
        if stripped:
            if len(stripped) <= max_chars:
                lines.append(Line(stripped, offset, offset + len(raw)))
            else:
                lines.extend(_split_long_line(raw, offset, max_chars))
        offset += len(raw) + 1
    return lines


def group_blocks(lines: list[Line]) -> list[Block]:
    blocks: list[Block] = []
    current: list[Line] = []
    current_is_table = False

    for line in lines:
        if current and line.is_table != current_is_table:
            blocks.append(Block(current, current_is_table))
            current = []
        current_is_table = line.is_table
        current.append(line)

    if current:
        blocks.append(Block(current, current_is_table))
    return blocks


def context_header(document: Document) -> str:
    meta = document.metadata
    company = meta.get("company", document.doc_id)
    ticker = meta.get("ticker")
    form = meta.get("form", "filing")
    period = meta.get("period_end", meta.get("fiscal_year", ""))
    who = f"{company} ({ticker})" if ticker else company
    return f"{who} - {form}, fiscal year ended {period}"


def _emit(
    document: Document,
    lines: list[Line],
    index: int,
    table_header: str | None,
) -> Chunk:
    start, end = lines[0].start, lines[-1].end
    source_text = document.span(start, end)

    body = source_text
    if table_header and not source_text.lstrip().startswith(table_header):
        body = f"{table_header}\n{source_text}"

    return Chunk(
        chunk_id=make_chunk_id(document.doc_id, source_text, start),
        doc_id=document.doc_id,
        text=f"{context_header(document)}\n\n{body}",
        source_text=source_text,
        char_start=start,
        char_end=end,
        chunk_index=index,
        metadata=dict(document.metadata),
    )


def _split_table(
    block: Block, max_chars: int, title: str | None = None
) -> list[tuple[list[Line], str | None]]:
    """A table too large for one chunk, split with its header repeated.

    `title` is the caption line preceding the table. It is carried onto every part
    so that even a part whose column labels could not be identified still says
    which statement it belongs to.
    """
    header = block.header
    if title:
        header = f"{title}\n{header}" if header else title
    header_cost = len(header) + 1 if header else 0
    body = [line for line in block.lines if line.text != header]

    parts: list[tuple[list[Line], str | None]] = []
    current: list[Line] = []
    size = 0
    for line in body:
        cost = len(line.text) + 1
        if current and size + cost + header_cost > max_chars:
            parts.append((current, header))
            current, size = [], 0
        current.append(line)
        size += cost
    if current:
        parts.append((current, header))
    return parts


def _overlap_tail(document: Document, lines: list[Line], overlap_chars: int) -> list[Line]:
    """The trailing ~`overlap_chars` of a chunk, so a sentence split across a
    boundary still appears whole in one of the two chunks.

    Deliberately measured in characters rather than whole lines. Filing paragraphs
    routinely run longer than the overlap budget, so a line-granular version finds
    no line small enough to carry and silently produces no overlap at all - which
    is how this was originally written, and what the tests caught.

    Table rows are excluded: carrying one forward copies figures away from their
    header row, recreating the bare-numbers ambiguity in a second chunk.
    """
    if not lines or lines[-1].is_table:
        return []

    end = lines[-1].end
    floor = lines[0].start
    start = max(floor, end - overlap_chars)

    if start > floor:
        # Don't begin mid-word.
        space = document.text.find(" ", start, end)
        if space == -1:
            return []
        start = space + 1

    text = document.text[start:end].strip()
    if len(text) < MIN_CHUNK_CHARS // 2:
        return []
    return [Line(text, start, end)]


def chunk_document(
    document: Document,
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> list[Chunk]:
    """Split one document, packing blocks greedily and never orphaning a table header.

    A chunk's source span can reach `max_chars + overlap_chars`: overlap is
    prepended to the following chunk rather than counted against its budget. Keep
    the sum under the embedding model's token limit.
    """
    # The provenance header and any repeated table header are embedded too, so
    # they have to come out of the budget. Charging only the source span is what
    # let four chunks past the limit on the first real run.
    reserve = len(context_header(document)) + 2
    max_chars = max(MIN_CHUNK_CHARS * 2, max_chars - reserve)

    blocks = group_blocks(split_lines(document.text, max_chars))
    chunks: list[Chunk] = []

    pending: list[Line] = []
    pending_size = 0

    def flush() -> None:
        nonlocal pending, pending_size
        if pending and (pending[-1].end - pending[0].start) >= MIN_CHUNK_CHARS:
            chunks.append(_emit(document, pending, len(chunks), None))
        pending, pending_size = [], 0

    previous_prose: str | None = None

    for block in blocks:
        # A table larger than the budget: flush what is pending, then split it
        # into parts that each carry the header row and the table's caption.
        if block.is_table and block.n_chars > max_chars:
            flush()
            for lines, header in _split_table(block, max_chars, previous_prose):
                chunks.append(_emit(document, lines, len(chunks), header))
            continue

        if not block.is_table:
            tail = block.lines[-1].text
            previous_prose = tail if len(tail) <= MAX_TABLE_TITLE_CHARS else None

        # A table that fits: keep it whole, starting a new chunk if it will not
        # fit alongside what is already pending.
        if block.is_table and pending and pending_size + block.n_chars > max_chars:
            flush()

        for line in block.lines:
            cost = len(line.text) + 1
            if pending and pending_size + cost > max_chars:
                tail = [] if block.is_table else _overlap_tail(document, pending, overlap_chars)
                flush()
                pending = list(tail)
                pending_size = sum(len(item.text) + 1 for item in pending)
            pending.append(line)
            pending_size += cost

    flush()
    return chunks


def chunk_documents(documents: list[Document], **kwargs: int) -> list[Chunk]:
    return [chunk for document in documents for chunk in chunk_document(document, **kwargs)]
