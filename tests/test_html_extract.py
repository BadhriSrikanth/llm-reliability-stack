"""The extraction behaviour these tests pin down is not cosmetic.

Naive HTML-to-text flattens a financial table into bare numbers with the year
headings stranded elsewhere in the document. A chunk containing them looks
relevant, contains real figures, and gives the model no way to tell which year is
which — so it guesses, confidently, and the failure is invisible downstream.
"""

from __future__ import annotations

from llm_reliability.rag.loaders.html_extract import extract_text

INCOME_STATEMENT = """
<html><body>
<p>Consolidated Statements of Income</p>
<table>
  <tr><td>(Amounts in millions)</td><td>2026</td><td></td><td>2025</td><td></td><td>2024</td></tr>
  <tr><td>Net sales</td><td>$</td><td>706,413</td><td>$</td><td>674,538</td><td>$</td>
      <td>642,637</td></tr>
  <tr><td>Cost of sales</td><td></td><td>535,395</td><td></td><td>511,753</td><td></td>
      <td>490,142</td></tr>
</table>
</body></html>
"""


def _row(text: str, label: str) -> str:
    return next(line for line in text.splitlines() if line.startswith(f"| {label} |"))


def test_year_headers_stay_attached_to_their_numbers():
    text = extract_text(INCOME_STATEMENT)
    header = _row(text, "(Amounts in millions)")
    cost = _row(text, "Cost of sales")

    # The columns must align, or "Cost of sales" sits under 2026 while its first
    # figure sits under 2025 — reintroducing the ambiguity this module prevents.
    assert header.split("|")[2:5] == [" 2026 ", " 2025 ", " 2024 "]
    assert cost.split("|")[2:5] == [" 535,395 ", " 511,753 ", " 490,142 "]


def test_currency_and_spacer_cells_do_not_shift_columns():
    # "Net sales" has a $ before every figure; "Cost of sales" has none. Left in,
    # the two rows would be offset from each other.
    text = extract_text(INCOME_STATEMENT)
    assert len(_row(text, "Net sales").split("|")) == len(_row(text, "Cost of sales").split("|"))


def test_percent_signs_fold_onto_their_number():
    html = "<table><tr><td>Gross margin</td><td>24.1</td><td>%</td></tr></table>"
    assert "| Gross margin | 24.1% |" in extract_text(html)


def test_inline_xbrl_metadata_is_dropped():
    html = """
    <html><body>
      <ix:header><div>wmt:A2550NotesDue2026Member iso4217:USD xbrli:shares</div></ix:header>
      <p>Real prose survives.</p>
    </body></html>
    """
    text = extract_text(html)
    assert "Real prose survives." in text
    assert "NotesDue2026Member" not in text
    assert "xbrli" not in text


def test_hidden_elements_are_dropped():
    html = '<body><div style="display:none">hidden junk</div><p>visible</p></body>'
    text = extract_text(html)
    assert "visible" in text
    assert "hidden junk" not in text


def test_single_column_tables_render_as_plain_lines():
    # Filings use one-column tables purely for layout; pipes there are noise.
    html = "<table><tr><td>Item 7. Management's Discussion</td></tr></table>"
    assert extract_text(html) == "Item 7. Management's Discussion"


def test_empty_tables_disappear_entirely():
    html = "<body><p>before</p><table><tr><td></td><td></td></tr></table><p>after</p></body>"
    text = extract_text(html)
    assert "|" not in text
    assert "before" in text and "after" in text


def test_prose_is_left_alone():
    prose = "During fiscal 2026, we generated total revenues of $713.2 billion."
    assert extract_text(f"<p>{prose}</p>") == prose


def test_block_elements_do_not_run_words_together():
    html = "<div><p>first sentence</p><p>second sentence</p></div>"
    text = extract_text(html)
    assert "sentencesecond" not in text
