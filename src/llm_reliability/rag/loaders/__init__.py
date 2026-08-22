"""Corpus-specific loading. Everything downstream only sees `Document`s.

Swapping the corpus means adding a module here and nothing else — chunking,
embedding, retrieval and evaluation never learn what a 10-K is.
"""

from .edgar import EdgarClient, FilingRef
from .html_extract import extract_text, render_table

__all__ = ["EdgarClient", "FilingRef", "extract_text", "render_table"]
