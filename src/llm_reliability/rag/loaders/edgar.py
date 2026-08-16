"""Fetch 10-K filings from SEC EDGAR.

Uses EDGAR's documented JSON APIs — no scraping:

    https://www.sec.gov/files/company_tickers.json          ticker -> CIK
    https://data.sec.gov/submissions/CIK##########.json     filing history
    https://www.sec.gov/Archives/edgar/data/...             the filing

SEC requires a User-Agent identifying the requester and asks for no more than ten
requests a second; both are honoured below. Filings are immutable once accepted,
so a cached download stays valid indefinitely — the cache is keyed on accession
number and never needs invalidating.

Raw HTML is cached under `data/raw/` and gitignored. The repository stores a
manifest of accession numbers and content hashes instead of the filings
themselves, so the corpus is reproducible without committing megabytes of it.
"""

from __future__ import annotations

import gzip
import json
import logging
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from ..documents import Document, content_hash
from .html_extract import extract_text

logger = logging.getLogger(__name__)

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"

MIN_REQUEST_INTERVAL = 0.15  # seconds; SEC asks for <= 10 requests/second


@dataclass(frozen=True)
class FilingRef:
    """One filing, before it has been downloaded."""

    ticker: str
    company: str
    cik: int
    accession: str
    document: str
    filed_date: str
    period_end: str

    @property
    def fiscal_year(self) -> int:
        return int(self.period_end[:4])

    @property
    def doc_id(self) -> str:
        return f"{self.ticker}-10K-{self.fiscal_year}"

    @property
    def url(self) -> str:
        return ARCHIVE_URL.format(
            cik=self.cik, accession=self.accession.replace("-", ""), document=self.document
        )


class EdgarClient:
    def __init__(self, user_agent: str, cache_dir: Path) -> None:
        if not user_agent or "@" not in user_agent:
            raise ValueError(
                "SEC requires a User-Agent with a contact email, "
                'e.g. "Jane Doe jane@example.com". Set EDGAR_USER_AGENT.'
            )
        self._ua = user_agent
        self._cache = Path(cache_dir)
        self._last_request = 0.0

    def _get(self, url: str) -> bytes:
        elapsed = time.monotonic() - self._last_request
        if elapsed < MIN_REQUEST_INTERVAL:
            time.sleep(MIN_REQUEST_INTERVAL - elapsed)

        request = urllib.request.Request(
            url, headers={"User-Agent": self._ua, "Accept-Encoding": "gzip, deflate"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            body = response.read()
            encoding = response.headers.get("Content-Encoding")
        self._last_request = time.monotonic()

        return gzip.decompress(body) if encoding == "gzip" else body

    def resolve_cik(self, ticker: str) -> tuple[int, str]:
        entries = json.loads(self._get(TICKERS_URL)).values()
        for entry in entries:
            if entry["ticker"].upper() == ticker.upper():
                return int(entry["cik_str"]), entry["title"]
        raise LookupError(f"No CIK found for ticker {ticker!r}")

    def list_10k_filings(self, ticker: str, limit: int = 3) -> list[FilingRef]:
        """Most recent 10-K filings, newest first."""
        cik, company = self.resolve_cik(ticker)
        recent = json.loads(self._get(SUBMISSIONS_URL.format(cik=cik)))["filings"]["recent"]

        filings = [
            FilingRef(
                ticker=ticker.upper(),
                company=company,
                cik=cik,
                accession=recent["accessionNumber"][i],
                document=recent["primaryDocument"][i],
                filed_date=recent["filingDate"][i],
                period_end=recent["reportDate"][i],
            )
            for i, form in enumerate(recent["form"])
            if form == "10-K"
        ]
        return filings[:limit]

    def fetch(self, ref: FilingRef) -> Document:
        """Download (or read from cache) and extract one filing."""
        cached = self._cache / f"{ref.doc_id}.html"
        if cached.exists():
            html = cached.read_bytes()
            logger.info("cache hit  %s", ref.doc_id)
        else:
            logger.info("downloading %s from %s", ref.doc_id, ref.url)
            html = self._get(ref.url)
            cached.parent.mkdir(parents=True, exist_ok=True)
            cached.write_bytes(html)

        text = extract_text(html)
        return Document(
            doc_id=ref.doc_id,
            text=text,
            metadata={
                "ticker": ref.ticker,
                "company": ref.company,
                "cik": ref.cik,
                "form": "10-K",
                "fiscal_year": ref.fiscal_year,
                "period_end": ref.period_end,
                "filed_date": ref.filed_date,
                "accession": ref.accession,
                "source_url": ref.url,
                "html_sha256": content_hash(html.decode("utf-8", errors="replace")),
            },
        )
