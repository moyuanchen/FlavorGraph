"""Unpaywall API client — finds legal Open Access full-text URLs."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import httpx

from flavorgraph.acquire.pdf_extractor import PDFExtractor

logger = logging.getLogger(__name__)

UNPAYWALL_API = "https://api.unpaywall.org/v2"


class UnpaywallClient:
    """Finds OA versions of papers via Unpaywall and extracts text from PDFs."""

    def __init__(self, email: str):
        self.email = email
        self.pdf_extractor = PDFExtractor()

    def try_full_text(self, doi: str) -> str | None:
        """Look up DOI on Unpaywall, try OA PDF URLs (repos first), extract text."""
        if not doi:
            return None

        pdf_urls = self._find_oa_pdf_urls(doi)
        if not pdf_urls:
            return None

        for url in pdf_urls:
            text = self._download_and_extract(url, doi)
            if text:
                return text

        return None

    def _find_oa_pdf_urls(self, doi: str) -> list[str] | None:
        """Query Unpaywall API for OA PDF URLs, repos first."""
        url = f"{UNPAYWALL_API}/{doi}"
        try:
            resp = httpx.get(
                url,
                params={"email": self.email},
                timeout=15,
                follow_redirects=True,
            )
            if resp.status_code == 404:
                logger.debug("Unpaywall: no record for DOI %s", doi)
                return None
            resp.raise_for_status()
            data = resp.json()
        except Exception:
            logger.debug("Unpaywall API failed for %s", doi, exc_info=True)
            return None

        if not data.get("is_oa"):
            logger.debug("Unpaywall: %s is not OA", doi)
            return None

        locations = data.get("oa_locations", [])

        # Prefer repository copies (PMC, institutional repos) — no bot protection
        # Then fall back to publisher URLs
        repo_urls = []
        publisher_urls = []
        for loc in locations:
            pdf_url = loc.get("url_for_pdf")
            if not pdf_url:
                continue
            if loc.get("host_type") == "repository":
                repo_urls.append(pdf_url)
            else:
                publisher_urls.append(pdf_url)

        all_urls = repo_urls + publisher_urls
        if all_urls:
            logger.debug("Unpaywall: %d PDF URLs for %s (repo: %d, publisher: %d)",
                         len(all_urls), doi, len(repo_urls), len(publisher_urls))
            return all_urls

        logger.debug("Unpaywall: OA exists for %s but no PDF URLs found", doi)
        return None

    def _download_and_extract(self, pdf_url: str, doi: str) -> str | None:
        """Download PDF from URL and extract text."""
        try:
            resp = httpx.get(
                pdf_url,
                timeout=60,
                follow_redirects=True,
                headers={
                    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
                    "Accept": "application/pdf,*/*",
                },
            )
            resp.raise_for_status()

            content_type = resp.headers.get("content-type", "").lower()
            is_pdf = "pdf" in content_type or "octet-stream" in content_type or pdf_url.endswith(".pdf")
            if not is_pdf and "html" in content_type:
                logger.debug("Unpaywall: got HTML instead of PDF for %s from %s", doi, pdf_url)
                return None

            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
                f.write(resp.content)
                tmp_path = Path(f.name)

            try:
                text = self.pdf_extractor.extract_text(tmp_path)
                if text and len(text.strip()) > 200:
                    logger.info("Unpaywall: extracted %d chars from PDF for %s", len(text), doi)
                    return text
                logger.debug("Unpaywall: PDF text too short for %s (%d chars)", doi, len(text) if text else 0)
                return None
            finally:
                tmp_path.unlink(missing_ok=True)

        except Exception:
            logger.debug("Unpaywall: PDF download/extraction failed for %s", doi, exc_info=True)
            return None
