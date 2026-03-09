"""Download full-text papers from PubMed Central Open Access."""

from __future__ import annotations

import logging
import re
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from flavorgraph.acquire.pdf_extractor import PDFExtractor

logger = logging.getLogger(__name__)

PMC_OA_URL = "https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi"
PMC_BIOC_URL = "https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_xml"


class PMCDownloader:
    def __init__(self, email: str):
        self.email = email
        self.pdf_extractor = PDFExtractor()

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, max=30),
        retry=retry_if_exception_type(httpx.HTTPStatusError),
    )
    def try_open_access(self, doi: str) -> str | None:
        """Try to get full text from PMC Open Access. Returns text or None."""
        if not doi:
            return None

        # First, find the PMC ID for this DOI
        pmc_id = self._doi_to_pmcid(doi)
        if not pmc_id:
            logger.debug("No PMC ID found for DOI: %s", doi)
            return None

        # Try BioC XML API for structured full text
        text = self._fetch_bioc(pmc_id)
        if text:
            return text

        # Fallback: try OA service for PDF link
        text = self._try_oa_pdf(pmc_id)
        if text:
            return text

        logger.debug("No full text available from PMC for %s", pmc_id)
        return None

    def _doi_to_pmcid(self, doi: str) -> str | None:
        """Convert a DOI to a PMC ID using the NCBI ID converter."""
        url = "https://www.ncbi.nlm.nih.gov/pmc/utils/idconv/v1.0/"
        try:
            resp = httpx.get(
                url,
                params={"ids": doi, "format": "json", "email": self.email},
                timeout=15,
                follow_redirects=True,
            )
            resp.raise_for_status()
            data = resp.json()
            records = data.get("records", [])
            if records and "pmcid" in records[0]:
                return records[0]["pmcid"]
        except Exception:
            logger.debug("ID conversion failed for DOI: %s", doi, exc_info=True)
        return None

    def _fetch_bioc(self, pmc_id: str) -> str | None:
        """Fetch full text via BioC XML API and extract body text."""
        url = f"{PMC_BIOC_URL}/{pmc_id}/unicode"
        try:
            resp = httpx.get(url, timeout=30)
            resp.raise_for_status()
            return self._parse_bioc_xml(resp.text)
        except Exception:
            logger.debug("BioC fetch failed for %s", pmc_id, exc_info=True)
            return None

    def _parse_bioc_xml(self, xml_text: str) -> str | None:
        """Extract body text from BioC XML, dropping references section."""
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError:
            return None

        passages = []
        for passage in root.findall(".//passage"):
            infon_type = None
            for infon in passage.findall("infon"):
                if infon.get("key") == "section_type":
                    infon_type = (infon.text or "").upper()

            # Skip references, supplementary, etc.
            if infon_type in ("REF", "SUPPL", "COMP_INT", "AUTH_CONT", "ACK_FUND"):
                continue

            text_el = passage.find("text")
            if text_el is not None and text_el.text:
                passages.append(text_el.text)

        if not passages:
            return None

        full_text = "\n\n".join(passages)
        # Clean up excessive whitespace
        full_text = re.sub(r"\n{3,}", "\n\n", full_text)
        return full_text.strip()

    def _try_oa_pdf(self, pmc_id: str) -> str | None:
        """Try to get PDF via PMC OA service and extract text."""
        try:
            resp = httpx.get(
                PMC_OA_URL,
                params={"id": pmc_id, "format": "pdf"},
                timeout=15,
            )
            resp.raise_for_status()
            root = ET.fromstring(resp.text)

            link = root.find(".//link[@format='pdf']")
            if link is None:
                return None

            pdf_url = link.get("href")
            if not pdf_url:
                return None

            logger.debug("PMC OA PDF link for %s: %s", pmc_id, pdf_url)
            return self._download_and_extract_pdf(pdf_url, pmc_id)
        except Exception:
            logger.debug("PMC OA PDF lookup failed for %s", pmc_id, exc_info=True)
            return None

    def _download_and_extract_pdf(self, pdf_url: str, identifier: str) -> str | None:
        """Download a PDF and extract text from it."""
        try:
            resp = httpx.get(pdf_url, timeout=60, follow_redirects=True)
            resp.raise_for_status()

            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
                f.write(resp.content)
                tmp_path = Path(f.name)

            try:
                text = self.pdf_extractor.extract_text(tmp_path)
                if text and len(text.strip()) > 200:
                    logger.info("PMC OA: extracted %d chars from PDF for %s", len(text), identifier)
                    return text
                return None
            finally:
                tmp_path.unlink(missing_ok=True)
        except Exception:
            logger.debug("PDF download/extraction failed for %s", identifier, exc_info=True)
            return None
