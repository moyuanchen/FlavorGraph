"""PubMed E-utilities client for searching food chemistry papers."""

from __future__ import annotations

import logging
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

logger = logging.getLogger(__name__)

ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

QUERIES = [
    (
        '("volatile compounds"[Title/Abstract]) AND '
        '("cooking" OR "heating" OR "roasting" OR "frying" OR "boiling") AND '
        '("GC-MS" OR "gas chromatography")'
    ),
    (
        '("Maillard reaction"[Title/Abstract]) AND '
        '("aroma" OR "flavor") AND '
        '("identification" OR "quantification")'
    ),
    (
        '("thermal processing"[Title/Abstract]) AND '
        '("volatile" OR "aroma compounds") AND '
        '("concentration" OR "ppm" OR "ppb")'
    ),
]


@dataclass
class PaperMetadata:
    pmid: str
    doi: str | None
    title: str
    abstract: str
    journal: str | None = None
    year: str | None = None
    authors: list[str] = field(default_factory=list)


class PubMedSearcher:
    def __init__(self, email: str, api_key: str | None = None):
        self.email = email
        self.api_key = api_key
        self._min_interval = 0.11 if api_key else 0.34  # 10/s or 3/s
        self._last_request = 0.0

    def _throttle(self):
        elapsed = time.monotonic() - self._last_request
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        self._last_request = time.monotonic()

    def _base_params(self) -> dict:
        params = {"email": self.email}
        if self.api_key:
            params["api_key"] = self.api_key
        return params

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, max=30),
        retry=retry_if_exception_type(httpx.HTTPStatusError),
    )
    def search(
        self, query: str, max_results: int = 100, oa_only: bool = False,
    ) -> list[str]:
        """Search PubMed and return a list of PMIDs.

        If oa_only=True, appends 'AND "free full text"[Filter]' to restrict
        results to papers with full text available in PMC.
        """
        self._throttle()
        effective_query = query
        if oa_only:
            effective_query = f'({query}) AND "free full text"[Filter]'
        params = {
            **self._base_params(),
            "db": "pubmed",
            "term": effective_query,
            "retmax": str(max_results),
            "retmode": "json",
        }
        resp = httpx.get(ESEARCH_URL, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        pmids = data.get("esearchresult", {}).get("idlist", [])
        logger.info("PubMed search returned %d PMIDs for query: %s", len(pmids), query[:80])
        return pmids

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, max=30),
        retry=retry_if_exception_type(httpx.HTTPStatusError),
    )
    def fetch_metadata(self, pmids: list[str]) -> list[PaperMetadata]:
        """Fetch metadata for a list of PMIDs."""
        if not pmids:
            return []
        results = []
        # Fetch in batches of 200 (NCBI limit)
        for i in range(0, len(pmids), 200):
            batch = pmids[i : i + 200]
            self._throttle()
            params = {
                **self._base_params(),
                "db": "pubmed",
                "id": ",".join(batch),
                "rettype": "xml",
                "retmode": "xml",
            }
            resp = httpx.get(EFETCH_URL, params=params, timeout=60)
            resp.raise_for_status()
            results.extend(self._parse_efetch_xml(resp.text))
        return results

    def _parse_efetch_xml(self, xml_text: str) -> list[PaperMetadata]:
        """Parse PubMed efetch XML into PaperMetadata objects."""
        papers = []
        root = ET.fromstring(xml_text)
        for article in root.findall(".//PubmedArticle"):
            medline = article.find("MedlineCitation")
            if medline is None:
                continue

            pmid_el = medline.find("PMID")
            pmid = pmid_el.text if pmid_el is not None else ""

            art = medline.find("Article")
            if art is None:
                continue

            # Title
            title_el = art.find("ArticleTitle")
            title = title_el.text or "" if title_el is not None else ""

            # Abstract
            abstract_parts = []
            abstract_el = art.find("Abstract")
            if abstract_el is not None:
                for at in abstract_el.findall("AbstractText"):
                    label = at.get("Label", "")
                    text = "".join(at.itertext())
                    if label:
                        abstract_parts.append(f"{label}: {text}")
                    else:
                        abstract_parts.append(text)
            abstract = " ".join(abstract_parts)

            # DOI
            doi = None
            article_data = article.find("PubmedData")
            if article_data is not None:
                for aid in article_data.findall(".//ArticleId"):
                    if aid.get("IdType") == "doi":
                        doi = aid.text
                        break
            # Also check ELocationID
            if doi is None:
                for eloc in art.findall("ELocationID"):
                    if eloc.get("EIdType") == "doi":
                        doi = eloc.text
                        break

            # Journal
            journal_el = art.find(".//Journal/Title")
            journal = journal_el.text if journal_el is not None else None

            # Year
            year = None
            date_el = art.find(".//Journal/JournalIssue/PubDate/Year")
            if date_el is not None:
                year = date_el.text

            # Authors
            authors = []
            author_list = art.find("AuthorList")
            if author_list is not None:
                for au in author_list.findall("Author"):
                    last = au.find("LastName")
                    first = au.find("ForeName")
                    if last is not None:
                        name = last.text or ""
                        if first is not None and first.text:
                            name = f"{name} {first.text}"
                        authors.append(name)

            papers.append(PaperMetadata(
                pmid=pmid, doi=doi, title=title, abstract=abstract,
                journal=journal, year=year, authors=authors,
            ))
        return papers

    def search_all(
        self,
        queries: list[str] | None = None,
        max_per_query: int = 100,
        oa_only: bool = False,
    ) -> list[PaperMetadata]:
        """Run multiple queries, fetch metadata, return combined results."""
        queries = queries or QUERIES
        all_pmids: list[str] = []
        seen: set[str] = set()
        for q in queries:
            pmids = self.search(q, max_results=max_per_query, oa_only=oa_only)
            for p in pmids:
                if p not in seen:
                    seen.add(p)
                    all_pmids.append(p)
        return self.fetch_metadata(all_pmids)
