"""DOI-based deduplication of search results."""

from __future__ import annotations

import re

from flavorgraph.search.pubmed import PaperMetadata


def normalize_doi(doi: str) -> str:
    """Normalize a DOI to lowercase, stripping common URL prefixes."""
    doi = doi.strip().lower()
    doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", doi)
    return doi


def deduplicate(papers: list[PaperMetadata]) -> list[PaperMetadata]:
    """Deduplicate papers by DOI. Papers without DOIs are kept."""
    seen_dois: set[str] = set()
    result: list[PaperMetadata] = []
    # Papers with DOIs first, then those without
    with_doi = [p for p in papers if p.doi]
    without_doi = [p for p in papers if not p.doi]

    for p in with_doi:
        norm = normalize_doi(p.doi)
        if norm not in seen_dois:
            seen_dois.add(norm)
            result.append(p)

    result.extend(without_doi)
    return result
