"""Google Scholar search via SerpAPI (optional dependency)."""

from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class ScholarResult:
    title: str
    link: str | None
    snippet: str


class ScholarSearcher:
    def __init__(self, api_key: str):
        try:
            from serpapi import GoogleSearch  # noqa: F401
        except ImportError:
            raise ImportError(
                "google-search-results package required. "
                "Install with: pip install 'flavorgraph[scholar]'"
            )
        self.api_key = api_key

    def search(self, query: str, max_results: int = 20) -> list[ScholarResult]:
        from serpapi import GoogleSearch

        params = {
            "engine": "google_scholar",
            "q": query,
            "api_key": self.api_key,
            "num": min(max_results, 20),
        }
        search = GoogleSearch(params)
        data = search.get_dict()
        results = []
        for r in data.get("organic_results", []):
            results.append(ScholarResult(
                title=r.get("title", ""),
                link=r.get("link"),
                snippet=r.get("snippet", ""),
            ))
        logger.info("Scholar search returned %d results for: %s", len(results), query[:80])
        return results
