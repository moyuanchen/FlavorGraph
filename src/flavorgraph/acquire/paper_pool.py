"""Paper pool — flyweight factory for the agent loop.

Papers are downloaded once and cached on disk. The paper_pool table tracks
metadata and extraction status. Multiple loop iterations share the same pool,
so a garlic paper harvested in iteration 1 can be selected for an "allium
interaction" query in iteration 5.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field

import anthropic
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from flavorgraph.acquire.cache import PaperCache
from flavorgraph.acquire.pmc_open_access import PMCDownloader
from flavorgraph.acquire.unpaywall import UnpaywallClient
from flavorgraph.db.repository import Repository
from flavorgraph.search.pubmed import PaperMetadata, PubMedSearcher
from flavorgraph.tracing import APICallEvent, compute_cost

logger = logging.getLogger(__name__)


@dataclass
class PoolEntry:
    """A paper in the pool with its metadata."""

    doi: str
    pmid: str | None
    title: str
    abstract: str | None
    journal: str | None = None
    year: str | None = None
    authors: list[str] = field(default_factory=list)


@dataclass
class HarvestResult:
    """Result of a harvest operation."""

    new_papers: int
    with_full_text: int
    without_full_text: int
    already_in_pool: int
    total_pool_size: int


@dataclass
class SelectResult:
    """Result of the two-stage selection."""

    keyword_candidates: int
    selected: list[PoolEntry]


TRIAGE_SYSTEM_PROMPT = """\
You are a paper relevance assessor for a food chemistry extraction project.

You will receive a list of paper abstracts and a research target. Your job is to
rank the papers by relevance for extracting structured cooking transformation data:
which volatile compounds are formed or reduced when an ingredient is cooked.

Prefer papers that:
- Report quantitative data (concentrations, GC-MS measurements)
- Study specific ingredients and cooking methods
- Contain tables of volatile compounds with CAS numbers
- Match the target gap described

Output a JSON array of DOIs in order of relevance (most relevant first).
Include ONLY papers worth extracting. Omit papers that just mention cooking
in passing or lack quantitative compound data.

Output ONLY the JSON array, no other text. Example:
["10.1234/abc", "10.5678/def"]
"""


class PaperPoolManager:
    """Flyweight factory: harvest, select, and track papers across iterations."""

    def __init__(
        self,
        repo: Repository,
        searcher: PubMedSearcher,
        downloader: PMCDownloader,
        unpaywall: UnpaywallClient,
        cache: PaperCache,
        anthropic_api_key: str,
        triage_model: str = "claude-haiku-4-5-20251001",
        observers: list | None = None,
    ):
        self.repo = repo
        self.searcher = searcher
        self.downloader = downloader
        self.unpaywall = unpaywall
        self.cache = cache
        self.triage_client = anthropic.Anthropic(api_key=anthropic_api_key)
        self.triage_model = triage_model
        self._observers = observers or []
        self._iteration_id: int | None = None
        self._loop_run_id: int | None = None

    def set_loop_context(
        self,
        iteration_id: int | None = None,
        loop_run_id: int | None = None,
    ) -> None:
        self._iteration_id = iteration_id
        self._loop_run_id = loop_run_id

    def harvest(
        self,
        query: str,
        max_results: int = 100,
        iteration_id: int | None = None,
    ) -> HarvestResult:
        """Search PubMed (OA only), download new papers, store metadata in pool."""
        existing_dois = self.repo.get_pool_dois()

        # Search PubMed
        pmids = self.searcher.search(query, max_results=max_results, oa_only=True)
        papers = self.searcher.fetch_metadata(pmids)
        logger.info("Harvest: PubMed returned %d papers for query", len(papers))

        new_papers = 0
        with_text = 0
        without_text = 0
        already_in_pool = 0

        for meta in papers:
            if not meta.doi:
                continue

            if meta.doi in existing_dois:
                already_in_pool += 1
                continue

            # Try to download full text
            text = self._try_download(meta)
            has_full_text = text is not None

            if has_full_text:
                self.cache.put(meta.doi, text)
                with_text += 1
                status = "pending"
            else:
                without_text += 1
                status = "no_full_text"

            # Store in pool
            authors_json = json.dumps(meta.authors) if meta.authors else None
            self.repo.insert_pool_paper(
                doi=meta.doi,
                pmid=meta.pmid,
                title=meta.title,
                abstract=meta.abstract,
                journal=meta.journal,
                year=meta.year,
                authors=authors_json,
                harvested_by_query=query,
                harvested_iteration_id=iteration_id,
                has_full_text=has_full_text,
                status=status,
            )
            new_papers += 1

        pool_stats = self.repo.get_pool_stats()
        total_pool = pool_stats.get("total") or 0

        logger.info(
            "Harvest complete: %d new (%d with text, %d without), "
            "%d already in pool, %d total pool",
            new_papers,
            with_text,
            without_text,
            already_in_pool,
            total_pool,
        )

        return HarvestResult(
            new_papers=new_papers,
            with_full_text=with_text,
            without_full_text=without_text,
            already_in_pool=already_in_pool,
            total_pool_size=total_pool,
        )

    def select(
        self,
        query: str,
        target_gap: str,
        n: int = 10,
        max_candidates: int = 30,
    ) -> SelectResult:
        """Two-stage selection: keyword filter then Haiku abstract triage."""
        # Stage A: keyword filter
        pending = self.repo.get_pending_pool_papers()
        if not pending:
            logger.info("Select: no pending papers in pool")
            return SelectResult(keyword_candidates=0, selected=[])

        terms = self._extract_query_terms(query)
        scored = [(p, self._score_relevance(p, terms)) for p in pending]
        scored.sort(key=lambda x: x[1], reverse=True)
        candidates = [p for p, _ in scored[:max_candidates]]

        logger.info(
            "Select stage A: %d pending papers, %d keyword candidates",
            len(pending),
            len(candidates),
        )

        if not candidates:
            return SelectResult(keyword_candidates=0, selected=[])

        # Stage B: Haiku abstract triage
        selected = self._triage_abstracts(candidates, query, target_gap, n)

        logger.info(
            "Select stage B: Haiku selected %d papers for extraction",
            len(selected),
        )

        return SelectResult(
            keyword_candidates=len(candidates),
            selected=selected,
        )

    def mark_extracted(
        self,
        doi: str,
        iteration_id: int | None,
        status: str = "complete",
    ) -> None:
        """Update pool entry after extraction."""
        self.repo.update_pool_status(doi, status, iteration_id)

    def _try_download(self, meta: PaperMetadata) -> str | None:
        """Try to get full text: cache -> PMC -> Unpaywall."""
        text = self.cache.get(meta.doi)
        if text:
            return text

        text = self.downloader.try_open_access(meta.doi)
        if text:
            return text

        text = self.unpaywall.try_full_text(meta.doi)
        return text

    def _extract_query_terms(self, query: str) -> list[str]:
        """Extract search terms from a PubMed query string."""
        # Remove field tags like [Title/Abstract], [MeSH Terms]
        cleaned = re.sub(r"\[[\w\s/]+\]", "", query)
        # Remove boolean operators
        cleaned = re.sub(r"\b(AND|OR|NOT)\b", " ", cleaned)
        # Remove filter strings
        cleaned = re.sub(r'"free full text"', "", cleaned)
        # Remove wildcards
        cleaned = cleaned.replace("*", "")

        # Extract quoted phrases
        phrases = re.findall(r'"([^"]+)"', cleaned)
        # Remove quoted phrases from remaining text
        remaining = re.sub(r'"[^"]*"', "", cleaned)
        # Get individual words (3+ chars)
        words = [
            w.strip().lower() for w in remaining.split() if len(w.strip()) >= 3 and w.strip("() ")
        ]
        # Clean up parentheses
        words = [re.sub(r"[()]", "", w) for w in words if re.sub(r"[()]", "", w)]

        return [p.lower() for p in phrases] + words

    def _score_relevance(self, paper: dict, terms: list[str]) -> float:
        """Score a paper by keyword overlap with query terms."""
        if not terms:
            return 0.0

        title = (paper.get("title") or "").lower()
        abstract = (paper.get("abstract") or "").lower()
        combined = f"{title} {abstract}"

        score = 0.0
        for term in terms:
            # Phrase matches weighted higher, title matches weighted higher
            if " " in term:  # phrase
                if term in title:
                    score += 9.0  # phrase in title: 3x phrase * 3x title
                elif term in abstract:
                    score += 3.0  # phrase in abstract
            else:
                if term in title:
                    score += 3.0  # word in title
                elif term in combined:
                    score += 1.0  # word in abstract

        return score / len(terms) if terms else 0.0

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=2, max=30),
        retry=retry_if_exception_type(anthropic.APIStatusError),
    )
    def _triage_abstracts(
        self,
        candidates: list[dict],
        query: str,
        target_gap: str,
        n: int,
    ) -> list[PoolEntry]:
        """Send abstracts to Haiku for relevance ranking."""
        # Build prompt
        paper_list = []
        doi_to_paper = {}
        for p in candidates:
            doi = p["doi"]
            doi_to_paper[doi] = p
            abstract_text = (p.get("abstract") or "No abstract available.")[:500]
            paper_list.append(f"DOI: {doi}\nTitle: {p['title']}\nAbstract: {abstract_text}")

        papers_text = "\n---\n".join(paper_list)
        user_prompt = (
            f"## Research target\n"
            f"Query: {query}\n"
            f"Target gap: {target_gap}\n\n"
            f"## Papers ({len(candidates)} candidates)\n"
            f"Select the top {n} most relevant for extracting cooking "
            f"transformation data (volatile compound changes during cooking).\n\n"
            f"{papers_text}\n\n"
            f"Output a JSON array of the top {n} DOIs (most relevant first). "
            f"Include fewer if fewer are relevant."
        )

        response = self.triage_client.messages.create(
            model=self.triage_model,
            max_tokens=1024,
            system=TRIAGE_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
        )

        cost = compute_cost(
            self.triage_model,
            response.usage.input_tokens,
            response.usage.output_tokens,
        )

        # Notify observers
        self._notify_triage(response, user_prompt, cost)

        # Parse response
        text = response.content[0].text.strip()
        try:
            selected_dois = json.loads(text)
        except json.JSONDecodeError:
            # Try to extract JSON array from response
            match = re.search(r"\[.*\]", text, re.DOTALL)
            if match:
                selected_dois = json.loads(match.group())
            else:
                logger.warning("Triage: could not parse response as JSON array")
                # Fall back to top-n by keyword score
                selected_dois = [p["doi"] for p in candidates[:n]]

        # Build PoolEntry list from selected DOIs
        selected = []
        for doi in selected_dois[:n]:
            p = doi_to_paper.get(doi)
            if p is None:
                continue
            authors = []
            if p.get("authors"):
                try:
                    authors = json.loads(p["authors"])
                except (json.JSONDecodeError, TypeError):
                    pass
            selected.append(
                PoolEntry(
                    doi=p["doi"],
                    pmid=p.get("pmid"),
                    title=p["title"],
                    abstract=p.get("abstract"),
                    journal=p.get("journal"),
                    year=p.get("year"),
                    authors=authors,
                )
            )

        return selected

    def _notify_triage(self, response, prompt_text, cost):
        if not self._observers:
            return
        event = APICallEvent(
            model=self.triage_model,
            call_type="abstract_triage",
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            cost_usd=cost,
            prompt_text=prompt_text[:5000] if prompt_text else None,
            response_text=response.content[0].text[:2000],
            status="success",
            iteration_id=self._iteration_id,
            loop_run_id=self._loop_run_id,
        )
        for obs in self._observers:
            obs.on_api_call(event)
