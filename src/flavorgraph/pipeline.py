"""Pipeline orchestrator: search -> acquire -> extract -> validate -> store."""

from __future__ import annotations

import logging

from flavorgraph.acquire.cache import PaperCache
from flavorgraph.acquire.pmc_open_access import PMCDownloader
from flavorgraph.acquire.unpaywall import UnpaywallClient
from flavorgraph.config import Settings
from flavorgraph.db.models import init_db
from flavorgraph.db.repository import Repository
from flavorgraph.extract.llm_client import ExtractionClient
from flavorgraph.extract.schemas import ExtractedTransformation
from flavorgraph.search.dedup import deduplicate
from flavorgraph.search.pubmed import QUERIES, PaperMetadata, PubMedSearcher
from flavorgraph.validate.cas_lookup import CASValidator
from flavorgraph.validate.confidence import score_confidence
from flavorgraph.validate.flags import check_flags

logger = logging.getLogger(__name__)


class ExtractionPipeline:
    def __init__(self, settings: Settings):
        self.settings = settings
        conn = init_db(settings.db_path)
        self.repo = Repository(conn)
        self.searcher = PubMedSearcher(
            email=settings.ncbi_email,
            api_key=settings.ncbi_api_key,
        )
        self.downloader = PMCDownloader(email=settings.ncbi_email)
        self.unpaywall = UnpaywallClient(email=settings.ncbi_email)
        self.cache = PaperCache(settings.paper_cache_dir)
        self.extractor = ExtractionClient(
            api_key=settings.anthropic_api_key,
            model=settings.claude_model,
            max_tokens=settings.max_tokens_per_extraction,
        )
        self.cas_validator = CASValidator(cache_path=settings.paper_cache_dir / "cas_cache.json")

    def run(
        self,
        queries: list[str] | None = None,
        max_papers: int = 50,
        oa_only: bool = False,
    ) -> dict:
        """Run the full extraction pipeline. Returns summary stats."""
        # 1. Search
        logger.info("Searching PubMed...")
        papers = self.searcher.search_all(
            queries or QUERIES,
            max_per_query=max_papers,
            oa_only=oa_only,
        )
        papers = deduplicate(papers)
        logger.info("Found %d unique papers", len(papers))

        # 2. Filter already-processed (only skip 'complete' — retry no_full_text)
        processed = self.repo.get_processed_dois()
        new_papers = [p for p in papers if p.doi and p.doi not in processed]
        logger.info(
            "%d papers to process (skipping %d already complete)",
            len(new_papers),
            len(papers) - len(new_papers),
        )

        # 3. Process each paper
        stats = {"processed": 0, "errors": 0, "total_pairs": 0, "total_flagged": 0}

        for i, meta in enumerate(new_papers[: self.settings.extraction_batch_size]):
            logger.info(
                "[%d/%d] Processing: %s",
                i + 1,
                min(len(new_papers), self.settings.extraction_batch_size),
                meta.title[:80],
            )
            try:
                self._process_paper(meta, queries)
                stats["processed"] += 1
            except Exception:
                logger.exception("Failed to process %s (%s)", meta.doi, meta.title[:60])
                self.repo.log_extraction(
                    paper_doi=meta.doi,
                    title=meta.title,
                    query_used=str(queries),
                    pairs_found=0,
                    flagged_count=0,
                    status="error",
                )
                stats["errors"] += 1

        usage = self.extractor.get_usage_summary()
        stats["api_usage"] = usage
        logger.info("Pipeline complete: %s", stats)
        return stats

    def _process_paper(self, meta: PaperMetadata, queries: list[str] | None) -> None:
        """Process a single paper through acquire -> extract -> validate -> store."""
        # Acquire full text: cache -> PMC BioC/PDF -> Unpaywall PDF
        text = self.cache.get(meta.doi)

        if text is None:
            text = self.downloader.try_open_access(meta.doi)

        if text is None:
            text = self.unpaywall.try_full_text(meta.doi)

        if text:
            self.cache.put(meta.doi, text)
        else:
            logger.info("  Skipping %s — no full text available", meta.doi)
            self.repo.log_extraction(
                paper_doi=meta.doi,
                title=meta.title,
                query_used=str(queries),
                pairs_found=0,
                flagged_count=0,
                status="no_full_text",
            )
            return

        self._extract_paper(meta, text, queries)

    def _extract_paper(
        self,
        meta: PaperMetadata,
        text: str,
        queries: list[str] | None,
    ) -> None:
        """Extract, validate, and store data from a paper with already-acquired text."""
        if not text or len(text.strip()) < 50:
            logger.warning("Insufficient text for %s, skipping", meta.doi)
            self.repo.log_extraction(
                paper_doi=meta.doi,
                title=meta.title,
                query_used=str(queries),
                pairs_found=0,
                flagged_count=0,
                status="insufficient_text",
            )
            return

        # Extract via Claude
        result = self.extractor.extract(text, meta.doi)

        # Validate, score, flag, store
        pairs_found = 0
        flagged_count = 0

        for t in result.transformations:
            ing_id = self.repo.upsert_ingredient(t.ingredient)
            t_confidence = self._transformation_confidence(t)
            t_id = self.repo.insert_transformation(
                ingredient_id=ing_id,
                method=t.cooking_method,
                temperature_c=t.temperature_c,
                time_minutes=t.time_minutes,
                medium=t.medium,
                source_paper_doi=meta.doi,
                confidence=t_confidence,
            )

            all_compounds = [
                *[(c, "formed") for c in t.compounds_formed],
                *[(c, "reduced") for c in t.compounds_reduced],
            ]

            for compound, _direction in all_compounds:
                conf = score_confidence(compound, t)

                cas_valid, expected_cas = self.cas_validator.validate(
                    compound.compound_name, compound.cas_number
                )

                flags = check_flags(
                    compound,
                    conf,
                    cas_valid,
                    expected_cas,
                    max_concentration_ppm=self.settings.max_concentration_ppm,
                )
                flag_reason = "; ".join(flags) if flags else None

                c_id = self.repo.insert_compound(
                    transformation_id=t_id,
                    compound_name=compound.compound_name,
                    cas_number=compound.cas_number,
                    concentration_ppm=compound.concentration_ppm,
                    measurement_method=compound.measurement_method,
                    confidence=conf,
                    flag_reason=flag_reason,
                )

                for reason in flags:
                    self.repo.enqueue_review(
                        compound_id=c_id,
                        paper_doi=meta.doi,
                        reason=reason,
                        raw_excerpt=compound.raw_excerpt,
                    )
                    flagged_count += 1

                pairs_found += 1

        self.repo.log_extraction(
            paper_doi=meta.doi,
            title=meta.title,
            query_used=str(queries),
            pairs_found=pairs_found,
            flagged_count=flagged_count,
            status="complete",
        )
        logger.info("  -> %d compounds extracted, %d flagged", pairs_found, flagged_count)

    def extract_from_pool(
        self,
        entries_with_text: list[tuple],
        queries: list[str] | None = None,
    ) -> dict:
        """Extract from pre-cached pool entries. Skips search and download.

        entries_with_text: list of (PoolEntry, cached_text) pairs.
        Returns summary stats dict.
        """
        stats = {"processed": 0, "errors": 0, "total_pairs": 0, "total_flagged": 0}

        for i, (entry, text) in enumerate(entries_with_text):
            meta = PaperMetadata(
                pmid=entry.pmid or "",
                doi=entry.doi,
                title=entry.title,
                abstract=entry.abstract or "",
                journal=entry.journal,
                year=entry.year,
                authors=entry.authors,
            )
            logger.info(
                "[%d/%d] Pool extract: %s",
                i + 1,
                len(entries_with_text),
                meta.title[:80],
            )
            try:
                self._extract_paper(meta, text, queries)
                stats["processed"] += 1
            except Exception:
                logger.exception("Failed to extract %s (%s)", meta.doi, meta.title[:60])
                self.repo.log_extraction(
                    paper_doi=meta.doi,
                    title=meta.title,
                    query_used=str(queries),
                    pairs_found=0,
                    flagged_count=0,
                    status="error",
                )
                stats["errors"] += 1

        usage = self.extractor.get_usage_summary()
        stats["api_usage"] = usage
        logger.info("Pool extraction complete: %s", stats)
        return stats

    def _transformation_confidence(self, t: ExtractedTransformation) -> float:
        """Compute an overall confidence for a transformation."""
        score = 50.0
        if t.temperature_c is not None:
            score += 15
        if t.time_minutes is not None:
            score += 15
        if t.medium is not None:
            score += 10
        if t.compounds_formed or t.compounds_reduced:
            score += 10
        return min(100, score)
