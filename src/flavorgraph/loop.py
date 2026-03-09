"""Feedback loop orchestrator — Facade over summarizer + generator + pipeline + tracing.

Uses Strategy pattern for stopping criteria.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Protocol

from flavorgraph.acquire.paper_pool import PaperPoolManager
from flavorgraph.config import Settings
from flavorgraph.db.models import init_db
from flavorgraph.db.repository import Repository
from flavorgraph.pipeline import ExtractionPipeline
from flavorgraph.search.query_generator import QueryGenerator
from flavorgraph.search.summarizer import ResearchSummarizer
from flavorgraph.tracing import SQLiteTracer

logger = logging.getLogger(__name__)


# --- Strategy: Stopping Criteria ---


@dataclass
class LoopState:
    """Immutable snapshot of loop progress. Consumed by stopping criteria."""

    iteration: int
    max_iterations: int
    estimated_cost: float
    max_budget: float
    recent_compound_yields: list[int] = field(default_factory=list)
    recent_paper_counts: list[int] = field(default_factory=list)


class StoppingCriterion(Protocol):
    def should_stop(self, state: LoopState) -> tuple[bool, str]: ...


class MaxIterationsReached:
    def should_stop(self, state: LoopState) -> tuple[bool, str]:
        if state.iteration >= state.max_iterations:
            return True, f"max_iterations ({state.max_iterations})"
        return False, ""


class BudgetExceeded:
    def should_stop(self, state: LoopState) -> tuple[bool, str]:
        if state.estimated_cost >= state.max_budget:
            return True, f"budget_exceeded (${state.estimated_cost:.2f} >= ${state.max_budget:.2f})"
        return False, ""


class DiminishingReturns:
    """Last N iterations each yielded < threshold new compounds."""

    def __init__(self, min_new_compounds: int = 5, window: int = 3):
        self.min = min_new_compounds
        self.window = window

    def should_stop(self, state: LoopState) -> tuple[bool, str]:
        yields = state.recent_compound_yields
        if len(yields) >= self.window and all(y < self.min for y in yields[-self.window :]):
            return True, (
                f"diminishing_returns (last {self.window} iterations each < "
                f"{self.min} new compounds)"
            )
        return False, ""


class QueryExhaustion:
    """Last N queries each returned < threshold papers from PubMed."""

    def __init__(self, min_papers: int = 3, window: int = 3):
        self.min = min_papers
        self.window = window

    def should_stop(self, state: LoopState) -> tuple[bool, str]:
        counts = state.recent_paper_counts
        if len(counts) >= self.window and all(c < self.min for c in counts[-self.window :]):
            return True, (f"query_exhaustion (last {self.window} queries each < {self.min} papers)")
        return False, ""


# --- Result dataclass ---


@dataclass
class LoopResult:
    total_iterations: int
    stop_reason: str
    total_cost_usd: float
    papers_processed: int
    new_compounds: int


# --- Facade: FeedbackLoop ---


class FeedbackLoop:
    """Facade: orchestrates summarizer + generator + pipeline + stopping + tracing."""

    def __init__(self, settings: Settings):
        self.settings = settings
        conn = init_db(settings.db_path)
        self.repo = Repository(conn)
        self.tracer = SQLiteTracer(self.repo)
        self.summarizer = ResearchSummarizer(self.repo)
        self.generator = QueryGenerator(
            api_key=settings.anthropic_api_key,
            model=settings.generator_model,
            observers=[self.tracer],
        )
        self.pipeline = ExtractionPipeline(settings)
        # Wire tracer into the extraction client
        self.pipeline.extractor._observers.append(self.tracer)

        # Paper pool manager — reuses pipeline's searcher/downloader/cache
        self.pool_manager = PaperPoolManager(
            repo=self.repo,
            searcher=self.pipeline.searcher,
            downloader=self.pipeline.downloader,
            unpaywall=self.pipeline.unpaywall,
            cache=self.pipeline.cache,
            anthropic_api_key=settings.anthropic_api_key,
            triage_model=settings.claude_model,
            observers=[self.tracer],
        )

        self.criteria: list[StoppingCriterion] = [
            MaxIterationsReached(),
            BudgetExceeded(),
            DiminishingReturns(min_new_compounds=settings.loop_min_new_compounds),
            QueryExhaustion(min_papers=settings.loop_dry_threshold),
        ]

    def run(
        self,
        max_iterations: int | None = None,
        max_budget_usd: float | None = None,
        dry_run: bool = False,
    ) -> LoopResult:
        """Run the feedback loop.

        Per-iteration:
        1. summarizer.format_context() — current research state
        2. generator.generate(context) — next PubMed query
        3. pipeline.run(queries=[query]) — Haiku does the work
        4. Check stopping criteria
        """
        max_iter = max_iterations or self.settings.loop_max_iterations
        max_budget = max_budget_usd or self.settings.loop_max_budget_usd

        run_id = self.repo.insert_loop_run(self.settings.generator_model)
        logger.info(
            "Starting loop run #%d (max %d iterations, $%.2f budget)", run_id, max_iter, max_budget
        )

        compound_yields: list[int] = []
        paper_counts: list[int] = []
        total_papers = 0
        total_compounds = 0
        total_cost = 0.0
        stop_reason = "completed"

        for iteration in range(1, max_iter + 1):
            logger.info("=== Iteration %d/%d ===", iteration, max_iter)

            # 1. Get research context
            context = self.summarizer.format_context(loop_run_id=run_id)

            # 2. Generate next query
            try:
                query_result = self.generator.generate(
                    context,
                    iteration_id=None,
                    loop_run_id=run_id,
                )
            except (ValueError, Exception) as e:
                logger.error("Generator failed on iteration %d: %s", iteration, e)
                compound_yields.append(0)
                paper_counts.append(0)
                continue

            logger.info("Generated query: %s", query_result.query)
            logger.info("Rationale: %s", query_result.rationale)
            logger.info("Target gap: %s", query_result.target_gap)

            if dry_run:
                logger.info("Dry run — stopping after first query generation.")
                stop_reason = "dry_run"
                break

            # 3. Log iteration
            iter_id = self.repo.log_iteration(
                loop_run_id=run_id,
                iteration_number=iteration,
                query=query_result.query,
                rationale=query_result.rationale,
                target_gap=query_result.target_gap,
                paper_type=query_result.paper_type,
            )

            # 4. Three-phase pool iteration: Harvest → Select → Extract
            self.pipeline.extractor.set_loop_context(
                iteration_id=iter_id,
                loop_run_id=run_id,
            )
            self.pool_manager.set_loop_context(
                iteration_id=iter_id,
                loop_run_id=run_id,
            )

            # Count compounds before to measure new ones
            before_compounds = self.repo.conn.execute(
                "SELECT COUNT(*) as c FROM transformation_compounds"
            ).fetchone()["c"]
            before_ingredients = self.repo.conn.execute(
                "SELECT COUNT(*) as c FROM ingredients"
            ).fetchone()["c"]

            # Phase 1: Harvest — search PubMed OA, download new papers
            harvest = self.pool_manager.harvest(
                query_result.query,
                max_results=self.settings.pool_harvest_max,
                iteration_id=iter_id,
            )
            logger.info(
                "Harvest: %d new papers (%d with text), pool size %d",
                harvest.new_papers,
                harvest.with_full_text,
                harvest.total_pool_size,
            )

            # Phase 2: Select — keyword filter + Haiku abstract triage
            selection = self.pool_manager.select(
                query_result.query,
                target_gap=query_result.target_gap,
                n=self.settings.pool_select_n,
                max_candidates=self.settings.pool_triage_candidates,
            )
            logger.info(
                "Select: %d keyword candidates → %d selected for extraction",
                selection.keyword_candidates,
                len(selection.selected),
            )

            # Phase 3: Extract — process selected papers from cache
            processed_dois = self.repo.get_processed_dois()
            entries_with_text = []
            for entry in selection.selected:
                if entry.doi in processed_dois:
                    continue
                cached = self.pipeline.cache.get(entry.doi)
                if cached:
                    entries_with_text.append((entry, cached))

            stats = self.pipeline.extract_from_pool(
                entries_with_text,
                queries=[query_result.query],
            )

            # Update pool status for extracted papers
            for entry, _ in entries_with_text:
                self.pool_manager.mark_extracted(entry.doi, iter_id, "complete")

            after_compounds = self.repo.conn.execute(
                "SELECT COUNT(*) as c FROM transformation_compounds"
            ).fetchone()["c"]
            after_ingredients = self.repo.conn.execute(
                "SELECT COUNT(*) as c FROM ingredients"
            ).fetchone()["c"]

            new_compounds = after_compounds - before_compounds
            new_ingredients = after_ingredients - before_ingredients
            # Track selected papers (not PubMed hits) for QueryExhaustion
            papers_found = len(selection.selected)
            papers_processed = stats.get("processed", 0)

            # 5. Update iteration stats
            self.repo.update_iteration(
                iter_id,
                papers_found,
                papers_processed,
                new_compounds,
                new_ingredients,
            )

            compound_yields.append(new_compounds)
            paper_counts.append(papers_found)
            total_papers += papers_processed
            total_compounds += new_compounds

            # 6. Update cost estimate
            cost_summary = self.repo.get_cost_summary(loop_run_id=run_id)
            total_cost = cost_summary.get("total_cost") or 0.0

            logger.info(
                "Iteration %d: %d papers, %d new compounds, cost so far: $%.4f",
                iteration,
                papers_processed,
                new_compounds,
                total_cost,
            )

            # 7. Check stopping criteria
            state = LoopState(
                iteration=iteration,
                max_iterations=max_iter,
                estimated_cost=total_cost,
                max_budget=max_budget,
                recent_compound_yields=compound_yields,
                recent_paper_counts=paper_counts,
            )
            for criterion in self.criteria:
                should_stop, reason = criterion.should_stop(state)
                if should_stop:
                    stop_reason = reason
                    logger.info("Stopping: %s", reason)
                    break
            else:
                continue
            break

        # Finalize
        iterations_done = len(compound_yields)
        self.repo.complete_loop_run(run_id, iterations_done, stop_reason, total_cost)

        logger.info(
            "Loop complete: %d iterations, %d papers, %d compounds, $%.4f, reason: %s",
            iterations_done,
            total_papers,
            total_compounds,
            total_cost,
            stop_reason,
        )

        return LoopResult(
            total_iterations=iterations_done,
            stop_reason=stop_reason,
            total_cost_usd=total_cost,
            papers_processed=total_papers,
            new_compounds=total_compounds,
        )
