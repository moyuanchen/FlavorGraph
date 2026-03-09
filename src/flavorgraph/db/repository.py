"""Data access layer for all database operations."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone


class Repository:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def upsert_ingredient(self, name: str, flavordb_id: str | None = None) -> int:
        """Insert ingredient if new, return its id."""
        with self.conn:
            self.conn.execute(
                "INSERT OR IGNORE INTO ingredients (name, flavordb_id) VALUES (?, ?)",
                (name.strip().lower(), flavordb_id),
            )
            row = self.conn.execute(
                "SELECT id FROM ingredients WHERE name = ?", (name.strip().lower(),)
            ).fetchone()
            return row["id"]

    def insert_transformation(
        self,
        ingredient_id: int,
        method: str,
        temperature_c: float | None,
        time_minutes: float | None,
        medium: str | None,
        source_paper_doi: str,
        confidence: float | None,
    ) -> int:
        """Insert a transformation row and return its id."""
        with self.conn:
            cur = self.conn.execute(
                """INSERT INTO transformations
                   (ingredient_id, method, temperature_c, time_minutes, medium,
                    source_paper_doi, confidence)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    ingredient_id,
                    method,
                    temperature_c,
                    time_minutes,
                    medium,
                    source_paper_doi,
                    confidence,
                ),
            )
            return cur.lastrowid

    def insert_compound(
        self,
        transformation_id: int,
        compound_name: str,
        cas_number: str | None,
        concentration_ppm: float | None,
        measurement_method: str | None,
        confidence: float,
        flag_reason: str | None = None,
    ) -> int:
        """Insert a transformation_compound row and return its id."""
        with self.conn:
            cur = self.conn.execute(
                """INSERT INTO transformation_compounds
                   (transformation_id, compound_name, cas_number, concentration_ppm,
                    measurement_method, confidence, flag_reason)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    transformation_id,
                    compound_name,
                    cas_number,
                    concentration_ppm,
                    measurement_method,
                    confidence,
                    flag_reason,
                ),
            )
            return cur.lastrowid

    def delete_extraction_data(self, paper_doi: str) -> int:
        """Delete all extraction data for a paper (transformations, compounds, reviews).

        Returns the number of transformations deleted.
        """
        with self.conn:
            # Get transformation IDs for this paper
            t_ids = [
                r["id"]
                for r in self.conn.execute(
                    "SELECT id FROM transformations WHERE source_paper_doi = ?",
                    (paper_doi,),
                ).fetchall()
            ]

            if not t_ids:
                return 0

            placeholders = ",".join("?" * len(t_ids))

            # Delete review queue entries for these compounds
            self.conn.execute(
                f"""DELETE FROM review_queue
                    WHERE transformation_compound_id IN (
                        SELECT id FROM transformation_compounds
                        WHERE transformation_id IN ({placeholders})
                    )""",
                t_ids,
            )

            # Delete compounds
            self.conn.execute(
                f"DELETE FROM transformation_compounds WHERE transformation_id IN ({placeholders})",
                t_ids,
            )

            # Delete transformations
            self.conn.execute(
                f"DELETE FROM transformations WHERE id IN ({placeholders})",
                t_ids,
            )

            return len(t_ids)

    def get_abstract_only_dois(self) -> set[str]:
        """Return DOIs that were previously extracted from abstract only."""
        rows = self.conn.execute(
            "SELECT paper_doi FROM extraction_log WHERE status = 'abstract_only'"
        ).fetchall()
        return {r["paper_doi"] for r in rows}

    def log_extraction(
        self,
        paper_doi: str,
        title: str | None,
        query_used: str | None,
        pairs_found: int,
        flagged_count: int,
        status: str,
    ) -> None:
        """Insert or update an extraction log entry."""
        with self.conn:
            self.conn.execute(
                """INSERT INTO extraction_log
                   (paper_doi, title, query_used, extracted_at, pairs_found, flagged_count, status)
                   VALUES (?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(paper_doi) DO UPDATE SET
                       title=excluded.title,
                       query_used=excluded.query_used,
                       extracted_at=excluded.extracted_at,
                       pairs_found=excluded.pairs_found,
                       flagged_count=excluded.flagged_count,
                       status=excluded.status""",
                (
                    paper_doi,
                    title,
                    query_used,
                    datetime.now(timezone.utc).isoformat(),
                    pairs_found,
                    flagged_count,
                    status,
                ),
            )

    def enqueue_review(
        self,
        compound_id: int,
        paper_doi: str,
        reason: str,
        raw_excerpt: str | None,
    ) -> None:
        """Add an item to the review queue."""
        with self.conn:
            self.conn.execute(
                """INSERT INTO review_queue
                   (transformation_compound_id, paper_doi, reason, raw_excerpt)
                   VALUES (?, ?, ?, ?)""",
                (compound_id, paper_doi, reason, raw_excerpt),
            )

    def get_processed_dois(self) -> set[str]:
        """Return DOIs that have already been processed successfully."""
        rows = self.conn.execute(
            "SELECT paper_doi FROM extraction_log WHERE status = 'complete'"
        ).fetchall()
        return {r["paper_doi"] for r in rows}

    def get_review_queue(self, resolved: bool = False) -> list[dict]:
        """Return review queue items."""
        rows = self.conn.execute(
            """SELECT rq.id, rq.paper_doi, rq.reason, rq.raw_excerpt,
                      rq.resolved, rq.resolution_notes,
                      tc.compound_name, tc.cas_number, tc.concentration_ppm
               FROM review_queue rq
               JOIN transformation_compounds tc ON tc.id = rq.transformation_compound_id
               WHERE rq.resolved = ?
               ORDER BY rq.id""",
            (int(resolved),),
        ).fetchall()
        return [dict(r) for r in rows]

    def resolve_review(self, review_id: int, notes: str) -> None:
        """Mark a review queue item as resolved."""
        with self.conn:
            self.conn.execute(
                """UPDATE review_queue
                   SET resolved = 1, resolved_at = ?, resolution_notes = ?
                   WHERE id = ?""",
                (datetime.now(timezone.utc).isoformat(), notes, review_id),
            )

    def get_extraction_summary(self) -> dict:
        """Return summary statistics from extraction_log."""
        row = self.conn.execute(
            """SELECT
                 COUNT(*) as total_papers,
                 SUM(CASE WHEN status = 'complete' THEN 1 ELSE 0 END) as completed,
                 SUM(CASE WHEN status LIKE 'error%' THEN 1 ELSE 0 END) as errors,
                 SUM(CASE WHEN status = 'abstract_only' THEN 1 ELSE 0 END) as abstract_only,
                 SUM(pairs_found) as total_pairs,
                 SUM(flagged_count) as total_flagged
               FROM extraction_log"""
        ).fetchone()
        return dict(row)

    # --- FlavorDB / CulinaryDB data access ---

    def upsert_flavordb_ingredient(
        self,
        entity_id: int,
        name: str,
        category: str | None,
        synonyms: str | None,
        mark_fetched: bool = False,
    ) -> None:
        """Upsert a FlavorDB ingredient.

        mark_fetched=True sets fetched_at (means compound data was fetched from API).
        CulinaryDB import uses mark_fetched=False.
        """
        fetched_at = datetime.now(timezone.utc).isoformat() if mark_fetched else None
        with self.conn:
            if mark_fetched:
                self.conn.execute(
                    """INSERT INTO flavordb_ingredients (entity_id, name, category, synonyms, fetched_at)
                       VALUES (?, ?, ?, ?, ?)
                       ON CONFLICT(entity_id) DO UPDATE SET
                           name=excluded.name, category=excluded.category,
                           synonyms=excluded.synonyms, fetched_at=excluded.fetched_at""",
                    (entity_id, name, category, synonyms, fetched_at),
                )
            else:
                self.conn.execute(
                    """INSERT INTO flavordb_ingredients (entity_id, name, category, synonyms)
                       VALUES (?, ?, ?, ?)
                       ON CONFLICT(entity_id) DO UPDATE SET
                           name=COALESCE(excluded.name, flavordb_ingredients.name),
                           category=COALESCE(excluded.category, flavordb_ingredients.category),
                           synonyms=COALESCE(excluded.synonyms, flavordb_ingredients.synonyms)""",
                    (entity_id, name, category, synonyms),
                )

    def upsert_flavordb_compound(
        self,
        pubchem_id: int,
        common_name: str,
        cas_number: str | None = None,
        iupac_name: str | None = None,
        smiles: str | None = None,
        molecular_weight: float | None = None,
        flavor_profile: str | None = None,
        fema_flavor_profile: str | None = None,
        natural: int = 1,
    ) -> None:
        with self.conn:
            self.conn.execute(
                """INSERT INTO flavordb_compounds
                   (pubchem_id, common_name, cas_number, iupac_name, smiles,
                    molecular_weight, flavor_profile, fema_flavor_profile, natural)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(pubchem_id) DO UPDATE SET
                       common_name=excluded.common_name, cas_number=excluded.cas_number,
                       iupac_name=excluded.iupac_name, smiles=excluded.smiles,
                       molecular_weight=excluded.molecular_weight,
                       flavor_profile=excluded.flavor_profile,
                       fema_flavor_profile=excluded.fema_flavor_profile,
                       natural=excluded.natural""",
                (
                    pubchem_id,
                    common_name,
                    cas_number,
                    iupac_name,
                    smiles,
                    molecular_weight,
                    flavor_profile,
                    fema_flavor_profile,
                    natural,
                ),
            )

    def link_ingredient_compound(self, entity_id: int, pubchem_id: int) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT OR IGNORE INTO ingredient_compounds (entity_id, pubchem_id) VALUES (?, ?)",
                (entity_id, pubchem_id),
            )

    def insert_recipe(
        self, recipe_id: int, title: str, source: str | None, cuisine: str | None
    ) -> None:
        with self.conn:
            self.conn.execute(
                """INSERT OR IGNORE INTO recipes (recipe_id, title, source, cuisine)
                   VALUES (?, ?, ?, ?)""",
                (recipe_id, title, source, cuisine),
            )

    def insert_recipe_ingredient(
        self,
        recipe_id: int,
        entity_id: int | None,
        original_name: str,
    ) -> None:
        with self.conn:
            self.conn.execute(
                """INSERT OR IGNORE INTO recipe_ingredients (recipe_id, entity_id, original_name)
                   VALUES (?, ?, ?)""",
                (recipe_id, entity_id, original_name),
            )

    def insert_compound_ingredient(
        self,
        entity_id: int,
        name: str,
        category: str | None,
        constituents: str | None,
    ) -> None:
        with self.conn:
            self.conn.execute(
                """INSERT OR IGNORE INTO compound_ingredients (entity_id, name, category, constituents)
                   VALUES (?, ?, ?, ?)""",
                (entity_id, name, category, constituents),
            )

    def get_flavordb_entity_ids(self) -> set[int]:
        """Return entity IDs already fetched from FlavorDB."""
        rows = self.conn.execute(
            "SELECT entity_id FROM flavordb_ingredients WHERE fetched_at IS NOT NULL"
        ).fetchall()
        return {r["entity_id"] for r in rows}

    # --- Loop management ---

    def insert_loop_run(self, generator_model: str) -> int:
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO loop_runs (generator_model) VALUES (?)",
                (generator_model,),
            )
            return cur.lastrowid

    def complete_loop_run(
        self,
        run_id: int,
        total_iterations: int,
        stop_reason: str,
        cost: float,
    ) -> None:
        with self.conn:
            self.conn.execute(
                """UPDATE loop_runs
                   SET ended_at = ?, total_iterations = ?, stop_reason = ?, total_cost_usd = ?
                   WHERE id = ?""",
                (
                    datetime.now(timezone.utc).isoformat(),
                    total_iterations,
                    stop_reason,
                    cost,
                    run_id,
                ),
            )

    def log_iteration(
        self,
        loop_run_id: int,
        iteration_number: int,
        query: str,
        rationale: str | None,
        target_gap: str | None,
        paper_type: str | None = None,
    ) -> int:
        with self.conn:
            cur = self.conn.execute(
                """INSERT INTO query_iterations
                   (loop_run_id, iteration_number, query_text, rationale, target_gap, paper_type)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (loop_run_id, iteration_number, query, rationale, target_gap, paper_type),
            )
            return cur.lastrowid

    def update_iteration(
        self,
        iteration_id: int,
        papers_found: int,
        papers_processed: int,
        new_compounds: int,
        new_ingredients: int,
    ) -> None:
        with self.conn:
            self.conn.execute(
                """UPDATE query_iterations
                   SET papers_found = ?, papers_processed = ?,
                       new_compounds = ?, new_ingredients = ?
                   WHERE id = ?""",
                (papers_found, papers_processed, new_compounds, new_ingredients, iteration_id),
            )

    def get_query_ledger(self, loop_run_id: int | None = None) -> list[dict]:
        if loop_run_id is not None:
            rows = self.conn.execute(
                """SELECT * FROM query_iterations
                   WHERE loop_run_id = ? ORDER BY iteration_number""",
                (loop_run_id,),
            ).fetchall()
        else:
            rows = self.conn.execute("SELECT * FROM query_iterations ORDER BY id").fetchall()
        return [dict(r) for r in rows]

    # --- Tracing ---

    def log_api_call(self, event) -> None:
        """Persist an APICallEvent to the api_calls table."""
        with self.conn:
            self.conn.execute(
                """INSERT INTO api_calls
                   (model, call_type, input_tokens, output_tokens, cost_usd,
                    paper_doi, iteration_id, loop_run_id,
                    prompt_text, response_text, status, error_message)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    event.model,
                    event.call_type,
                    event.input_tokens,
                    event.output_tokens,
                    event.cost_usd,
                    event.paper_doi,
                    event.iteration_id,
                    event.loop_run_id,
                    event.prompt_text,
                    event.response_text,
                    event.status,
                    event.error_message,
                ),
            )

    # --- Paper pool ---

    def insert_pool_paper(
        self,
        doi: str,
        pmid: str | None,
        title: str,
        abstract: str | None,
        journal: str | None,
        year: str | None,
        authors: str | None,
        harvested_by_query: str | None,
        harvested_iteration_id: int | None,
        has_full_text: bool,
        status: str = "pending",
    ) -> None:
        """Insert a paper into the pool. Skips if DOI already exists."""
        with self.conn:
            self.conn.execute(
                """INSERT OR IGNORE INTO paper_pool
                   (doi, pmid, title, abstract, journal, year, authors,
                    harvested_by_query, harvested_iteration_id,
                    has_full_text, extraction_status)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    doi,
                    pmid,
                    title,
                    abstract,
                    journal,
                    year,
                    authors,
                    harvested_by_query,
                    harvested_iteration_id,
                    int(has_full_text),
                    status,
                ),
            )

    def get_pool_dois(self) -> set[str]:
        """Return all DOIs already in the paper pool."""
        rows = self.conn.execute("SELECT doi FROM paper_pool").fetchall()
        return {r["doi"] for r in rows}

    def get_pending_pool_papers(self) -> list[dict]:
        """Return pool papers with full text that haven't been extracted yet."""
        rows = self.conn.execute(
            """SELECT doi, pmid, title, abstract, journal, year, authors
               FROM paper_pool
               WHERE has_full_text = 1 AND extraction_status = 'pending'
               ORDER BY harvested_at"""
        ).fetchall()
        return [dict(r) for r in rows]

    def get_pool_count(self, has_full_text: bool = True) -> int:
        """Return count of pool papers, optionally filtered by full text availability."""
        row = self.conn.execute(
            "SELECT COUNT(*) as c FROM paper_pool WHERE has_full_text = ?",
            (int(has_full_text),),
        ).fetchone()
        return row["c"]

    def update_pool_status(
        self,
        doi: str,
        status: str,
        iteration_id: int | None = None,
    ) -> None:
        """Update extraction status for a pool paper."""
        with self.conn:
            self.conn.execute(
                """UPDATE paper_pool
                   SET extraction_status = ?,
                       extracted_at = datetime('now'),
                       extracted_iteration_id = ?
                   WHERE doi = ?""",
                (status, iteration_id, doi),
            )

    def get_pool_stats(self) -> dict:
        """Return pool summary: total, with_text, pending, extracted, no_text, errors."""
        row = self.conn.execute(
            """SELECT
                 COUNT(*) as total,
                 SUM(CASE WHEN has_full_text = 1 THEN 1 ELSE 0 END) as with_text,
                 SUM(CASE WHEN extraction_status = 'pending' THEN 1 ELSE 0 END) as pending,
                 SUM(CASE WHEN extraction_status = 'complete' THEN 1 ELSE 0 END) as extracted,
                 SUM(CASE WHEN extraction_status = 'no_full_text' THEN 1 ELSE 0 END) as no_text,
                 SUM(CASE WHEN extraction_status = 'error' THEN 1 ELSE 0 END) as errors
               FROM paper_pool"""
        ).fetchone()
        return dict(row)

    def get_cost_summary(self, loop_run_id: int | None = None) -> dict:
        """Return cost summary, optionally filtered by loop run."""
        where = "WHERE loop_run_id = ?" if loop_run_id else ""
        params = (loop_run_id,) if loop_run_id else ()
        row = self.conn.execute(
            f"""SELECT
                  COUNT(*) as total_calls,
                  SUM(cost_usd) as total_cost,
                  SUM(input_tokens) as total_input_tokens,
                  SUM(output_tokens) as total_output_tokens
                FROM api_calls {where}""",
            params,
        ).fetchone()
        return dict(row)
