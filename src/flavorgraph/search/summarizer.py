"""Research state summarizer — pure SQL aggregation formatted as prompt context.

FlavorDB-aware: reports which ingredients have baselines, which are high-priority
(most recipes), and which common ingredient pairs lack interaction studies.
"""

from __future__ import annotations

import logging

from flavorgraph.db.repository import Repository

logger = logging.getLogger(__name__)


class ResearchSummarizer:
    """Formats DB state as three-tier prompt context for the query generator."""

    def __init__(self, repo: Repository):
        self.repo = repo

    def get_coverage_stats(self) -> dict:
        """Tier 1: aggregate stats including FlavorDB coverage."""
        conn = self.repo.conn

        # Basic extraction stats
        basic = conn.execute(
            """SELECT
                 COUNT(DISTINCT el.paper_doi) as total_papers,
                 COUNT(DISTINCT tc.compound_name) as total_compounds,
                 COUNT(DISTINCT i.name) as total_ingredients
               FROM extraction_log el
               LEFT JOIN transformations t ON t.source_paper_doi = el.paper_doi
               LEFT JOIN transformation_compounds tc ON tc.transformation_id = t.id
               LEFT JOIN ingredients i ON i.id = t.ingredient_id
               WHERE el.status IN ('complete', 'abstract_only')"""
        ).fetchone()

        # Top ingredients by transformation count
        top_ingredients = conn.execute(
            """SELECT i.name, COUNT(DISTINCT t.id) as transform_count,
                      COUNT(DISTINCT tc.compound_name) as compound_count
               FROM ingredients i
               JOIN transformations t ON t.ingredient_id = i.id
               JOIN transformation_compounds tc ON tc.transformation_id = t.id
               GROUP BY i.id
               ORDER BY transform_count DESC LIMIT 20"""
        ).fetchall()

        # Top cooking methods
        top_methods = conn.execute(
            """SELECT method, COUNT(*) as paper_count
               FROM transformations
               GROUP BY method ORDER BY paper_count DESC LIMIT 15"""
        ).fetchall()

        # Weak pairs (ingredient x method with <= 1 paper)
        weak_pairs = conn.execute(
            """SELECT i.name, t.method, COUNT(DISTINCT t.source_paper_doi) as papers
               FROM transformations t
               JOIN ingredients i ON i.id = t.ingredient_id
               GROUP BY i.id, t.method
               HAVING papers <= 1
               ORDER BY i.name LIMIT 30"""
        ).fetchall()

        # FlavorDB coverage: ingredients with baselines but no extraction data
        priority_ingredients = conn.execute(
            """SELECT fi.name, fi.entity_id,
                      COUNT(DISTINCT ri.recipe_id) as recipe_count,
                      COUNT(DISTINCT ic.pubchem_id) as baseline_compounds
               FROM flavordb_ingredients fi
               JOIN ingredient_compounds ic ON ic.entity_id = fi.entity_id
               LEFT JOIN ingredients i ON i.flavordb_id = CAST(fi.entity_id AS TEXT)
               LEFT JOIN transformations t ON t.ingredient_id = i.id
               LEFT JOIN recipe_ingredients ri ON ri.entity_id = fi.entity_id
               WHERE t.id IS NULL
               GROUP BY fi.entity_id
               HAVING baseline_compounds > 0
               ORDER BY recipe_count DESC
               LIMIT 20"""
        ).fetchall()

        # FlavorDB overall coverage
        flavordb_total = conn.execute(
            "SELECT COUNT(*) as cnt FROM flavordb_ingredients"
        ).fetchone()["cnt"]
        flavordb_with_data = conn.execute(
            """SELECT COUNT(DISTINCT fi.entity_id) as cnt
               FROM flavordb_ingredients fi
               JOIN ingredients i ON i.flavordb_id = CAST(fi.entity_id AS TEXT)
               JOIN transformations t ON t.ingredient_id = i.id"""
        ).fetchone()["cnt"]

        # Common ingredient pairs in recipes (for interaction study targeting)
        common_pairs = conn.execute(
            """SELECT fi1.name as name1, fi2.name as name2,
                      COUNT(DISTINCT ri1.recipe_id) as co_occurrences
               FROM recipe_ingredients ri1
               JOIN recipe_ingredients ri2
                    ON ri1.recipe_id = ri2.recipe_id AND ri1.entity_id < ri2.entity_id
               JOIN flavordb_ingredients fi1 ON fi1.entity_id = ri1.entity_id
               JOIN flavordb_ingredients fi2 ON fi2.entity_id = ri2.entity_id
               WHERE ri1.entity_id IS NOT NULL AND ri2.entity_id IS NOT NULL
               GROUP BY ri1.entity_id, ri2.entity_id
               ORDER BY co_occurrences DESC
               LIMIT 15"""
        ).fetchall()

        # Low-confidence compounds needing validation, grouped by ingredient
        # Exclude ingredients already targeted for validation queries
        validation_targets = conn.execute(
            """SELECT i.name as ingredient,
                      COUNT(*) as low_conf_count,
                      GROUP_CONCAT(DISTINCT tc.compound_name) as compounds,
                      MIN(tc.confidence) as min_confidence,
                      AVG(tc.confidence) as avg_confidence,
                      SUM(CASE WHEN tc.cas_number IS NULL THEN 1 ELSE 0 END) as missing_cas,
                      SUM(CASE WHEN tc.concentration_ppm IS NULL THEN 1 ELSE 0 END) as missing_conc
               FROM transformation_compounds tc
               JOIN transformations t ON t.id = tc.transformation_id
               JOIN ingredients i ON i.id = t.ingredient_id
               WHERE tc.confidence < 60
               GROUP BY i.id
               ORDER BY low_conf_count DESC
               LIMIT 10"""
        ).fetchall()

        # Ingredients already targeted for validation in this loop run
        validated_ingredients = conn.execute(
            """SELECT DISTINCT qi.target_gap
               FROM query_iterations qi
               WHERE qi.paper_type = 'validation'"""
        ).fetchall()

        return {
            "total_papers": basic["total_papers"],
            "total_compounds": basic["total_compounds"],
            "total_ingredients": basic["total_ingredients"],
            "top_ingredients": [dict(r) for r in top_ingredients],
            "top_methods": [dict(r) for r in top_methods],
            "weak_pairs": [dict(r) for r in weak_pairs],
            "flavordb_total": flavordb_total,
            "flavordb_with_extraction": flavordb_with_data,
            "priority_ingredients": [dict(r) for r in priority_ingredients],
            "common_pairs": [dict(r) for r in common_pairs],
            "validation_targets": [dict(r) for r in validation_targets],
            "validated_ingredients": [r["target_gap"] for r in validated_ingredients],
        }

    def get_query_ledger(self, loop_run_id: int | None = None) -> list[dict]:
        """Tier 2: one-line summary per past query with yield metrics."""
        return self.repo.get_query_ledger(loop_run_id)

    def get_recent_insights(self, last_n: int = 3) -> list[dict]:
        """Tier 3: paper-level summaries for recent iterations."""
        conn = self.repo.conn
        rows = conn.execute(
            """SELECT qi.iteration_number, qi.query_text, qi.rationale,
                      qi.papers_found, qi.papers_processed,
                      qi.new_compounds, qi.new_ingredients
               FROM query_iterations qi
               ORDER BY qi.id DESC LIMIT ?""",
            (last_n,),
        ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def format_context(self, loop_run_id: int | None = None) -> str:
        """Assemble all three tiers into prompt text."""
        parts = []

        # Tier 1: Coverage snapshot
        stats = self.get_coverage_stats()
        parts.append("COVERAGE SNAPSHOT")
        parts.append("=" * 40)
        parts.append(
            f"Papers processed: {stats['total_papers']} | "
            f"Compounds extracted: {stats['total_compounds']} | "
            f"Ingredients: {stats['total_ingredients']}"
        )

        if stats["flavordb_total"]:
            parts.append(
                f"\nFlavorDB baseline: {stats['flavordb_with_extraction']}"
                f"/{stats['flavordb_total']} ingredients have extraction data"
            )

        if stats["top_ingredients"]:
            parts.append("\nTop ingredients by transformation count:")
            for ing in stats["top_ingredients"][:10]:
                parts.append(
                    f"  {ing['name']}: {ing['transform_count']} transforms, "
                    f"{ing['compound_count']} compounds"
                )

        if stats["top_methods"]:
            parts.append("\nCooking methods covered:")
            for m in stats["top_methods"]:
                parts.append(f"  {m['method']}: {m['paper_count']} papers")

        if stats["priority_ingredients"]:
            parts.append(
                "\nHigh-priority ingredients (FlavorDB baseline, no extraction data, sorted by recipe frequency):"
            )
            for ing in stats["priority_ingredients"][:10]:
                parts.append(
                    f"  {ing['name']}: in {ing['recipe_count']} recipes, "
                    f"{ing['baseline_compounds']} baseline compounds"
                )

        if stats["weak_pairs"]:
            parts.append("\nWeak coverage (ingredient x method, <= 1 paper):")
            for wp in stats["weak_pairs"][:15]:
                parts.append(f"  {wp['name']} x {wp['method']}: {wp['papers']} paper(s)")

        if stats["common_pairs"]:
            parts.append("\nMost common ingredient pairs in recipes (interaction study targets):")
            for cp in stats["common_pairs"][:10]:
                parts.append(
                    f"  {cp['name1']} + {cp['name2']}: {cp['co_occurrences']} recipes"
                )

        if stats["validation_targets"]:
            already_validated = set(stats.get("validated_ingredients", []))
            targets = [
                v for v in stats["validation_targets"]
                if v["ingredient"] not in already_validated
            ]
            if targets:
                parts.append(
                    "\nVALIDATION TARGETS (low-confidence compounds, need better papers):"
                )
                for v in targets:
                    compounds = v["compounds"]
                    if len(compounds) > 120:
                        compounds = compounds[:120] + "..."
                    parts.append(
                        f"  {v['ingredient']}: {v['low_conf_count']} compounds below 60 confidence "
                        f"(avg {v['avg_confidence']:.0f}, "
                        f"{v['missing_cas']} missing CAS, "
                        f"{v['missing_conc']} missing concentration)"
                    )
                    parts.append(f"    Compounds: {compounds}")

        # Tier 2: Query history
        ledger = self.get_query_ledger(loop_run_id)
        if ledger:
            parts.append("\n\nQUERY HISTORY")
            parts.append("=" * 40)
            for q in ledger:
                yield_label = "productive" if q["new_compounds"] >= 10 else (
                    "moderate" if q["new_compounds"] >= 3 else "low yield"
                )
                parts.append(
                    f"#{q['iteration_number']}: {q['query_text']}\n"
                    f"    -> {q['papers_found']} found, {q['papers_processed']} processed, "
                    f"{q['new_compounds']} new compounds [{yield_label}]"
                )

        # Tier 3: Recent insights
        recent = self.get_recent_insights(last_n=3)
        if recent:
            parts.append("\n\nRECENT ITERATIONS")
            parts.append("=" * 40)
            for r in recent:
                parts.append(
                    f"Iteration #{r['iteration_number']}:\n"
                    f"  Query: {r['query_text']}\n"
                    f"  Rationale: {r['rationale']}\n"
                    f"  Results: {r['papers_processed']} papers, "
                    f"{r['new_compounds']} new compounds, "
                    f"{r['new_ingredients']} new ingredients"
                )

        return "\n".join(parts)
