"""CLI entry point for FlavorGraph."""

from __future__ import annotations

import csv
import io
import logging

import click

from flavorgraph.config import Settings
from flavorgraph.db.models import init_db
from flavorgraph.db.repository import Repository


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


@click.group()
@click.option("-v", "--verbose", is_flag=True, help="Enable debug logging")
def main(verbose: bool) -> None:
    """FlavorGraph: Extract cooking transformation data from food chemistry papers."""
    _setup_logging(verbose)


@main.command()
@click.option("--query", "-q", multiple=True, help="Custom PubMed query (repeatable)")
@click.option("--max-results", "-n", default=50, help="Max results per query")
def search(query: tuple[str, ...], max_results: int) -> None:
    """Search PubMed for papers (does not extract)."""
    settings = Settings()
    from flavorgraph.search.pubmed import PubMedSearcher, QUERIES

    searcher = PubMedSearcher(email=settings.ncbi_email, api_key=settings.ncbi_api_key)
    queries = list(query) if query else QUERIES
    papers = searcher.search_all(queries, max_per_query=max_results)

    click.echo(f"\nFound {len(papers)} papers:\n")
    for p in papers:
        doi = p.doi or "no DOI"
        click.echo(f"  [{doi}] {p.title[:100]}")
        if p.journal:
            click.echo(f"    {p.journal} ({p.year})")
    click.echo(f"\nTotal: {len(papers)}")


@main.command()
@click.option("--max-papers", "-n", default=5, help="Max papers to process this run")
@click.option("--query", "-q", multiple=True, help="Custom PubMed query (repeatable)")
def run(max_papers: int, query: tuple[str, ...]) -> None:
    """Run the full extraction pipeline."""
    settings = Settings()
    from flavorgraph.pipeline import ExtractionPipeline

    pipeline = ExtractionPipeline(settings)
    queries = list(query) if query else None
    stats = pipeline.run(queries=queries, max_papers=max_papers)

    click.echo("\nPipeline complete:")
    click.echo(f"  Processed: {stats['processed']}")
    click.echo(f"  Errors:    {stats['errors']}")
    if "api_usage" in stats:
        usage = stats["api_usage"]
        click.echo(f"  API usage: {usage['total_input_tokens']} in / "
                    f"{usage['total_output_tokens']} out tokens")


@main.command()
def status() -> None:
    """Show extraction log summary."""
    settings = Settings()
    conn = init_db(settings.db_path)
    repo = Repository(conn)
    summary = repo.get_extraction_summary()

    click.echo("\nExtraction summary:")
    click.echo(f"  Total papers:   {summary['total_papers']}")
    click.echo(f"  Completed:      {summary['completed']}")
    click.echo(f"  Abstract only:  {summary['abstract_only']}")
    click.echo(f"  Errors:         {summary['errors']}")
    click.echo(f"  Total pairs:    {summary['total_pairs']}")
    click.echo(f"  Total flagged:  {summary['total_flagged']}")

    # Review queue
    pending = repo.get_review_queue(resolved=False)
    click.echo(f"\n  Pending reviews: {len(pending)}")


@main.command()
@click.option("--show-pending", is_flag=True, help="Show pending review items")
@click.option("--resolve", type=int, help="Resolve a review item by ID")
@click.option("--notes", default="", help="Resolution notes (with --resolve)")
def review(show_pending: bool, resolve: int | None, notes: str) -> None:
    """Manage the human review queue."""
    settings = Settings()
    conn = init_db(settings.db_path)
    repo = Repository(conn)

    if resolve is not None:
        repo.resolve_review(resolve, notes)
        click.echo(f"Resolved review item #{resolve}")
        return

    if show_pending or resolve is None:
        items = repo.get_review_queue(resolved=False)
        if not items:
            click.echo("No pending review items.")
            return

        click.echo(f"\n{len(items)} pending review items:\n")
        for item in items:
            click.echo(f"  #{item['id']} [{item['reason']}]")
            click.echo(f"    Compound: {item['compound_name']} "
                        f"(CAS: {item['cas_number'] or 'N/A'})")
            if item["concentration_ppm"] is not None:
                click.echo(f"    Concentration: {item['concentration_ppm']} ppm")
            click.echo(f"    DOI: {item['paper_doi']}")
            if item["raw_excerpt"]:
                excerpt = item["raw_excerpt"][:120]
                click.echo(f"    Excerpt: \"{excerpt}\"")
            click.echo()


@main.command()
@click.option("--format", "fmt", type=click.Choice(["csv", "json"]), default="csv")
@click.option("--output", "-o", type=click.Path(), help="Output file (default: stdout)")
def export(fmt: str, output: str | None) -> None:
    """Export transformations and compounds."""
    settings = Settings()
    conn = init_db(settings.db_path)

    rows = conn.execute(
        """SELECT
             i.name AS ingredient,
             t.method, t.temperature_c, t.time_minutes, t.medium,
             t.source_paper_doi,
             tc.compound_name, tc.cas_number, tc.concentration_ppm,
             tc.measurement_method, tc.confidence, tc.flag_reason
           FROM transformation_compounds tc
           JOIN transformations t ON t.id = tc.transformation_id
           JOIN ingredients i ON i.id = t.ingredient_id
           ORDER BY i.name, t.method, tc.compound_name"""
    ).fetchall()

    if fmt == "csv":
        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow([
            "ingredient", "method", "temperature_c", "time_minutes", "medium",
            "doi", "compound", "cas", "concentration_ppm",
            "measurement_method", "confidence", "flags",
        ])
        for r in rows:
            writer.writerow(list(r))

        text = out.getvalue()
        if output:
            with open(output, "w") as f:
                f.write(text)
            click.echo(f"Exported {len(rows)} rows to {output}")
        else:
            click.echo(text)
    else:
        import json
        data = [dict(r) for r in rows]
        text = json.dumps(data, indent=2)
        if output:
            with open(output, "w") as f:
                f.write(text)
            click.echo(f"Exported {len(rows)} records to {output}")
        else:
            click.echo(text)


@main.command()
def db() -> None:
    """Initialize the database."""
    settings = Settings()
    init_db(settings.db_path)
    click.echo(f"Database initialized at {settings.db_path}")


@main.command()
@click.option("--flavordb", is_flag=True, help="Fetch compounds from FlavorDB2 API")
@click.option("--culinarydb", is_flag=True, help="Load CulinaryDB CSV files")
@click.option("--force", is_flag=True, help="Re-fetch/re-load even if already present")
def ingest(flavordb: bool, culinarydb: bool, force: bool) -> None:
    """Import FlavorDB2 compound data and/or CulinaryDB recipe data."""
    if not flavordb and not culinarydb:
        click.echo("Specify --flavordb and/or --culinarydb. Use --help for details.")
        return

    settings = Settings()
    conn = init_db(settings.db_path)
    repo = Repository(conn)

    if culinarydb:
        _ingest_culinarydb(repo, settings.culinarydb_path)

    if flavordb:
        _ingest_flavordb(repo, force=force)


@main.command()
@click.option("--iterations", "-n", default=None, type=int, help="Max iterations (default: 20)")
@click.option("--budget", "-b", default=None, type=float, help="Max budget in USD (default: 15.0)")
@click.option("--generator-model", default=None, help="Model for query generation (default: claude-sonnet-4-5-20250514)")
@click.option("--papers-per-iter", default=None, type=int, help="Papers per iteration (default: 8)")
@click.option("--dry-run", is_flag=True, help="Generate first query only, don't execute")
def loop(iterations, budget, generator_model, papers_per_iter, dry_run) -> None:
    """Run the feedback loop: generate queries, extract papers, repeat."""
    settings = Settings()
    if generator_model:
        settings.generator_model = generator_model
    if papers_per_iter:
        settings.loop_papers_per_iteration = papers_per_iter

    from flavorgraph.loop import FeedbackLoop

    feedback_loop = FeedbackLoop(settings)
    result = feedback_loop.run(
        max_iterations=iterations,
        max_budget_usd=budget,
        dry_run=dry_run,
    )

    click.echo("\nLoop complete:")
    click.echo(f"  Iterations:  {result.total_iterations}")
    click.echo(f"  Stop reason: {result.stop_reason}")
    click.echo(f"  Papers:      {result.papers_processed}")
    click.echo(f"  Compounds:   {result.new_compounds}")
    click.echo(f"  Cost:        ${result.total_cost_usd:.4f}")


def _ingest_culinarydb(repo: Repository, culinarydb_path) -> None:
    from flavorgraph.ingest.culinarydb_adapter import CulinaryDBAdapter

    adapter = CulinaryDBAdapter()
    base = culinarydb_path

    # Ingredients
    ingredients = adapter.load_ingredients(base / "02_Ingredients.csv")
    for ing in ingredients:
        repo.upsert_flavordb_ingredient(
            ing["entity_id"], ing["name"], ing["category"], ing["synonyms"],
        )
    click.echo(f"  Loaded {len(ingredients)} ingredients")

    # Compound ingredients (spice blends)
    compounds = adapter.load_compound_ingredients(base / "03_Compound_Ingredients.csv")
    for ci in compounds:
        repo.insert_compound_ingredient(
            ci["entity_id"], ci["name"], ci["category"], ci["constituents"],
        )
    click.echo(f"  Loaded {len(compounds)} compound ingredients")

    # Recipes
    recipes = adapter.load_recipes(base / "01_Recipe_Details.csv")
    for r in recipes:
        repo.insert_recipe(r["recipe_id"], r["title"], r["source"], r["cuisine"])
    click.echo(f"  Loaded {len(recipes)} recipes")

    # Recipe-ingredient links (streamed — 456K rows)
    count = 0
    for ri in adapter.load_recipe_ingredients(base / "04_Recipe-Ingredients_Aliases.csv"):
        repo.insert_recipe_ingredient(ri["recipe_id"], ri["entity_id"], ri["original_name"])
        count += 1
        if count % 50_000 == 0:
            click.echo(f"  ... {count} recipe-ingredient links")
    click.echo(f"  Loaded {count} recipe-ingredient links")

    click.echo("CulinaryDB import complete.")


def _ingest_flavordb(repo: Repository, force: bool) -> None:
    from flavorgraph.ingest.flavordb_adapter import FlavorDB2Adapter

    # Get entity IDs from already-loaded ingredients
    rows = repo.conn.execute(
        "SELECT entity_id FROM flavordb_ingredients"
    ).fetchall()
    entity_ids = sorted(r["entity_id"] for r in rows)

    if not entity_ids:
        click.echo("No ingredients in DB. Run --culinarydb first to load ingredient list.")
        return

    skip_ids = set() if force else repo.get_flavordb_entity_ids()
    remaining = len(entity_ids) - len(skip_ids)
    if remaining <= 0:
        click.echo(f"All {len(entity_ids)} ingredients already fetched. Use --force to re-fetch.")
        return

    click.echo(f"Fetching {remaining} ingredients from FlavorDB2 API (1 req/s)...")
    adapter = FlavorDB2Adapter(rate_limit=1.0)
    fetched = 0
    total_compounds = 0

    try:
        for ing in adapter.fetch_all(entity_ids, skip_ids=skip_ids):
            # Update ingredient with API data (name/category from API may be richer)
            if ing["name"]:
                repo.upsert_flavordb_ingredient(
                    ing["entity_id"], ing["name"], ing["category"], ing["synonyms"],
                    mark_fetched=True,
                )

            for comp in ing["compounds"]:
                repo.upsert_flavordb_compound(
                    pubchem_id=comp["pubchem_id"],
                    common_name=comp["common_name"],
                    cas_number=comp["cas_number"],
                    iupac_name=comp["iupac_name"],
                    smiles=comp["smiles"],
                    molecular_weight=comp["molecular_weight"],
                    flavor_profile=comp["flavor_profile"],
                    fema_flavor_profile=comp["fema_flavor_profile"],
                    natural=comp["natural"],
                )
                repo.link_ingredient_compound(ing["entity_id"], comp["pubchem_id"])
                total_compounds += 1

            fetched += 1
            if fetched % 50 == 0:
                click.echo(f"  ... {fetched}/{remaining} ingredients, {total_compounds} compound links")
    finally:
        adapter.close()

    click.echo(f"FlavorDB2 import complete: {fetched} ingredients, {total_compounds} compound links.")


if __name__ == "__main__":
    main()
