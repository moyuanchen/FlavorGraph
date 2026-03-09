"""SQLite schema creation and migration."""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS ingredients (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    flavordb_id TEXT
);

CREATE TABLE IF NOT EXISTS transformations (
    id INTEGER PRIMARY KEY,
    ingredient_id INTEGER NOT NULL REFERENCES ingredients(id),
    method TEXT NOT NULL,
    temperature_c REAL,
    time_minutes REAL,
    medium TEXT,
    source_paper_doi TEXT NOT NULL,
    confidence REAL
);

CREATE INDEX IF NOT EXISTS idx_transformations_ingredient_method
    ON transformations(ingredient_id, method);

CREATE TABLE IF NOT EXISTS transformation_compounds (
    id INTEGER PRIMARY KEY,
    transformation_id INTEGER NOT NULL REFERENCES transformations(id),
    compound_name TEXT NOT NULL,
    cas_number TEXT,
    concentration_ppm REAL,
    measurement_method TEXT,
    confidence REAL,
    flag_reason TEXT
);

CREATE TABLE IF NOT EXISTS extraction_log (
    paper_doi TEXT PRIMARY KEY,
    title TEXT,
    query_used TEXT,
    extracted_at TEXT NOT NULL DEFAULT (datetime('now')),
    pairs_found INTEGER NOT NULL DEFAULT 0,
    flagged_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'pending'
);

CREATE TABLE IF NOT EXISTS review_queue (
    id INTEGER PRIMARY KEY,
    transformation_compound_id INTEGER NOT NULL REFERENCES transformation_compounds(id),
    paper_doi TEXT NOT NULL,
    reason TEXT NOT NULL,
    raw_excerpt TEXT,
    resolved INTEGER NOT NULL DEFAULT 0,
    resolved_at TEXT,
    resolution_notes TEXT
);

-- FlavorDB2 data
CREATE TABLE IF NOT EXISTS flavordb_ingredients (
    entity_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT,
    synonyms TEXT,
    fetched_at TEXT
);

CREATE TABLE IF NOT EXISTS flavordb_compounds (
    pubchem_id INTEGER PRIMARY KEY,
    common_name TEXT NOT NULL,
    cas_number TEXT,
    iupac_name TEXT,
    smiles TEXT,
    molecular_weight REAL,
    flavor_profile TEXT,
    fema_flavor_profile TEXT,
    natural INTEGER DEFAULT 1
);

CREATE TABLE IF NOT EXISTS ingredient_compounds (
    entity_id INTEGER REFERENCES flavordb_ingredients(entity_id),
    pubchem_id INTEGER REFERENCES flavordb_compounds(pubchem_id),
    PRIMARY KEY (entity_id, pubchem_id)
);

-- CulinaryDB data
CREATE TABLE IF NOT EXISTS recipes (
    recipe_id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    source TEXT,
    cuisine TEXT
);

CREATE TABLE IF NOT EXISTS recipe_ingredients (
    recipe_id INTEGER REFERENCES recipes(recipe_id),
    entity_id INTEGER,
    original_name TEXT NOT NULL,
    PRIMARY KEY (recipe_id, original_name)
);

CREATE INDEX IF NOT EXISTS idx_recipe_ingredients_entity
    ON recipe_ingredients(entity_id);

CREATE TABLE IF NOT EXISTS compound_ingredients (
    entity_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT,
    constituents TEXT
);

-- Agent loop tables
CREATE TABLE IF NOT EXISTS loop_runs (
    id INTEGER PRIMARY KEY,
    generator_model TEXT NOT NULL,
    started_at TEXT NOT NULL DEFAULT (datetime('now')),
    ended_at TEXT,
    total_iterations INTEGER DEFAULT 0,
    stop_reason TEXT,
    total_cost_usd REAL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS query_iterations (
    id INTEGER PRIMARY KEY,
    loop_run_id INTEGER REFERENCES loop_runs(id),
    iteration_number INTEGER NOT NULL,
    query_text TEXT NOT NULL,
    rationale TEXT,
    target_gap TEXT,
    paper_type TEXT,
    papers_found INTEGER DEFAULT 0,
    papers_processed INTEGER DEFAULT 0,
    new_compounds INTEGER DEFAULT 0,
    new_ingredients INTEGER DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS api_calls (
    id INTEGER PRIMARY KEY,
    timestamp TEXT NOT NULL DEFAULT (datetime('now')),
    model TEXT NOT NULL,
    call_type TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cost_usd REAL NOT NULL,
    paper_doi TEXT,
    iteration_id INTEGER,
    loop_run_id INTEGER,
    prompt_text TEXT,
    response_text TEXT,
    status TEXT NOT NULL DEFAULT 'success',
    error_message TEXT
);

CREATE INDEX IF NOT EXISTS idx_api_calls_type ON api_calls(call_type);
CREATE INDEX IF NOT EXISTS idx_api_calls_loop ON api_calls(loop_run_id);

-- Paper pool (flyweight factory for agent loop)
CREATE TABLE IF NOT EXISTS paper_pool (
    doi TEXT PRIMARY KEY,
    pmid TEXT,
    title TEXT NOT NULL,
    abstract TEXT,
    journal TEXT,
    year TEXT,
    authors TEXT,
    harvested_at TEXT NOT NULL DEFAULT (datetime('now')),
    harvested_by_query TEXT,
    harvested_iteration_id INTEGER,
    has_full_text INTEGER NOT NULL DEFAULT 0,
    extraction_status TEXT NOT NULL DEFAULT 'pending',
    extracted_at TEXT,
    extracted_iteration_id INTEGER
);

CREATE INDEX IF NOT EXISTS idx_paper_pool_status
    ON paper_pool(extraction_status);
CREATE INDEX IF NOT EXISTS idx_paper_pool_has_text
    ON paper_pool(has_full_text);
"""

# Migration: add iteration_id to extraction_log if not present
_MIGRATION_EXTRACTION_LOG_ITERATION = """
ALTER TABLE extraction_log ADD COLUMN iteration_id INTEGER;
"""


def init_db(db_path: Path) -> sqlite3.Connection:
    """Create the database and tables, return a connection."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(SCHEMA_SQL)

    # Run migrations for existing databases
    cols = {row[1] for row in conn.execute("PRAGMA table_info(extraction_log)")}
    if "iteration_id" not in cols:
        conn.execute(_MIGRATION_EXTRACTION_LOG_ITERATION)
        conn.commit()

    return conn
