from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    anthropic_api_key: str
    ncbi_email: str
    ncbi_api_key: str | None = None
    serpapi_key: str | None = None

    db_path: Path = Path("data/flavorgraph.db")
    paper_cache_dir: Path = Path("data/papers")

    claude_model: str = "claude-haiku-4-5-20251001"
    max_tokens_per_extraction: int = 8192
    extraction_batch_size: int = 15

    confidence_review_threshold: int = 50
    max_concentration_ppm: float = 10_000.0
    suspicious_round_numbers: list[float] = Field(default=[100.0, 500.0, 1000.0, 5000.0, 10000.0])

    # Data ingestion
    culinarydb_path: Path = Path("data/CulinaryDB")

    # Agent loop
    generator_model: str = "claude-opus-4-6"
    loop_max_iterations: int = 20
    loop_max_budget_usd: float = 15.0
    loop_papers_per_iteration: int = 30
    loop_min_new_compounds: int = 5
    loop_dry_threshold: int = 3

    # Paper pool (flyweight)
    pool_harvest_max: int = 100
    pool_select_n: int = 10
    pool_triage_candidates: int = 30
