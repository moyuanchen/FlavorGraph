"""API call tracing via Observer pattern.

APICallEvent is published by API clients (ExtractionClient, QueryGenerator).
SQLiteTracer observes and persists to the api_calls table.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from flavorgraph.db.repository import Repository

MODEL_PRICING = {
    # (input_per_million_tokens, output_per_million_tokens)
    "claude-3-haiku-20240307": (0.25, 1.25),
    "claude-haiku-4-5-20251001": (1.00, 5.00),
    "claude-sonnet-4-20250514": (3.00, 15.00),
    "claude-opus-4-6": (15.00, 75.00),
}


def compute_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Compute USD cost for an API call. Returns 0 for unknown models."""
    input_rate, output_rate = MODEL_PRICING.get(model, (0, 0))
    return (input_tokens * input_rate + output_tokens * output_rate) / 1_000_000


@dataclass
class APICallEvent:
    """Value object published by API clients to observers."""

    model: str
    call_type: str  # 'extraction' | 'query_generation'
    input_tokens: int
    output_tokens: int
    cost_usd: float
    prompt_text: str | None = None
    response_text: str | None = None
    status: str = "success"  # 'success' | 'parse_error' | 'api_error'
    error_message: str | None = None
    paper_doi: str | None = None
    iteration_id: int | None = None
    loop_run_id: int | None = None


class APICallObserver(Protocol):
    """Observer protocol for API call events."""

    def on_api_call(self, event: APICallEvent) -> None: ...


class SQLiteTracer:
    """Observer: persists API call events to the api_calls table."""

    def __init__(self, repo: Repository):
        self.repo = repo

    def on_api_call(self, event: APICallEvent) -> None:
        self.repo.log_api_call(event)
