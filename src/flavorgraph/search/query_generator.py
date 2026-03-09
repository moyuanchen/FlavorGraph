"""Query generator — Sonnet/Opus generates the next PubMed query based on research context."""

from __future__ import annotations

import json
import logging
import re
from typing import TYPE_CHECKING

import anthropic
from pydantic import BaseModel
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

from flavorgraph.tracing import APICallEvent, compute_cost

if TYPE_CHECKING:
    from flavorgraph.tracing import APICallObserver

logger = logging.getLogger(__name__)

GENERATOR_SYSTEM_PROMPT = """\
You are a research strategist for a food chemistry data extraction project.

## Your role

You generate PubMed search queries that maximize coverage of the cooking \
transformation space. The project extracts structured data from papers: \
given (ingredient, cooking_method, temperature, time, medium), what volatile \
compounds are formed or reduced?

The transform function is: T(ingredient, method, time, temp, medium) → compound_profile

## What you receive

A COVERAGE SNAPSHOT showing:
- What ingredients, methods, and compounds have been extracted so far
- FlavorDB baseline data: which ingredients have known raw compound profiles
- High-priority ingredients (most recipes, no extraction data yet)
- Common ingredient pairs in recipes (interaction study targets)
- Past queries and their yields
- Recent iteration results

## What you output

A single JSON object:
{
  "query": "valid PubMed search string",
  "rationale": "why this query was chosen",
  "target_gap": "what coverage gap this fills",
  "paper_type": "single_ingredient | interaction | process_level | validation",
  "expected_yield": "high | medium | low"
}

## Query strategy

1. **Fill method gaps first**: If entire cooking methods have zero papers \
(fermenting, smoking, pressure cooking), target those before going deeper \
on well-covered methods.

2. **Prioritize ingredients with FlavorDB baselines**: These enable complete \
before→after transform pairs. An ingredient with a FlavorDB baseline AND \
extraction data is a complete training example.

3. **Prioritize common cooking ingredients**: Ingredients that appear in the \
most recipes (garlic, onion, beef, chicken, potato, tomato) have the highest \
downstream value.

4. **Target quantitative data**: Include terms that correlate with quantitative \
papers: "GC-MS", "SPME", "concentration", "ppm", "quantification".

5. **Follow leads from recent findings**: If a paper mentions related work or \
an unexplored compound class, pursue it.

6. **Hunt interaction studies** (~20% of queries): Papers studying how \
ingredients affect each other during cooking. Look at common recipe pairs \
that lack interaction data.

7. **Seek process-level validation** (~10% of queries): Complete dish \
measurements (stew, curry, sauce volatile profiles) that serve as ground truth.

8. **Validate low-confidence data** (~15% of queries): When VALIDATION TARGETS \
are shown, generate queries to find better papers for those specific compounds. \
Target papers with quantitative data (concentrations, CAS numbers) for compounds \
we already have at low confidence. Use paper_type "validation" and put the \
ingredient name in target_gap. IMPORTANT: Do NOT validate the same ingredient \
twice — check the QUERY HISTORY for past validation queries and pick a DIFFERENT \
ingredient each time.

9. **Avoid diminishing returns**: If a query returned < 3 papers, similar \
queries will likely also be dry. Shift to a different area.

10. **Avoid redundancy**: Don't repeat past queries. Check the QUERY HISTORY.

## PubMed syntax rules

- Use field tags: [Title/Abstract], [MeSH Terms]
- Boolean operators: AND, OR, NOT (uppercase)
- Wildcards: * (e.g., "ferment*" matches fermentation, fermented, fermenting)
- Phrases in quotes: "volatile compounds"
- Group with parentheses: ("garlic" OR "allium") AND "volatile"

Output ONLY the JSON object, no other text.
"""


class GeneratedQuery(BaseModel):
    """Output schema for a generated PubMed query."""

    query: str
    rationale: str
    target_gap: str
    paper_type: str  # 'single_ingredient' | 'interaction' | 'process_level'
    expected_yield: str  # 'high' | 'medium' | 'low'


class QueryGenerator:
    """Wraps Anthropic SDK for query generation. Accepts observers for tracing."""

    def __init__(
        self,
        api_key: str,
        model: str = "claude-sonnet-4-5-20250514",
        observers: list[APICallObserver] | None = None,
    ):
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        self._observers = observers or []

    _TOOL_DEF = {
        "name": "submit_query",
        "description": "Submit a generated PubMed search query.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Valid PubMed search string",
                },
                "rationale": {
                    "type": "string",
                    "description": "Why this query was chosen",
                },
                "target_gap": {
                    "type": "string",
                    "description": "What coverage gap this fills",
                },
                "paper_type": {
                    "type": "string",
                    "enum": ["single_ingredient", "interaction", "process_level", "validation"],
                    "description": "Type of papers targeted",
                },
                "expected_yield": {
                    "type": "string",
                    "enum": ["high", "medium", "low"],
                    "description": "Expected result yield",
                },
            },
            "required": ["query", "rationale", "target_gap", "paper_type", "expected_yield"],
        },
    }

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, max=60),
        retry=retry_if_exception_type((anthropic.APIStatusError, ValueError)),
    )
    def generate(
        self,
        context: str,
        iteration_id: int | None = None,
        loop_run_id: int | None = None,
    ) -> GeneratedQuery:
        """Generate next PubMed query from research context."""
        response = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=GENERATOR_SYSTEM_PROMPT,
            tools=[self._TOOL_DEF],
            tool_choice={"type": "tool", "name": "submit_query"},
            messages=[{"role": "user", "content": context}],
        )

        cost = compute_cost(
            self.model, response.usage.input_tokens, response.usage.output_tokens,
        )

        logger.info(
            "Generator: %d in / %d out tokens ($%.4f)",
            response.usage.input_tokens, response.usage.output_tokens, cost,
        )

        # Extract structured tool input
        status = "success"
        error_msg = None
        response_text = None
        try:
            tool_block = next(
                (b for b in response.content if b.type == "tool_use"), None,
            )
            if tool_block is None:
                raise ValueError("No tool_use block in response")
            response_text = json.dumps(tool_block.input)
            result = GeneratedQuery(**tool_block.input)
        except (ValueError, KeyError, TypeError) as e:
            status = "parse_error"
            error_msg = str(e)
            response_text = response_text or str(response.content)
            logger.error("Failed to parse generator response: %s", e)
            self._notify(response, context, response_text, cost, iteration_id,
                         loop_run_id, status, error_msg)
            raise ValueError(f"Generator returned invalid output: {e}") from e

        self._notify(response, context, response_text, cost, iteration_id,
                     loop_run_id, status, error_msg)
        return result

    @staticmethod
    def _extract_json(text: str) -> str:
        """Extract JSON object from response that may contain surrounding text."""
        stripped = text.strip()

        # Extract from markdown fences first: ```json ... ``` or ``` ... ```
        fence_match = re.search(r"```(?:json)?\s*\n(.*?)```", stripped, re.DOTALL)
        if fence_match:
            candidate = fence_match.group(1).strip()
        elif stripped.startswith("{"):
            candidate = stripped
        else:
            # Find first { to last }
            start = stripped.find("{")
            end = stripped.rfind("}")
            if start != -1 and end != -1 and end > start:
                candidate = stripped[start:end + 1]
            else:
                candidate = stripped

        return QueryGenerator._repair_json(candidate)

    @staticmethod
    def _repair_json(text: str) -> str:
        """Fix common LLM JSON quirks: smart quotes, trailing commas, unescaped newlines."""
        # Replace smart quotes with straight quotes
        text = text.replace("\u201c", '"').replace("\u201d", '"')
        text = text.replace("\u2018", "'").replace("\u2019", "'")
        # Remove trailing commas before } or ]
        text = re.sub(r",\s*([}\]])", r"\1", text)
        # Fix unescaped newlines inside string values
        text = re.sub(r'(?<=": ")(.*?)(?="[,\s}])', lambda m: m.group(0).replace("\n", " "), text)
        return text

    def _notify(self, response, prompt, response_text, cost, iteration_id,
                loop_run_id, status, error_msg):
        if not self._observers:
            return
        event = APICallEvent(
            model=self.model,
            call_type="query_generation",
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            cost_usd=cost,
            prompt_text=prompt[:5000] if prompt else None,
            response_text=response_text,
            status=status,
            error_message=error_msg,
            iteration_id=iteration_id,
            loop_run_id=loop_run_id,
        )
        for obs in self._observers:
            obs.on_api_call(event)
