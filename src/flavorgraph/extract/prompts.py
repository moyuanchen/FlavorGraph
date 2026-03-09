"""Prompt templates for Claude extraction of cooking transformation data."""

from __future__ import annotations

import json

from flavorgraph.extract.schemas import ExtractionResult

SYSTEM_PROMPT = """\
You are a food chemistry data extraction specialist. Your task is to extract \
structured data about how cooking/thermal processing changes the volatile \
compound profile of food ingredients.

Extract ONLY information explicitly stated in the paper. Never infer or \
hallucinate data. Use null for any field where the paper does not provide \
explicit information.

For each cooking transformation described in the paper, extract:
- The food ingredient being cooked
- The cooking method (roasting, frying, boiling, steaming, grilling, baking, etc.)
- Temperature in Celsius (only if explicitly stated, do NOT infer from method name)
- Time in minutes (only if explicitly stated)
- Cooking medium (water, oil, air, etc.)

For each volatile compound mentioned in relation to a transformation, extract:
- Compound name (use the most specific chemical name given)
- CAS registry number (only if stated in the paper)
- Concentration in ppm (only if quantitative data is given; convert from ppb if needed)
- If a range is given instead of a single value, use concentration_range as [low, high]
- Measurement method (GC-MS, GC-FID, HPLC, GC-O, SPME-GC-MS, sensory, etc.)
- raw_excerpt: the EXACT verbatim text from the paper that supports this data point

Classify compounds as either "formed" (increased/appeared after cooking) or \
"reduced" (decreased/disappeared after cooking) relative to the raw ingredient.

Do NOT infer concentrations from figures unless you can clearly read axis values. \
If data comes from a table, include the table header context in raw_excerpt.

Output a single JSON object matching this schema:
""" + json.dumps(ExtractionResult.model_json_schema(), indent=2)


def make_user_prompt(paper_text: str, doi: str) -> str:
    """Build the user message containing the paper text."""
    return (
        f"Paper DOI: {doi}\n\n"
        "--- PAPER TEXT BEGIN ---\n"
        f"{paper_text}\n"
        "--- PAPER TEXT END ---\n\n"
        "Extract all cooking transformation and volatile compound data from this paper. "
        "Output only the JSON object, no other text."
    )
