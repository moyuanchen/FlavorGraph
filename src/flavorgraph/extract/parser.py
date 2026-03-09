"""Parse Claude JSON responses into typed domain objects."""

from __future__ import annotations

import json
import logging
import re

from pydantic import ValidationError

from flavorgraph.extract.schemas import ExtractionResult

logger = logging.getLogger(__name__)


class ExtractionParseError(Exception):
    """Raised when Claude's response cannot be parsed into an ExtractionResult."""


def parse_response(text: str, doi: str) -> ExtractionResult:
    """Parse a Claude response string into an ExtractionResult.

    Handles common issues: markdown fences, extra text wrapping JSON, etc.
    """
    cleaned = _strip_markdown_fences(text)

    # Try direct parse first
    try:
        data = json.loads(cleaned)
        return _validate(data, doi)
    except json.JSONDecodeError:
        pass

    # Try to find JSON object in the text
    json_str = _extract_json_object(cleaned)
    if json_str:
        try:
            data = json.loads(json_str)
            return _validate(data, doi)
        except json.JSONDecodeError:
            pass

    raise ExtractionParseError(
        f"Could not parse JSON from Claude response for {doi}. "
        f"Response starts with: {text[:200]}"
    )


def _strip_markdown_fences(text: str) -> str:
    """Remove ```json ... ``` wrapping if present."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*\n?", "", text)
    text = re.sub(r"\n?```\s*$", "", text)
    return text.strip()


def _extract_json_object(text: str) -> str | None:
    """Find the first top-level JSON object in text."""
    start = text.find("{")
    if start == -1:
        return None
    # Find matching closing brace
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def _validate(data: dict, doi: str) -> ExtractionResult:
    """Validate parsed JSON against the Pydantic schema."""
    # Ensure paper_doi is set
    if "paper_doi" not in data:
        data["paper_doi"] = doi
    try:
        return ExtractionResult.model_validate(data)
    except ValidationError as e:
        logger.warning("Validation errors for %s: %s", doi, e.error_count())
        raise ExtractionParseError(
            f"JSON parsed but failed validation for {doi}: {e}"
        ) from e
