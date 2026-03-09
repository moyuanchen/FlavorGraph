"""Pydantic models for structured extraction output from Claude."""

from __future__ import annotations

from pydantic import BaseModel


class ExtractedCompound(BaseModel):
    compound_name: str
    cas_number: str | None = None
    concentration_ppm: float | None = None
    concentration_range: tuple[float, float] | None = None
    measurement_method: str | None = None
    raw_excerpt: str


class ExtractedTransformation(BaseModel):
    ingredient: str
    cooking_method: str
    temperature_c: float | None = None
    time_minutes: float | None = None
    medium: str | None = None
    compounds_formed: list[ExtractedCompound] = []
    compounds_reduced: list[ExtractedCompound] = []


class ExtractionResult(BaseModel):
    paper_doi: str
    transformations: list[ExtractedTransformation]
    extraction_notes: str | None = None
