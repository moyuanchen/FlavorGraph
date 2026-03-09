"""Confidence scoring for extracted compounds."""

from __future__ import annotations

from flavorgraph.extract.schemas import ExtractedCompound, ExtractedTransformation

ANALYTICAL_METHODS = {"GC-MS", "GC-FID", "HPLC", "GC-O", "SPME-GC-MS", "SPME-GC-FID", "HS-SPME-GC-MS"}


def score_confidence(
    compound: ExtractedCompound,
    transformation: ExtractedTransformation,
) -> int:
    """Score confidence 0-100 based on data completeness and quality.

    Rubric:
      90-100: Quantitative + GC-MS/HPLC + CAS + concentration + method/time/temp
      70-89:  Quantitative but missing one detail
      50-69:  Semi-quantitative or inferred from figures
      30-49:  Qualitative only
       0-29:  Inferred, not explicit, or ambiguous
    """
    score = 50  # baseline

    # Positive: quantitative concentration data
    if compound.concentration_ppm is not None:
        score += 20
    elif compound.concentration_range is not None:
        score += 15

    # Positive: CAS number present
    if compound.cas_number is not None:
        score += 10

    # Positive: analytical method
    if compound.measurement_method and compound.measurement_method.upper() in ANALYTICAL_METHODS:
        score += 10

    # Positive: explicit conditions
    if transformation.temperature_c is not None:
        score += 5
    if transformation.time_minutes is not None:
        score += 5

    # Negative: no concentration data at all
    if compound.concentration_ppm is None and compound.concentration_range is None:
        score -= 20

    # Negative: no measurement method
    if not compound.measurement_method:
        score -= 10

    # Negative: sensory-only method
    if compound.measurement_method and compound.measurement_method.lower() == "sensory":
        score -= 15

    return max(0, min(100, score))
