"""Flag-for-review rules engine."""

from __future__ import annotations

from flavorgraph.extract.schemas import ExtractedCompound

SUSPICIOUS_ROUND = {100.0, 500.0, 1000.0, 5000.0, 10000.0}


def check_flags(
    compound: ExtractedCompound,
    confidence: int,
    cas_valid: bool,
    expected_cas: str | None,
    max_concentration_ppm: float = 10_000.0,
) -> list[str]:
    """Check a compound against all flag rules. Returns list of reason strings."""
    flags: list[str] = []

    if confidence < 50:
        flags.append(f"low_confidence:{confidence}")

    ppm = compound.concentration_ppm
    if ppm is not None:
        if ppm > max_concentration_ppm:
            flags.append(f"high_concentration:{ppm}ppm")
        if ppm in SUSPICIOUS_ROUND:
            flags.append(f"suspiciously_round:{ppm}ppm")

    if not cas_valid:
        reported = compound.cas_number or "none"
        exp = expected_cas or "unknown"
        flags.append(f"cas_mismatch:reported={reported},expected={exp}")

    if len(compound.raw_excerpt) < 20:
        flags.append("thin_evidence")

    return flags
