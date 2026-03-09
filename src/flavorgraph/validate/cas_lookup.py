"""CAS number validation via PubChem."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)

CAS_PATTERN = re.compile(r"^\d{2,7}-\d{2}-\d$")


class CASValidator:
    def __init__(self, cache_path: Path | None = None):
        self._cache: dict[str, str | None] = {}
        self._cache_path = cache_path
        if cache_path and cache_path.exists():
            self._cache = json.loads(cache_path.read_text())

    def _save_cache(self) -> None:
        if self._cache_path:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            self._cache_path.write_text(json.dumps(self._cache, indent=2))

    def validate(
        self, compound_name: str, reported_cas: str | None
    ) -> tuple[bool, str | None]:
        """Validate a CAS number against PubChem lookup.

        Returns (is_valid, expected_cas).
        - (True, cas) if reported matches PubChem
        - (False, expected) if mismatch
        - (True, None) if reported_cas is None (nothing to validate)
        - (True, None) if compound not found in PubChem (benefit of doubt)
        """
        if not reported_cas:
            return True, None

        if not CAS_PATTERN.match(reported_cas):
            return False, None

        expected = self._lookup(compound_name)
        if expected is None:
            # PubChem doesn't know this compound — don't flag
            return True, None

        if expected == reported_cas:
            return True, expected

        return False, expected

    def _lookup(self, compound_name: str) -> str | None:
        """Look up CAS number for a compound name via PubChem."""
        key = compound_name.strip().lower()
        if key in self._cache:
            return self._cache[key]

        cas = self._pubchem_lookup(key)
        self._cache[key] = cas
        self._save_cache()
        return cas

    def _pubchem_lookup(self, compound_name: str) -> str | None:
        """Query PubChem for a compound's CAS number."""
        try:
            import pubchempy as pcp
        except ImportError:
            logger.warning("pubchempy not installed, skipping CAS validation")
            return None

        try:
            compounds = pcp.get_compounds(compound_name, "name")
            if not compounds:
                return None

            # Check synonyms for CAS number pattern
            for syn in compounds[0].synonyms or []:
                if CAS_PATTERN.match(syn):
                    return syn
            return None
        except Exception:
            logger.debug("PubChem lookup failed for: %s", compound_name, exc_info=True)
            return None
