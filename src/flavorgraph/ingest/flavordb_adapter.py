"""Adapter: transforms FlavorDB2 JSON API responses to internal models."""

from __future__ import annotations

import logging
import time
from typing import Iterator

import httpx

logger = logging.getLogger(__name__)


class FlavorDB2Adapter:
    """Fetches ingredient data from the FlavorDB2 JSON API and adapts it
    to our internal schema (selecting ~10 fields from ~45 per compound)."""

    BASE_URL = "https://cosylab.iiitd.edu.in/flavordb/entities_json"

    def __init__(self, rate_limit: float = 1.0):
        """rate_limit: minimum seconds between requests (academic resource)."""
        self._rate_limit = rate_limit
        self._last_request = 0.0
        self._client = httpx.Client(timeout=30.0)

    def fetch_ingredient(self, entity_id: int) -> dict | None:
        """Fetch one ingredient + its compounds from FlavorDB2 API.

        Returns adapted dict with keys:
            entity_id, name, category, synonyms,
            compounds: [{pubchem_id, common_name, cas_number, iupac_name,
                         smiles, molecular_weight, flavor_profile,
                         fema_flavor_profile, natural}]

        Returns None if the entity doesn't exist or has no data.
        """
        self._throttle()
        try:
            resp = self._client.get(self.BASE_URL, params={"id": entity_id})
            resp.raise_for_status()
        except httpx.HTTPError as e:
            logger.warning("Failed to fetch entity %d: %s", entity_id, e)
            return None

        data = resp.json()
        if not data:
            return None

        # The response is a dict with top-level entity info + "molecules" list
        # But sometimes the response is just a list of molecules without entity metadata
        # Handle both shapes
        if isinstance(data, list):
            # Some entity IDs return a bare list of molecules
            molecules = data
            name = None
            category = None
            synonyms = None
        elif isinstance(data, dict):
            molecules = data.get("molecules", [])
            name = data.get("entity_alias_readable")
            category = data.get("category_readable")
            synonyms = data.get("entity_alias_synonyms")
        else:
            return None

        compounds = []
        for mol in molecules:
            pubchem_id = mol.get("pubchem_id")
            if not pubchem_id:
                continue
            try:
                pubchem_id = int(pubchem_id)
            except (ValueError, TypeError):
                continue

            compounds.append({
                "pubchem_id": pubchem_id,
                "common_name": mol.get("common_name", ""),
                "cas_number": self._normalize_cas(mol.get("cas_id")),
                "iupac_name": mol.get("iupac_name"),
                "smiles": mol.get("smile"),
                "molecular_weight": self._safe_float(mol.get("molecular_weight")),
                "flavor_profile": mol.get("flavor_profile"),
                "fema_flavor_profile": mol.get("fema_flavor_profile"),
                "natural": 1 if mol.get("natural") else 0,
            })

        return {
            "entity_id": entity_id,
            "name": name,
            "category": category,
            "synonyms": synonyms,
            "compounds": compounds,
        }

    def fetch_all(
        self, entity_ids: list[int], skip_ids: set[int] | None = None,
    ) -> Iterator[dict]:
        """Fetch all ingredients. Resumable via skip_ids.

        Yields adapted dicts (same shape as fetch_ingredient).
        Logs progress every 50 ingredients.
        """
        skip = skip_ids or set()
        total = len(entity_ids)
        fetched = 0
        skipped = 0

        for i, eid in enumerate(entity_ids):
            if eid in skip:
                skipped += 1
                continue

            result = self.fetch_ingredient(eid)
            if result is not None:
                yield result
                fetched += 1

            if (i + 1) % 50 == 0 or i + 1 == total:
                logger.info(
                    "[flavordb] %d/%d fetched (%d skipped, %d new)",
                    i + 1, total, skipped, fetched,
                )

    def close(self) -> None:
        self._client.close()

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request
        if elapsed < self._rate_limit:
            time.sleep(self._rate_limit - elapsed)
        self._last_request = time.monotonic()

    @staticmethod
    def _normalize_cas(cas_raw: str | None) -> str | None:
        """FlavorDB uses @-separated multiple CAS numbers. Take the first."""
        if not cas_raw or not cas_raw.strip():
            return None
        return cas_raw.split("@")[0].strip() or None

    @staticmethod
    def _safe_float(val) -> float | None:
        if val is None:
            return None
        try:
            return float(val)
        except (ValueError, TypeError):
            return None
