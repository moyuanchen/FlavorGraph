"""Local filesystem cache for downloaded paper texts."""

from __future__ import annotations

import hashlib
from pathlib import Path


class PaperCache:
    def __init__(self, cache_dir: Path):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _key(self, doi: str) -> str:
        return hashlib.sha256(doi.encode()).hexdigest()[:16]

    def _path(self, doi: str) -> Path:
        return self.cache_dir / f"{self._key(doi)}.txt"

    def get(self, doi: str) -> str | None:
        """Return cached text for a DOI, or None if not cached."""
        p = self._path(doi)
        if p.exists():
            return p.read_text(encoding="utf-8")
        return None

    def put(self, doi: str, text: str) -> None:
        """Cache paper text for a DOI."""
        self._path(doi).write_text(text, encoding="utf-8")

    def has(self, doi: str) -> bool:
        return self._path(doi).exists()
