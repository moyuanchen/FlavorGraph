"""Extract text from PDF files using PyMuPDF."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pymupdf

logger = logging.getLogger(__name__)


class PDFExtractor:
    def extract_text(self, pdf_path: Path) -> str:
        """Extract text from a PDF file, cleaning headers/footers/references."""
        doc = pymupdf.open(str(pdf_path))
        pages = []
        for page in doc:
            text = page.get_text()
            if text.strip():
                pages.append(text)
        doc.close()

        full_text = "\n\n".join(pages)
        return self._clean_text(full_text)

    def _clean_text(self, text: str) -> str:
        """Remove page numbers, headers/footers, and references section."""
        # Remove standalone page numbers
        text = re.sub(r"\n\s*\d{1,4}\s*\n", "\n", text)

        # Truncate at references section
        ref_pattern = re.compile(
            r"\n\s*(References|REFERENCES|Bibliography|Literature Cited)\s*\n",
            re.IGNORECASE,
        )
        match = ref_pattern.search(text)
        if match:
            text = text[: match.start()]

        # Clean up excessive whitespace
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()
