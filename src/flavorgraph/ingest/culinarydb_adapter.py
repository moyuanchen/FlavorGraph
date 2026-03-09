"""Adapter: transforms CulinaryDB CSV files to internal models."""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Iterator

logger = logging.getLogger(__name__)


class CulinaryDBAdapter:
    """Reads CulinaryDB CSV files and yields normalized dicts for the repository."""

    def load_ingredients(self, path: Path) -> list[dict]:
        """02_Ingredients.csv → list of {entity_id, name, category, synonyms}"""
        rows = []
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    entity_id = int(row["Entity ID"])
                except (ValueError, KeyError):
                    continue
                rows.append({
                    "entity_id": entity_id,
                    "name": row.get("Aliased Ingredient Name", "").strip(),
                    "category": row.get("Category", "").strip() or None,
                    "synonyms": row.get("Ingredient Synonyms", "").strip() or None,
                })
        logger.info("Loaded %d ingredients from %s", len(rows), path.name)
        return rows

    def load_recipes(self, path: Path) -> list[dict]:
        """01_Recipe_Details.csv → list of {recipe_id, title, source, cuisine}"""
        rows = []
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    recipe_id = int(row["Recipe ID"])
                except (ValueError, KeyError):
                    continue
                rows.append({
                    "recipe_id": recipe_id,
                    "title": row.get("Title", "").strip(),
                    "source": row.get("Source", "").strip() or None,
                    "cuisine": row.get("Cuisine", "").strip() or None,
                })
        logger.info("Loaded %d recipes from %s", len(rows), path.name)
        return rows

    def load_recipe_ingredients(self, path: Path) -> Iterator[dict]:
        """04_Recipe-Ingredients_Aliases.csv → iterator of {recipe_id, entity_id, original_name}.

        Yields instead of returning a list — this file has 456K rows.
        """
        count = 0
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    recipe_id = int(row["Recipe ID"])
                except (ValueError, KeyError):
                    continue
                entity_id_str = row.get("Entity ID", "").strip()
                try:
                    entity_id = int(entity_id_str)
                except (ValueError, TypeError):
                    entity_id = None
                yield {
                    "recipe_id": recipe_id,
                    "entity_id": entity_id,
                    "original_name": row.get("Original Ingredient Name", "").strip(),
                }
                count += 1
        logger.info("Loaded %d recipe-ingredient links from %s", count, path.name)

    def load_compound_ingredients(self, path: Path) -> list[dict]:
        """03_Compound_Ingredients.csv → list of {entity_id, name, category, constituents}"""
        rows = []
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    entity_id = int(row["entity_id"])
                except (ValueError, KeyError):
                    continue
                rows.append({
                    "entity_id": entity_id,
                    "name": row.get("Compound Ingredient Name", "").strip(),
                    "category": row.get("Category", "").strip() or None,
                    "constituents": row.get("Contituent Ingredients", "").strip() or None,
                })
        logger.info("Loaded %d compound ingredients from %s", len(rows), path.name)
        return rows
