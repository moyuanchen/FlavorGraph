# FlavorGraph

An AI agent that reads food chemistry papers and extracts structured cooking transformation data — what happens to volatile compounds when you cook an ingredient.

## Setup

```bash
pip install -e ".[dev]"
cp .env.example .env   # Windows: copy .env.example .env
# Add your ANTHROPIC_API_KEY and NCBI_EMAIL to .env
```

### Pre-loaded data

The `data/` directory includes:
- `flavorgraph.db` — SQLite database with FlavorDB baselines, CulinaryDB recipes, and all extracted data
- `papers/` — cached full-text papers (275 files)
- `CulinaryDB/` — recipe and ingredient CSVs from [CulinaryDB](https://cosylab.iiitd.edu.in/culinarydb/)

### Commands

```bash
# Initialize database (creates tables if missing)
python -m flavorgraph db

# Run the feedback loop (10 iterations, $15 budget cap)
python -m flavorgraph loop -n 10 -b 15.0

# Generate first query without executing (dry run)
python -m flavorgraph loop --dry-run

# Run extraction pipeline on specific papers
python -m flavorgraph run -n 5

# Check extraction status
python -m flavorgraph status

# Show items needing human review
python -m flavorgraph review --show-pending

# Export all data
python -m flavorgraph export -o results.csv
```

## The problem

We know what raw ingredients contain ([FlavorDB](https://cosylab.iiitd.edu.in/flavordb2/): 25,595 compounds across 906 ingredients). We know what finished dishes taste like. But the **transformation** between those two states — what happens to allicin in garlic when it hits 180°C oil for 2 minutes versus 10 minutes — is scattered across thousands of food chemistry papers with no unified schema.

## What this agent does

It reads the literature autonomously, extracts the implicit transform data into explicit rows, validates each extraction, and builds a reference table:

```
T(ingredient, method, temperature, time, medium) → {compound: concentration, ...}
```

### The feedback loop

An outer loop (Opus) examines what's been extracted so far, identifies gaps in coverage, and generates the next PubMed query. An inner loop (Haiku) does the actual paper processing. The system gets smarter each iteration — it knows what it's already covered and targets the highest-value gaps.

```
Opus examines coverage gaps
        │
  ┌─────▼──────┐
  │  HARVEST    │  PubMed search → download OA papers → cache on disk
  └─────┬──────┘
  ┌─────▼──────┐
  │  SELECT     │  Keyword filter → Haiku abstract triage → pick top N
  └─────┬──────┘
  ┌─────▼──────┐
  │  EXTRACT    │  Haiku reads full text → structured compound data
  └─────┬──────┘
        │
  Check stopping criteria (budget, diminishing returns, query exhaustion)
        │
  Loop or stop
```

Papers persist across iterations in a shared pool (flyweight pattern) — a garlic paper cached in iteration 1 can be selected for an "allium interaction" query in iteration 5.

### Current dataset

From a single 10-iteration run ($4.69 total cost):

| Metric | Count |
|--------|-------|
| Papers in pool | 334 |
| Papers extracted | 60 |
| Unique ingredients | 81 |
| Cooking methods | 65 |
| Unique compounds | 669 |
| Compound records | 1,520 |

Each record includes the compound name, CAS number, concentration in ppm, measurement method (GC-MS, SPME, etc.), and a mandatory `raw_excerpt` citing the exact source text.

451 of the 669 extracted compounds are **not in FlavorDB** — these are Maillard reaction products, lipid oxidation products, and other volatiles that only form during cooking.

### Validation

Every extraction is scored for confidence (0-100) based on data completeness:
- Quantitative concentration data (+20)
- CAS number present (+10)
- Analytical method like GC-MS (+10)
- Explicit temperature/time conditions (+5 each)
- CAS numbers are validated against PubChem
- Suspicious concentrations (>10,000 ppm, round numbers) are flagged for review

## Where this is going

The reference table is training data for a **transform function** that predicts cooked compound profiles from raw ingredient baselines. A recipe is a DAG of ingredients and cooking steps — each node applies a transform, and the root node's compound profile maps to perceptual taste dimensions (sweet, umami, spicy, etc.).

Two approaches to modeling the composition:

1. **Perturbation theory** (chemistry-first): individual transforms + sparse interaction corrections
2. **Learned latent transform** (data-first): attention-based model learns composition directly

The question is whether they converge — does the transformer rediscover the perturbation structure from data?

## Architecture

```
src/flavorgraph/
├── loop.py                    # Feedback loop orchestrator (Facade pattern)
├── pipeline.py                # Search → Acquire → Extract → Validate → Store
├── config.py                  # pydantic-settings from .env
├── cli.py                     # Click CLI
├── acquire/
│   ├── paper_pool.py          # Flyweight factory: harvest, select, track papers
│   ├── pmc_open_access.py     # PMC BioC XML API client
│   ├── unpaywall.py           # Unpaywall PDF fallback
│   └── cache.py               # Filesystem paper cache
├── search/
│   ├── pubmed.py              # PubMed E-utilities client
│   ├── query_generator.py     # Opus generates next PubMed query from coverage gaps
│   ├── summarizer.py          # SQL aggregation → 3-tier context for the generator
│   └── dedup.py               # DOI-based deduplication
├── extract/
│   ├── llm_client.py          # Anthropic SDK wrapper with retry + tracing
│   ├── schemas.py             # Pydantic extraction models
│   └── parser.py              # JSON response parser
├── validate/
│   ├── confidence.py          # Additive/subtractive scoring (0-100)
│   ├── cas_lookup.py          # PubChem CAS validation
│   └── flags.py               # Flag rules: low confidence, high concentration, CAS mismatch
├── ingest/
│   ├── flavordb_adapter.py    # FlavorDB2 API → internal models
│   └── culinarydb_adapter.py  # CulinaryDB CSV → internal models
├── db/
│   ├── models.py              # Raw SQLite DDL (15 tables, no ORM)
│   └── repository.py          # Typed data access layer
└── tracing.py                 # Observer pattern: API call logging + cost tracking
```

### Design patterns

- **Flyweight** — Paper text on disk is shared across loop iterations via `paper_pool` table
- **Facade** — `FeedbackLoop.run()` orchestrates summarizer + generator + pipeline + stopping criteria
- **Strategy** — Pluggable stopping criteria (max iterations, budget, diminishing returns, query exhaustion)
- **Observer** — API clients notify tracers after each call; tracing is decoupled from business logic
- **Adapter** — FlavorDB and CulinaryDB adapters isolate external data shapes from internal schema

## Cost

The extraction agent runs on Claude Haiku (~$0.08/paper for extraction, ~$0.01/iteration for abstract triage) with Opus for query generation (~$0.11/iteration). A 10-iteration run processing 60 papers costs ~$4.70.

## License

MIT
