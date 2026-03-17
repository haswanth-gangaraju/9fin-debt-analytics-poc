# 9fin Debt Analytics POC

A Python POC simulating 9fin-style analytics engineering: dbt-layer dimensional warehouse with staging→intermediate→mart patterns, semantic metric layer, data quality contracts, and ELT pipeline validation for debt capital markets data.

## What This Demonstrates

- **dbt Staging → Intermediate → Mart architecture** — three-layer transformation pipeline mirroring dbt model organisation
- **Dimensional modelling** — `FactDebtInstrument`, `DimIssuer`, `DimCreditRating` with surrogate keys and referential integrity
- **Semantic layer / metric definitions** — `SemanticMetrics` defines company-wide consistent KPIs (investment grade %, spread averages, par analysis) — Cube/Omni-compatible pattern
- **Data quality contracts** — schema tests mirroring dbt: `not_null`, `unique`, `accepted_values`, `referential_integrity` across all three layers
- **ELT pipeline validation** — `run_quality_contracts()` catches data divergence before mart layer is exposed to BI tools
- **Row-level lineage** — MD5 row hashes on staging layer for incremental change detection

## Project Structure

```
9fin-debt-analytics-poc/
├── src/
│   ├── __init__.py
│   └── debt_warehouse.py      # Full staging→intermediate→mart pipeline
└── tests/
    ├── __init__.py
    └── test_debt_warehouse.py # 74 tests
```

## Architecture

```
RawDebtRecord (source API)
    │
    ▼  stage_debt_record()
StagingDebtInstrument          ← normalise, rename, parse dates, row hash
    │
    ▼  enrich_staged_record()
IntermediateDebtInstrument     ← classify ratings, compute years_to_maturity, price_to_par
    │
    ├──► DimIssuer              ← dimension: issuer geography and sector
    ├──► DimCreditRating        ← dimension: rating grade (IG / HY / Unrated)
    └──► FactDebtInstrument     ← fact: instrument metrics with FK joins
              │
              ▼  compute_semantic_metrics()
         SemanticMetrics        ← consistent company-wide metric layer
              │
              ▼  run_quality_contracts()
         DataQualityReport      ← 13 tests: not_null / unique / referential_integrity
```

## Key Patterns

### Rating Classification (BBB- boundary)
```python
_INVESTMENT_GRADE_PREFIXES = ("AAA", "AA", "A", "BBB")
_HIGH_YIELD_PREFIXES = ("BB", "B", "CCC", "CC", "C", "D")
```

### Semantic Metric Consistency
Metrics computed in a single `compute_semantic_metrics()` function — equivalent to a Cube measure definition — ensuring all BI consumers read the same values.

### Data Quality Gate
```python
report = run_quality_contracts(staged, enriched, facts, dim_issuers, dim_ratings)
assert report.all_pass  # blocks mart exposure if any test fails
```

## Sample Data

8 realistic UK debt instruments: Rolls-Royce bond (BBB-), Vodafone bond (BBB), Virgin Media bond (BB+), Asda leveraged loan (B+), Barclays CLO (AAA), BP bond (A-), Ocado convertible (unrated), GSK bond (A+).

## Running Tests

```bash
python -m pytest tests/ -v
```

**74 tests — all passing.**

## Skills Demonstrated (9fin JD alignment)

| 9fin Requirement | POC Pattern |
|---|---|
| dbt staging→intermediate→mart | `stage_debt_record()` → `enrich_staged_record()` → `build_fact_debt_instrument()` |
| Semantic layer / metric ownership | `SemanticMetrics` + `compute_semantic_metrics()` |
| Data quality testing (100% mart coverage) | `run_quality_contracts()` — 13 schema tests |
| BigQuery-style dimensional modelling | `FactDebtInstrument` + `DimIssuer` + `DimCreditRating` |
| Referential integrity enforcement | `_test_referential_integrity()` validates FK consistency |
| ELT pipeline validation | Quality gate blocks mart exposure on test failure |
