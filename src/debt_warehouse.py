"""
9fin Debt Analytics POC — dbt-style dimensional warehouse.

Demonstrates:
- Staging → intermediate → mart layer architecture (dbt pattern)
- Dimensional modelling: debt instrument fact tables and dimension tables
- Semantic layer metric definitions with consistency enforcement
- Data quality contracts (schema tests: not_null, unique, referential integrity)
- ELT pipeline validation with lineage tracking
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Enums and constants
# ---------------------------------------------------------------------------

class InstrumentType(Enum):
    BOND = "bond"
    LOAN = "loan"
    CLO = "clo"
    ABS = "abs"
    CONVERTIBLE = "convertible"


class RatingGrade(Enum):
    INVESTMENT_GRADE = "investment_grade"
    HIGH_YIELD = "high_yield"
    UNRATED = "unrated"


class TestResult(Enum):
    PASS = "pass"
    FAIL = "fail"
    WARN = "warn"


class LayerName(Enum):
    STAGING = "staging"
    INTERMEDIATE = "intermediate"
    MART = "mart"


# ---------------------------------------------------------------------------
# Raw source row (pre-staging)
# ---------------------------------------------------------------------------

@dataclass
class RawDebtRecord:
    """Simulates a raw row arriving from an ELT source (e.g. 9fin API ingest)."""
    instrument_id: str
    instrument_name: str
    instrument_type: str
    issuer_id: str
    issuer_name: str
    issuer_country: str
    issuer_sector: str
    coupon_rate_pct: Optional[float]
    maturity_date: Optional[str]   # ISO string from source
    face_value_usd: Optional[float]
    current_price_usd: Optional[float]
    credit_rating: Optional[str]
    yield_to_maturity_pct: Optional[float]
    spread_bps: Optional[int]
    extracted_at: str              # ISO timestamp


# ---------------------------------------------------------------------------
# LAYER 1 — Staging
# Normalise types, rename columns, enforce minimal not-null constraints.
# ---------------------------------------------------------------------------

@dataclass
class StagingDebtInstrument:
    instrument_id: str
    instrument_name: str
    instrument_type: str
    issuer_id: str
    issuer_name: str
    issuer_country: str
    issuer_sector: str
    coupon_rate_pct: Optional[float]
    maturity_date: Optional[date]
    face_value_usd: Optional[float]
    current_price_usd: Optional[float]
    credit_rating: Optional[str]
    yield_to_maturity_pct: Optional[float]
    spread_bps: Optional[int]
    extracted_at: str
    _row_hash: str = field(default="", repr=False)


def _parse_date(s: Optional[str]) -> Optional[date]:
    if not s:
        return None
    try:
        return date.fromisoformat(s[:10])
    except ValueError:
        return None


def _row_hash(r: RawDebtRecord) -> str:
    key = f"{r.instrument_id}|{r.coupon_rate_pct}|{r.current_price_usd}|{r.extracted_at}"
    return hashlib.md5(key.encode()).hexdigest()


def stage_debt_record(raw: RawDebtRecord) -> StagingDebtInstrument:
    """Staging model: clean and normalise a raw record."""
    return StagingDebtInstrument(
        instrument_id=raw.instrument_id.strip().upper(),
        instrument_name=raw.instrument_name.strip(),
        instrument_type=raw.instrument_type.strip().lower(),
        issuer_id=raw.issuer_id.strip().upper(),
        issuer_name=raw.issuer_name.strip(),
        issuer_country=raw.issuer_country.strip().upper(),
        issuer_sector=raw.issuer_sector.strip().lower(),
        coupon_rate_pct=raw.coupon_rate_pct,
        maturity_date=_parse_date(raw.maturity_date),
        face_value_usd=raw.face_value_usd,
        current_price_usd=raw.current_price_usd,
        credit_rating=raw.credit_rating.strip().upper() if raw.credit_rating else None,
        yield_to_maturity_pct=raw.yield_to_maturity_pct,
        spread_bps=raw.spread_bps,
        extracted_at=raw.extracted_at,
        _row_hash=_row_hash(raw),
    )


def stage_batch(records: List[RawDebtRecord]) -> List[StagingDebtInstrument]:
    return [stage_debt_record(r) for r in records]


# ---------------------------------------------------------------------------
# LAYER 2 — Intermediate
# Business logic: derive classification, enrich with computed fields.
# ---------------------------------------------------------------------------

@dataclass
class IntermediateDebtInstrument:
    instrument_id: str
    instrument_name: str
    instrument_type: InstrumentType
    issuer_id: str
    issuer_name: str
    issuer_country: str
    issuer_sector: str
    coupon_rate_pct: Optional[float]
    maturity_date: Optional[date]
    face_value_usd: Optional[float]
    current_price_usd: Optional[float]
    credit_rating: Optional[str]
    rating_grade: RatingGrade
    yield_to_maturity_pct: Optional[float]
    spread_bps: Optional[int]
    years_to_maturity: Optional[float]
    price_to_par: Optional[float]
    extracted_at: str
    _row_hash: str


_INVESTMENT_GRADE_PREFIXES = ("AAA", "AA", "A", "BBB")
_HIGH_YIELD_PREFIXES = ("BB", "B", "CCC", "CC", "C", "D")

REFERENCE_DATE = date(2026, 1, 1)  # fixed for deterministic tests


def _classify_rating(rating: Optional[str]) -> RatingGrade:
    if not rating:
        return RatingGrade.UNRATED
    r = rating.upper()
    for prefix in _INVESTMENT_GRADE_PREFIXES:
        if r.startswith(prefix):
            return RatingGrade.INVESTMENT_GRADE
    for prefix in _HIGH_YIELD_PREFIXES:
        if r.startswith(prefix):
            return RatingGrade.HIGH_YIELD
    return RatingGrade.UNRATED


def _years_to_maturity(maturity: Optional[date], ref: date = REFERENCE_DATE) -> Optional[float]:
    if maturity is None:
        return None
    delta_days = (maturity - ref).days
    return round(delta_days / 365.25, 4)


def _price_to_par(current: Optional[float], face: Optional[float]) -> Optional[float]:
    if current is None or face is None or face == 0:
        return None
    return round(current / face, 6)


def _resolve_instrument_type(type_str: str) -> InstrumentType:
    mapping = {t.value: t for t in InstrumentType}
    return mapping.get(type_str, InstrumentType.BOND)


def enrich_staged_record(staged: StagingDebtInstrument) -> IntermediateDebtInstrument:
    """Intermediate model: classify and compute derived fields."""
    return IntermediateDebtInstrument(
        instrument_id=staged.instrument_id,
        instrument_name=staged.instrument_name,
        instrument_type=_resolve_instrument_type(staged.instrument_type),
        issuer_id=staged.issuer_id,
        issuer_name=staged.issuer_name,
        issuer_country=staged.issuer_country,
        issuer_sector=staged.issuer_sector,
        coupon_rate_pct=staged.coupon_rate_pct,
        maturity_date=staged.maturity_date,
        face_value_usd=staged.face_value_usd,
        current_price_usd=staged.current_price_usd,
        credit_rating=staged.credit_rating,
        rating_grade=_classify_rating(staged.credit_rating),
        yield_to_maturity_pct=staged.yield_to_maturity_pct,
        spread_bps=staged.spread_bps,
        years_to_maturity=_years_to_maturity(staged.maturity_date),
        price_to_par=_price_to_par(staged.current_price_usd, staged.face_value_usd),
        extracted_at=staged.extracted_at,
        _row_hash=staged._row_hash,
    )


def enrich_batch(staged: List[StagingDebtInstrument]) -> List[IntermediateDebtInstrument]:
    return [enrich_staged_record(s) for s in staged]


# ---------------------------------------------------------------------------
# LAYER 3 — Mart: Dimension tables
# ---------------------------------------------------------------------------

@dataclass
class DimIssuer:
    issuer_key: str          # surrogate key (hash of issuer_id)
    issuer_id: str
    issuer_name: str
    issuer_country: str
    issuer_sector: str


@dataclass
class DimCreditRating:
    rating_key: str          # surrogate key (hash of credit_rating)
    credit_rating: Optional[str]
    rating_grade: RatingGrade
    is_investment_grade: bool
    is_high_yield: bool


def _surrogate_key(value: str) -> str:
    return hashlib.md5(value.encode()).hexdigest()[:12]


def build_dim_issuer(record: IntermediateDebtInstrument) -> DimIssuer:
    return DimIssuer(
        issuer_key=_surrogate_key(record.issuer_id),
        issuer_id=record.issuer_id,
        issuer_name=record.issuer_name,
        issuer_country=record.issuer_country,
        issuer_sector=record.issuer_sector,
    )


def build_dim_credit_rating(record: IntermediateDebtInstrument) -> DimCreditRating:
    grade = record.rating_grade
    return DimCreditRating(
        rating_key=_surrogate_key(record.credit_rating or "UNRATED"),
        credit_rating=record.credit_rating,
        rating_grade=grade,
        is_investment_grade=(grade == RatingGrade.INVESTMENT_GRADE),
        is_high_yield=(grade == RatingGrade.HIGH_YIELD),
    )


# ---------------------------------------------------------------------------
# LAYER 3 — Mart: Fact table
# ---------------------------------------------------------------------------

@dataclass
class FactDebtInstrument:
    instrument_key: str       # surrogate key
    instrument_id: str
    instrument_name: str
    instrument_type: InstrumentType
    issuer_key: str
    rating_key: str
    coupon_rate_pct: Optional[float]
    maturity_date: Optional[date]
    face_value_usd: Optional[float]
    current_price_usd: Optional[float]
    yield_to_maturity_pct: Optional[float]
    spread_bps: Optional[int]
    years_to_maturity: Optional[float]
    price_to_par: Optional[float]
    extracted_at: str


def build_fact_debt_instrument(
    record: IntermediateDebtInstrument,
    dim_issuer: DimIssuer,
    dim_rating: DimCreditRating,
) -> FactDebtInstrument:
    return FactDebtInstrument(
        instrument_key=_surrogate_key(record.instrument_id),
        instrument_id=record.instrument_id,
        instrument_name=record.instrument_name,
        instrument_type=record.instrument_type,
        issuer_key=dim_issuer.issuer_key,
        rating_key=dim_rating.rating_key,
        coupon_rate_pct=record.coupon_rate_pct,
        maturity_date=record.maturity_date,
        face_value_usd=record.face_value_usd,
        current_price_usd=record.current_price_usd,
        yield_to_maturity_pct=record.yield_to_maturity_pct,
        spread_bps=record.spread_bps,
        years_to_maturity=record.years_to_maturity,
        price_to_par=record.price_to_par,
        extracted_at=record.extracted_at,
    )


# ---------------------------------------------------------------------------
# SEMANTIC LAYER — Metric definitions
# Business-owned metric contracts; maps to Cube/Omni-style exposure.
# ---------------------------------------------------------------------------

@dataclass
class SemanticMetrics:
    """Consistent company-wide metric definitions derived from mart layer."""
    total_instruments: int
    total_face_value_usd: float
    avg_coupon_rate_pct: Optional[float]
    avg_yield_to_maturity_pct: Optional[float]
    avg_spread_bps: Optional[float]
    investment_grade_count: int
    high_yield_count: int
    unrated_count: int
    investment_grade_pct: float
    high_yield_pct: float
    avg_years_to_maturity: Optional[float]
    below_par_count: int            # instruments trading below face value
    above_par_count: int


def compute_semantic_metrics(
    facts: List[FactDebtInstrument],
    dim_ratings: Dict[str, DimCreditRating],
) -> SemanticMetrics:
    """Semantic layer: compute consistent metric set from fact + dim tables."""
    n = len(facts)
    if n == 0:
        return SemanticMetrics(
            total_instruments=0, total_face_value_usd=0.0,
            avg_coupon_rate_pct=None, avg_yield_to_maturity_pct=None,
            avg_spread_bps=None,
            investment_grade_count=0, high_yield_count=0, unrated_count=0,
            investment_grade_pct=0.0, high_yield_pct=0.0,
            avg_years_to_maturity=None,
            below_par_count=0, above_par_count=0,
        )

    total_face = sum(f.face_value_usd or 0.0 for f in facts)

    coupons = [f.coupon_rate_pct for f in facts if f.coupon_rate_pct is not None]
    avg_coupon = round(sum(coupons) / len(coupons), 4) if coupons else None

    ytms = [f.yield_to_maturity_pct for f in facts if f.yield_to_maturity_pct is not None]
    avg_ytm = round(sum(ytms) / len(ytms), 4) if ytms else None

    spreads = [f.spread_bps for f in facts if f.spread_bps is not None]
    avg_spread = round(sum(spreads) / len(spreads), 2) if spreads else None

    ig_count = sum(
        1 for f in facts
        if dim_ratings.get(f.rating_key, DimCreditRating("", None, RatingGrade.UNRATED, False, False)).is_investment_grade
    )
    hy_count = sum(
        1 for f in facts
        if dim_ratings.get(f.rating_key, DimCreditRating("", None, RatingGrade.UNRATED, False, False)).is_high_yield
    )
    un_count = n - ig_count - hy_count

    ytm_vals = [f.years_to_maturity for f in facts if f.years_to_maturity is not None]
    avg_ytm_val = round(sum(ytm_vals) / len(ytm_vals), 4) if ytm_vals else None

    below_par = sum(1 for f in facts if f.price_to_par is not None and f.price_to_par < 1.0)
    above_par = sum(1 for f in facts if f.price_to_par is not None and f.price_to_par > 1.0)

    return SemanticMetrics(
        total_instruments=n,
        total_face_value_usd=round(total_face, 2),
        avg_coupon_rate_pct=avg_coupon,
        avg_yield_to_maturity_pct=avg_ytm,
        avg_spread_bps=avg_spread,
        investment_grade_count=ig_count,
        high_yield_count=hy_count,
        unrated_count=un_count,
        investment_grade_pct=round(ig_count / n * 100, 2),
        high_yield_pct=round(hy_count / n * 100, 2),
        avg_years_to_maturity=avg_ytm_val,
        below_par_count=below_par,
        above_par_count=above_par,
    )


# ---------------------------------------------------------------------------
# DATA QUALITY CONTRACTS — schema test definitions
# Mirrors dbt tests: not_null, unique, referential integrity, accepted_values
# ---------------------------------------------------------------------------

@dataclass
class QualityTestResult:
    test_name: str
    layer: LayerName
    column: str
    result: TestResult
    failures: int
    message: str


def _test_not_null(rows: list, column_fn, column_name: str, layer: LayerName) -> QualityTestResult:
    failures = sum(1 for r in rows if column_fn(r) is None)
    return QualityTestResult(
        test_name="not_null",
        layer=layer,
        column=column_name,
        result=TestResult.FAIL if failures > 0 else TestResult.PASS,
        failures=failures,
        message=f"{failures} null(s) found" if failures else "OK",
    )


def _test_unique(rows: list, column_fn, column_name: str, layer: LayerName) -> QualityTestResult:
    values = [column_fn(r) for r in rows]
    seen: set = set()
    dupes = 0
    for v in values:
        if v in seen:
            dupes += 1
        seen.add(v)
    return QualityTestResult(
        test_name="unique",
        layer=layer,
        column=column_name,
        result=TestResult.FAIL if dupes > 0 else TestResult.PASS,
        failures=dupes,
        message=f"{dupes} duplicate(s)" if dupes else "OK",
    )


def _test_referential_integrity(
    fact_rows: List[FactDebtInstrument],
    dim_keys: set,
    fk_fn,
    fk_name: str,
) -> QualityTestResult:
    orphans = sum(1 for f in fact_rows if fk_fn(f) not in dim_keys)
    return QualityTestResult(
        test_name="referential_integrity",
        layer=LayerName.MART,
        column=fk_name,
        result=TestResult.FAIL if orphans > 0 else TestResult.PASS,
        failures=orphans,
        message=f"{orphans} orphan FK(s)" if orphans else "OK",
    )


@dataclass
class DataQualityReport:
    tests: List[QualityTestResult]

    @property
    def all_pass(self) -> bool:
        return all(t.result == TestResult.PASS for t in self.tests)

    @property
    def failure_count(self) -> int:
        return sum(1 for t in self.tests if t.result == TestResult.FAIL)

    def failures(self) -> List[QualityTestResult]:
        return [t for t in self.tests if t.result == TestResult.FAIL]


def run_quality_contracts(
    staged: List[StagingDebtInstrument],
    enriched: List[IntermediateDebtInstrument],
    facts: List[FactDebtInstrument],
    dim_issuers: List[DimIssuer],
    dim_ratings: List[DimCreditRating],
) -> DataQualityReport:
    """Run all dbt-equivalent quality tests across all three layers."""
    tests: List[QualityTestResult] = []

    # --- Staging tests ---
    tests.append(_test_not_null(staged, lambda r: r.instrument_id, "instrument_id", LayerName.STAGING))
    tests.append(_test_not_null(staged, lambda r: r.issuer_id, "issuer_id", LayerName.STAGING))
    tests.append(_test_unique(staged, lambda r: r.instrument_id, "instrument_id", LayerName.STAGING))
    tests.append(_test_unique(staged, lambda r: r._row_hash, "_row_hash", LayerName.STAGING))

    # --- Intermediate tests ---
    tests.append(_test_not_null(enriched, lambda r: r.instrument_id, "instrument_id", LayerName.INTERMEDIATE))
    tests.append(_test_not_null(enriched, lambda r: r.rating_grade, "rating_grade", LayerName.INTERMEDIATE))
    tests.append(_test_unique(enriched, lambda r: r.instrument_id, "instrument_id", LayerName.INTERMEDIATE))

    # --- Mart fact tests ---
    tests.append(_test_not_null(facts, lambda r: r.instrument_key, "instrument_key", LayerName.MART))
    tests.append(_test_not_null(facts, lambda r: r.issuer_key, "issuer_key", LayerName.MART))
    tests.append(_test_not_null(facts, lambda r: r.rating_key, "rating_key", LayerName.MART))
    tests.append(_test_unique(facts, lambda r: r.instrument_key, "instrument_key", LayerName.MART))

    # --- Referential integrity ---
    issuer_keys = {d.issuer_key for d in dim_issuers}
    rating_keys = {d.rating_key for d in dim_ratings}
    tests.append(_test_referential_integrity(facts, issuer_keys, lambda f: f.issuer_key, "issuer_key"))
    tests.append(_test_referential_integrity(facts, rating_keys, lambda f: f.rating_key, "rating_key"))

    return DataQualityReport(tests=tests)


# ---------------------------------------------------------------------------
# FULL ELT PIPELINE — raw → staged → enriched → mart → semantic → QA
# ---------------------------------------------------------------------------

@dataclass
class WarehouseBuildResult:
    staged: List[StagingDebtInstrument]
    enriched: List[IntermediateDebtInstrument]
    facts: List[FactDebtInstrument]
    dim_issuers: Dict[str, DimIssuer]      # keyed by issuer_key
    dim_ratings: Dict[str, DimCreditRating]  # keyed by rating_key
    metrics: SemanticMetrics
    quality_report: DataQualityReport


def build_debt_warehouse(raw_records: List[RawDebtRecord]) -> WarehouseBuildResult:
    """End-to-end ELT: raw → staging → intermediate → mart + semantic layer."""
    # Layer 1: staging
    staged = stage_batch(raw_records)

    # Layer 2: intermediate
    enriched = enrich_batch(staged)

    # Layer 3: dimensions (deduplicated by key)
    dim_issuers: Dict[str, DimIssuer] = {}
    dim_ratings: Dict[str, DimCreditRating] = {}
    for rec in enriched:
        d_issuer = build_dim_issuer(rec)
        d_rating = build_dim_credit_rating(rec)
        dim_issuers[d_issuer.issuer_key] = d_issuer
        dim_ratings[d_rating.rating_key] = d_rating

    # Layer 3: fact
    facts: List[FactDebtInstrument] = []
    for rec in enriched:
        d_issuer = dim_issuers[_surrogate_key(rec.issuer_id)]
        d_rating = dim_ratings[_surrogate_key(rec.credit_rating or "UNRATED")]
        facts.append(build_fact_debt_instrument(rec, d_issuer, d_rating))

    # Semantic layer metrics
    metrics = compute_semantic_metrics(facts, dim_ratings)

    # Data quality contracts
    quality_report = run_quality_contracts(
        staged, enriched, facts,
        list(dim_issuers.values()), list(dim_ratings.values()),
    )

    return WarehouseBuildResult(
        staged=staged,
        enriched=enriched,
        facts=facts,
        dim_issuers=dim_issuers,
        dim_ratings=dim_ratings,
        metrics=metrics,
        quality_report=quality_report,
    )


# ---------------------------------------------------------------------------
# SAMPLE DATA — realistic debt instrument dataset for testing
# ---------------------------------------------------------------------------

def build_sample_raw_records() -> List[RawDebtRecord]:
    return [
        RawDebtRecord(
            instrument_id="BOND-001", instrument_name="Rolls-Royce 5.75% 2027",
            instrument_type="bond", issuer_id="ISS-001",
            issuer_name="Rolls-Royce Holdings", issuer_country="GB", issuer_sector="industrials",
            coupon_rate_pct=5.75, maturity_date="2027-03-15",
            face_value_usd=1000.0, current_price_usd=1045.0,
            credit_rating="BBB-", yield_to_maturity_pct=4.92, spread_bps=145,
            extracted_at="2026-01-01T00:00:00Z",
        ),
        RawDebtRecord(
            instrument_id="BOND-002", instrument_name="Vodafone 3.25% 2029",
            instrument_type="bond", issuer_id="ISS-002",
            issuer_name="Vodafone Group", issuer_country="GB", issuer_sector="telecom",
            coupon_rate_pct=3.25, maturity_date="2029-06-30",
            face_value_usd=1000.0, current_price_usd=962.0,
            credit_rating="BBB", yield_to_maturity_pct=3.89, spread_bps=112,
            extracted_at="2026-01-01T00:00:00Z",
        ),
        RawDebtRecord(
            instrument_id="BOND-003", instrument_name="Virgin Media 6.00% 2030",
            instrument_type="bond", issuer_id="ISS-003",
            issuer_name="Virgin Media", issuer_country="GB", issuer_sector="telecom",
            coupon_rate_pct=6.00, maturity_date="2030-01-15",
            face_value_usd=1000.0, current_price_usd=998.0,
            credit_rating="BB+", yield_to_maturity_pct=6.04, spread_bps=350,
            extracted_at="2026-01-01T00:00:00Z",
        ),
        RawDebtRecord(
            instrument_id="LOAN-001", instrument_name="Asda TLB 2028",
            instrument_type="loan", issuer_id="ISS-004",
            issuer_name="Asda Group", issuer_country="GB", issuer_sector="retail",
            coupon_rate_pct=None, maturity_date="2028-11-01",
            face_value_usd=2000.0, current_price_usd=1910.0,
            credit_rating="B+", yield_to_maturity_pct=8.50, spread_bps=480,
            extracted_at="2026-01-01T00:00:00Z",
        ),
        RawDebtRecord(
            instrument_id="CLO-001", instrument_name="Barclays CLO 2026 Class A",
            instrument_type="clo", issuer_id="ISS-005",
            issuer_name="Barclays Structured Finance", issuer_country="GB", issuer_sector="financial_services",
            coupon_rate_pct=1.20, maturity_date="2026-08-20",
            face_value_usd=500.0, current_price_usd=499.5,
            credit_rating="AAA", yield_to_maturity_pct=1.38, spread_bps=42,
            extracted_at="2026-01-01T00:00:00Z",
        ),
        RawDebtRecord(
            instrument_id="BOND-004", instrument_name="BP 2.50% 2031",
            instrument_type="bond", issuer_id="ISS-006",
            issuer_name="BP plc", issuer_country="GB", issuer_sector="energy",
            coupon_rate_pct=2.50, maturity_date="2031-04-06",
            face_value_usd=1000.0, current_price_usd=940.0,
            credit_rating="A-", yield_to_maturity_pct=3.28, spread_bps=86,
            extracted_at="2026-01-01T00:00:00Z",
        ),
        RawDebtRecord(
            instrument_id="CONV-001", instrument_name="Ocado Conv 0.75% 2027",
            instrument_type="convertible", issuer_id="ISS-007",
            issuer_name="Ocado Group", issuer_country="GB", issuer_sector="technology",
            coupon_rate_pct=0.75, maturity_date="2027-01-18",
            face_value_usd=1000.0, current_price_usd=880.0,
            credit_rating=None, yield_to_maturity_pct=5.10, spread_bps=None,
            extracted_at="2026-01-01T00:00:00Z",
        ),
        RawDebtRecord(
            instrument_id="BOND-005", instrument_name="GSK 4.20% 2043",
            instrument_type="bond", issuer_id="ISS-008",
            issuer_name="GSK plc", issuer_country="GB", issuer_sector="healthcare",
            coupon_rate_pct=4.20, maturity_date="2043-03-18",
            face_value_usd=1000.0, current_price_usd=1002.0,
            credit_rating="A+", yield_to_maturity_pct=4.17, spread_bps=78,
            extracted_at="2026-01-01T00:00:00Z",
        ),
    ]
