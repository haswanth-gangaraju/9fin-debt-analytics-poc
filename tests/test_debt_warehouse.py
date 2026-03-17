"""
Tests for 9fin Debt Analytics POC — debt_warehouse.py
Covers staging, intermediate, mart, semantic layer, data quality contracts, and full pipeline.
"""

import pytest
from datetime import date

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from debt_warehouse import (
    # Enums
    InstrumentType, RatingGrade, TestResult, LayerName,
    # Raw
    RawDebtRecord,
    # Staging
    StagingDebtInstrument, stage_debt_record, stage_batch,
    # Intermediate
    IntermediateDebtInstrument, enrich_staged_record, enrich_batch,
    _classify_rating, _years_to_maturity, _price_to_par, _resolve_instrument_type,
    REFERENCE_DATE,
    # Mart dims
    DimIssuer, DimCreditRating, build_dim_issuer, build_dim_credit_rating,
    # Mart fact
    FactDebtInstrument, build_fact_debt_instrument,
    # Semantic
    SemanticMetrics, compute_semantic_metrics,
    # QA
    QualityTestResult, DataQualityReport, run_quality_contracts,
    # Pipeline
    WarehouseBuildResult, build_debt_warehouse,
    # Sample data
    build_sample_raw_records,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def bond_raw():
    return RawDebtRecord(
        instrument_id="  bond-001  ", instrument_name="Rolls-Royce 5.75% 2027",
        instrument_type="bond", issuer_id="  iss-001  ",
        issuer_name="Rolls-Royce", issuer_country="gb", issuer_sector="industrials",
        coupon_rate_pct=5.75, maturity_date="2027-03-15",
        face_value_usd=1000.0, current_price_usd=1045.0,
        credit_rating=" bbb- ", yield_to_maturity_pct=4.92, spread_bps=145,
        extracted_at="2026-01-01T00:00:00Z",
    )


@pytest.fixture
def staged_bond(bond_raw):
    return stage_debt_record(bond_raw)


@pytest.fixture
def enriched_bond(staged_bond):
    return enrich_staged_record(staged_bond)


@pytest.fixture
def sample_records():
    return build_sample_raw_records()


@pytest.fixture
def warehouse(sample_records):
    return build_debt_warehouse(sample_records)


# ---------------------------------------------------------------------------
# STAGING TESTS
# ---------------------------------------------------------------------------

class TestStaging:
    def test_instrument_id_uppercased_and_stripped(self, staged_bond):
        assert staged_bond.instrument_id == "BOND-001"

    def test_issuer_id_uppercased_and_stripped(self, staged_bond):
        assert staged_bond.issuer_id == "ISS-001"

    def test_credit_rating_uppercased_and_stripped(self, staged_bond):
        assert staged_bond.credit_rating == "BBB-"

    def test_instrument_type_lowercased(self, staged_bond):
        assert staged_bond.instrument_type == "bond"

    def test_maturity_date_parsed(self, staged_bond):
        assert staged_bond.maturity_date == date(2027, 3, 15)

    def test_maturity_date_none_on_missing(self):
        raw = RawDebtRecord(
            "X1", "X name", "bond", "I1", "Issuer", "US", "tech",
            5.0, None, 1000.0, 950.0, "BBB", 5.5, 100, "2026-01-01T00:00:00Z",
        )
        staged = stage_debt_record(raw)
        assert staged.maturity_date is None

    def test_row_hash_generated(self, staged_bond):
        assert len(staged_bond._row_hash) == 32

    def test_row_hash_deterministic(self, bond_raw):
        s1 = stage_debt_record(bond_raw)
        s2 = stage_debt_record(bond_raw)
        assert s1._row_hash == s2._row_hash

    def test_stage_batch_returns_correct_count(self, sample_records):
        staged = stage_batch(sample_records)
        assert len(staged) == len(sample_records)

    def test_none_coupon_preserved(self):
        raw = RawDebtRecord(
            "CLO-X", "CLO", "clo", "I2", "Issuer", "US", "finance",
            None, "2030-01-01", 500.0, 498.0, "AAA", 1.4, 40, "2026-01-01T00:00:00Z",
        )
        staged = stage_debt_record(raw)
        assert staged.coupon_rate_pct is None

    def test_none_credit_rating_preserved(self):
        raw = RawDebtRecord(
            "CONV-X", "Conv", "convertible", "I3", "Issuer", "GB", "tech",
            0.75, "2027-01-01", 1000.0, 880.0, None, 5.1, None, "2026-01-01T00:00:00Z",
        )
        staged = stage_debt_record(raw)
        assert staged.credit_rating is None


# ---------------------------------------------------------------------------
# INTERMEDIATE TESTS — rating classification
# ---------------------------------------------------------------------------

class TestRatingClassification:
    def test_aaa_is_investment_grade(self):
        assert _classify_rating("AAA") == RatingGrade.INVESTMENT_GRADE

    def test_aa_plus_is_investment_grade(self):
        assert _classify_rating("AA+") == RatingGrade.INVESTMENT_GRADE

    def test_a_minus_is_investment_grade(self):
        assert _classify_rating("A-") == RatingGrade.INVESTMENT_GRADE

    def test_bbb_minus_is_investment_grade(self):
        assert _classify_rating("BBB-") == RatingGrade.INVESTMENT_GRADE

    def test_bb_plus_is_high_yield(self):
        assert _classify_rating("BB+") == RatingGrade.HIGH_YIELD

    def test_b_is_high_yield(self):
        assert _classify_rating("B") == RatingGrade.HIGH_YIELD

    def test_ccc_is_high_yield(self):
        assert _classify_rating("CCC") == RatingGrade.HIGH_YIELD

    def test_none_rating_is_unrated(self):
        assert _classify_rating(None) == RatingGrade.UNRATED

    def test_empty_string_is_unrated(self):
        assert _classify_rating("") == RatingGrade.UNRATED

    def test_unknown_rating_is_unrated(self):
        assert _classify_rating("NR") == RatingGrade.UNRATED


# ---------------------------------------------------------------------------
# INTERMEDIATE TESTS — years to maturity
# ---------------------------------------------------------------------------

class TestYearsToMaturity:
    def test_future_maturity_positive(self):
        future = date(2031, 1, 1)
        ytm = _years_to_maturity(future, REFERENCE_DATE)
        assert ytm is not None
        assert ytm > 0

    def test_past_maturity_negative(self):
        past = date(2020, 1, 1)
        ytm = _years_to_maturity(past, REFERENCE_DATE)
        assert ytm is not None
        assert ytm < 0

    def test_none_maturity_returns_none(self):
        assert _years_to_maturity(None) is None

    def test_approx_5_years(self):
        mat = date(2031, 1, 1)
        ytm = _years_to_maturity(mat, REFERENCE_DATE)
        assert 4.9 < ytm < 5.1


# ---------------------------------------------------------------------------
# INTERMEDIATE TESTS — price to par
# ---------------------------------------------------------------------------

class TestPriceToPar:
    def test_above_par(self):
        result = _price_to_par(1050.0, 1000.0)
        assert result == pytest.approx(1.05, abs=0.001)

    def test_below_par(self):
        result = _price_to_par(950.0, 1000.0)
        assert result == pytest.approx(0.95, abs=0.001)

    def test_at_par(self):
        result = _price_to_par(1000.0, 1000.0)
        assert result == pytest.approx(1.0, abs=0.001)

    def test_none_current_returns_none(self):
        assert _price_to_par(None, 1000.0) is None

    def test_none_face_returns_none(self):
        assert _price_to_par(1000.0, None) is None

    def test_zero_face_returns_none(self):
        assert _price_to_par(1000.0, 0.0) is None


# ---------------------------------------------------------------------------
# INTERMEDIATE TESTS — instrument type resolution
# ---------------------------------------------------------------------------

class TestInstrumentTypeResolution:
    def test_bond(self):
        assert _resolve_instrument_type("bond") == InstrumentType.BOND

    def test_loan(self):
        assert _resolve_instrument_type("loan") == InstrumentType.LOAN

    def test_clo(self):
        assert _resolve_instrument_type("clo") == InstrumentType.CLO

    def test_abs(self):
        assert _resolve_instrument_type("abs") == InstrumentType.ABS

    def test_convertible(self):
        assert _resolve_instrument_type("convertible") == InstrumentType.CONVERTIBLE

    def test_unknown_defaults_to_bond(self):
        assert _resolve_instrument_type("unknown_type") == InstrumentType.BOND


# ---------------------------------------------------------------------------
# INTERMEDIATE TESTS — enrichment
# ---------------------------------------------------------------------------

class TestEnrichment:
    def test_rating_grade_set(self, enriched_bond):
        assert enriched_bond.rating_grade == RatingGrade.INVESTMENT_GRADE

    def test_instrument_type_enum(self, enriched_bond):
        assert enriched_bond.instrument_type == InstrumentType.BOND

    def test_years_to_maturity_computed(self, enriched_bond):
        assert enriched_bond.years_to_maturity is not None
        assert enriched_bond.years_to_maturity > 0

    def test_price_to_par_above_par(self, enriched_bond):
        assert enriched_bond.price_to_par is not None
        assert enriched_bond.price_to_par > 1.0

    def test_enrich_batch_count(self, sample_records):
        staged = stage_batch(sample_records)
        enriched = enrich_batch(staged)
        assert len(enriched) == len(staged)


# ---------------------------------------------------------------------------
# DIMENSION TABLE TESTS
# ---------------------------------------------------------------------------

class TestDimensions:
    def test_dim_issuer_surrogate_key_deterministic(self, enriched_bond):
        d1 = build_dim_issuer(enriched_bond)
        d2 = build_dim_issuer(enriched_bond)
        assert d1.issuer_key == d2.issuer_key

    def test_dim_issuer_fields(self, enriched_bond):
        dim = build_dim_issuer(enriched_bond)
        assert dim.issuer_id == enriched_bond.issuer_id
        assert dim.issuer_country == enriched_bond.issuer_country

    def test_dim_credit_rating_investment_grade_flags(self, enriched_bond):
        dim = build_dim_credit_rating(enriched_bond)
        assert dim.is_investment_grade is True
        assert dim.is_high_yield is False

    def test_dim_credit_rating_unrated_flags(self):
        raw = RawDebtRecord(
            "CONV-1", "Conv", "convertible", "ISS-X", "OcadoCo", "GB", "tech",
            0.75, "2027-01-01", 1000.0, 880.0, None, 5.1, None, "2026-01-01T00:00:00Z",
        )
        enriched = enrich_staged_record(stage_debt_record(raw))
        dim = build_dim_credit_rating(enriched)
        assert dim.is_investment_grade is False
        assert dim.is_high_yield is False
        assert dim.rating_grade == RatingGrade.UNRATED


# ---------------------------------------------------------------------------
# FACT TABLE TESTS
# ---------------------------------------------------------------------------

class TestFactTable:
    def test_fact_joins_to_dim_issuer(self, enriched_bond):
        dim_issuer = build_dim_issuer(enriched_bond)
        dim_rating = build_dim_credit_rating(enriched_bond)
        fact = build_fact_debt_instrument(enriched_bond, dim_issuer, dim_rating)
        assert fact.issuer_key == dim_issuer.issuer_key
        assert fact.rating_key == dim_rating.rating_key

    def test_fact_instrument_key_deterministic(self, enriched_bond):
        dim_issuer = build_dim_issuer(enriched_bond)
        dim_rating = build_dim_credit_rating(enriched_bond)
        f1 = build_fact_debt_instrument(enriched_bond, dim_issuer, dim_rating)
        f2 = build_fact_debt_instrument(enriched_bond, dim_issuer, dim_rating)
        assert f1.instrument_key == f2.instrument_key

    def test_fact_preserves_price_to_par(self, enriched_bond):
        dim_issuer = build_dim_issuer(enriched_bond)
        dim_rating = build_dim_credit_rating(enriched_bond)
        fact = build_fact_debt_instrument(enriched_bond, dim_issuer, dim_rating)
        assert fact.price_to_par is not None
        assert fact.price_to_par == pytest.approx(enriched_bond.price_to_par, abs=0.0001)


# ---------------------------------------------------------------------------
# SEMANTIC LAYER TESTS
# ---------------------------------------------------------------------------

class TestSemanticLayer:
    def test_empty_facts_returns_zero_metrics(self):
        metrics = compute_semantic_metrics([], {})
        assert metrics.total_instruments == 0
        assert metrics.total_face_value_usd == 0.0

    def test_total_instruments(self, warehouse):
        assert warehouse.metrics.total_instruments == len(warehouse.facts)

    def test_investment_grade_count_correct(self, warehouse):
        ig_count = warehouse.metrics.investment_grade_count
        hy_count = warehouse.metrics.high_yield_count
        un_count = warehouse.metrics.unrated_count
        assert ig_count + hy_count + un_count == warehouse.metrics.total_instruments

    def test_investment_grade_pct_consistent(self, warehouse):
        m = warehouse.metrics
        expected_pct = round(m.investment_grade_count / m.total_instruments * 100, 2)
        assert m.investment_grade_pct == pytest.approx(expected_pct, abs=0.01)

    def test_avg_coupon_is_none_if_no_coupons(self):
        # All records have None coupon
        raw = [RawDebtRecord(
            f"L{i}", f"Loan {i}", "loan", f"I{i}", f"Issuer {i}", "GB", "finance",
            None, "2028-01-01", 1000.0, 990.0, "BB", 5.0, 200, "2026-01-01T00:00:00Z",
        ) for i in range(3)]
        result = build_debt_warehouse(raw)
        assert result.metrics.avg_coupon_rate_pct is None

    def test_below_par_count(self, warehouse):
        below = sum(1 for f in warehouse.facts if f.price_to_par is not None and f.price_to_par < 1.0)
        assert warehouse.metrics.below_par_count == below

    def test_above_par_count(self, warehouse):
        above = sum(1 for f in warehouse.facts if f.price_to_par is not None and f.price_to_par > 1.0)
        assert warehouse.metrics.above_par_count == above


# ---------------------------------------------------------------------------
# DATA QUALITY CONTRACT TESTS
# ---------------------------------------------------------------------------

class TestDataQualityContracts:
    def test_all_tests_pass_on_clean_data(self, warehouse):
        assert warehouse.quality_report.all_pass, \
            f"Failed tests: {[(t.test_name, t.column, t.message) for t in warehouse.quality_report.failures()]}"

    def test_failure_count_zero_on_clean_data(self, warehouse):
        assert warehouse.quality_report.failure_count == 0

    def test_not_null_detects_null_instrument_id(self):
        raw = [RawDebtRecord(
            None, "Bond", "bond", "I1", "Issuer", "GB", "finance",
            5.0, "2030-01-01", 1000.0, 1000.0, "BBB", 5.0, 100, "2026-01-01T00:00:00Z",
        )]
        # Stage will preserve None instrument_id (None.strip() would fail, so we test via raw)
        # Test the contract function directly with pre-built staged list
        from debt_warehouse import _test_not_null, LayerName
        staged_dummy = [type('obj', (object,), {'instrument_id': None, 'issuer_id': 'X', '_row_hash': 'abc'})()]
        result = _test_not_null(staged_dummy, lambda r: r.instrument_id, "instrument_id", LayerName.STAGING)
        assert result.result == TestResult.FAIL
        assert result.failures == 1

    def test_unique_detects_duplicates(self):
        from debt_warehouse import _test_unique, LayerName
        rows = [
            type('obj', (object,), {'instrument_id': 'X'})(),
            type('obj', (object,), {'instrument_id': 'X'})(),
        ]
        result = _test_unique(rows, lambda r: r.instrument_id, "instrument_id", LayerName.STAGING)
        assert result.result == TestResult.FAIL
        assert result.failures == 1

    def test_referential_integrity_detects_orphan_fk(self):
        from debt_warehouse import _test_referential_integrity
        # Build a fact with an issuer_key not in dim
        fact = type('f', (object,), {'issuer_key': 'deadbeef', 'rating_key': 'abc'})()
        result = _test_referential_integrity([fact], {'other_key'}, lambda f: f.issuer_key, "issuer_key")
        assert result.result == TestResult.FAIL
        assert result.failures == 1

    def test_quality_report_all_pass_property(self):
        from debt_warehouse import QualityTestResult, DataQualityReport, TestResult, LayerName
        report = DataQualityReport(tests=[
            QualityTestResult("not_null", LayerName.STAGING, "col", TestResult.PASS, 0, "OK"),
            QualityTestResult("unique", LayerName.MART, "col", TestResult.PASS, 0, "OK"),
        ])
        assert report.all_pass is True
        assert report.failure_count == 0

    def test_quality_report_fails_correctly(self):
        from debt_warehouse import QualityTestResult, DataQualityReport, TestResult, LayerName
        report = DataQualityReport(tests=[
            QualityTestResult("not_null", LayerName.STAGING, "col", TestResult.FAIL, 2, "2 nulls"),
            QualityTestResult("unique", LayerName.MART, "col", TestResult.PASS, 0, "OK"),
        ])
        assert report.all_pass is False
        assert report.failure_count == 1
        assert len(report.failures()) == 1


# ---------------------------------------------------------------------------
# FULL PIPELINE TESTS
# ---------------------------------------------------------------------------

class TestFullPipeline:
    def test_pipeline_returns_correct_staged_count(self, warehouse, sample_records):
        assert len(warehouse.staged) == len(sample_records)

    def test_pipeline_returns_correct_enriched_count(self, warehouse, sample_records):
        assert len(warehouse.enriched) == len(sample_records)

    def test_pipeline_returns_correct_fact_count(self, warehouse, sample_records):
        assert len(warehouse.facts) == len(sample_records)

    def test_dim_issuers_deduplicated(self, warehouse, sample_records):
        # All 8 records have unique issuers in sample data
        assert len(warehouse.dim_issuers) <= len(sample_records)

    def test_dim_ratings_deduplicated(self, warehouse):
        # Should be fewer dim rows than facts (multiple instruments share ratings)
        assert len(warehouse.dim_ratings) <= len(warehouse.facts)

    def test_all_fact_issuer_keys_in_dim(self, warehouse):
        issuer_keys = set(warehouse.dim_issuers.keys())
        for fact in warehouse.facts:
            assert fact.issuer_key in issuer_keys

    def test_all_fact_rating_keys_in_dim(self, warehouse):
        rating_keys = set(warehouse.dim_ratings.keys())
        for fact in warehouse.facts:
            assert fact.rating_key in rating_keys

    def test_sample_data_has_investment_grade_instruments(self, warehouse):
        assert warehouse.metrics.investment_grade_count > 0

    def test_sample_data_has_high_yield_instruments(self, warehouse):
        assert warehouse.metrics.high_yield_count > 0

    def test_sample_data_has_below_par_instruments(self, warehouse):
        assert warehouse.metrics.below_par_count > 0

    def test_empty_pipeline(self):
        result = build_debt_warehouse([])
        assert result.metrics.total_instruments == 0
        assert result.quality_report.all_pass
