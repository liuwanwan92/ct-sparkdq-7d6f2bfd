"""
End-to-end regression tests for mixed row-level and aggregate-level check execution.

These tests verify that row-level and aggregate-level checks execute correctly when
combined in the same CheckSet, that severity interactions work as expected, and that
the summary includes per-check outcome details.
"""

import pytest
from pyspark.sql import Row, SparkSession

from sparkdq.checks import (
    NotNullCheckConfig,
    NullCheckConfig,
    RowCountMinCheckConfig,
    SchemaCheckConfig,
)
from sparkdq.core import Severity
from sparkdq.engine import BatchDQEngine
from sparkdq.management import CheckSet


@pytest.fixture
def sample_df(spark: SparkSession):
    return spark.createDataFrame(
        [
            Row(id=1, name="Alice", value=10),
            Row(id=2, name=None, value=20),
            Row(id=3, name="Bob", value=30),
        ]
    )


def test_row_and_aggregate_checks_run_together(sample_df) -> None:
    """
    Verify that a row-level null check and an aggregate row-count check both produce
    correct results when executed in the same batch.
    """
    # Arrange
    check_set = CheckSet()
    check_set.add_check(NullCheckConfig(check_id="null-name", columns=["name"]))
    check_set.add_check(RowCountMinCheckConfig(check_id="min-rows", min_count=3))

    engine = BatchDQEngine(check_set)

    # Act
    result = engine.run_batch(sample_df)

    # Assert: row check catches null name, aggregate check passes (3 >= 3)
    summary = result.summary()
    assert summary.total_records == 3
    assert summary.failed_records == 1  # row with null name

    # Assert aggregate result
    agg = next(r for r in result.aggregate_results if r.check_id == "min-rows")
    assert agg.passed is True


def test_multiple_row_checks_multiple_aggregates(sample_df) -> None:
    """
    Verify that multiple row checks and multiple aggregate checks all execute
    and produce complete results.
    """
    # Arrange
    check_set = CheckSet()
    check_set.add_check(NullCheckConfig(check_id="null-name", columns=["name"]))
    check_set.add_check(NotNullCheckConfig(check_id="notnull-id", columns=["id"]))
    check_set.add_check(NullCheckConfig(check_id="null-value", columns=["value"]))
    check_set.add_check(RowCountMinCheckConfig(check_id="min-rows", min_count=1))
    check_set.add_check(
        SchemaCheckConfig(
            check_id="schema-ok",
            expected_schema={"id": "bigint", "name": "string", "value": "bigint"},
            strict=True,
        )
    )

    engine = BatchDQEngine(check_set)

    # Act
    result = engine.run_batch(sample_df)

    # Assert: 5 total checks, no errors
    summary = result.summary()
    assert summary.total_records == 3
    assert len(result.check_errors) == 0
    # Aggregate results should have 2 entries
    assert len(result.aggregate_results) == 2


def test_row_and_aggregate_with_mixed_severities(sample_df) -> None:
    """
    Verify that warning row checks and critical aggregate checks produce correct
    summary behavior: warnings don't fail rows, but critical aggregate failures do.
    """
    # Arrange
    check_set = CheckSet()
    # Warning row check — null name should be flagged as warning, not failure
    check_set.add_check(
        NullCheckConfig(check_id="warn-null", columns=["name"], severity=Severity.WARNING)
    )
    # Critical aggregate check that passes
    check_set.add_check(RowCountMinCheckConfig(check_id="min-rows", min_count=1))

    engine = BatchDQEngine(check_set)

    # Act
    result = engine.run_batch(sample_df)

    # Assert: all rows pass (warning doesn't fail), 1 warning row
    summary = result.summary()
    assert summary.passed_records == 3
    assert summary.failed_records == 0
    assert summary.warning_records >= 1  # row with null name has warning


def test_aggregate_failure_marks_all_rows_failed(sample_df) -> None:
    """
    Verify that a critical aggregate check failure marks ALL rows as failed,
    even rows that passed all row-level checks.
    """
    # Arrange
    check_set = CheckSet()
    # This aggregate check will fail (requires 100 rows, we have 3)
    check_set.add_check(RowCountMinCheckConfig(check_id="need-100", min_count=100))

    engine = BatchDQEngine(check_set)

    # Act
    result = engine.run_batch(sample_df)

    # Assert: all rows marked as failed due to critical aggregate failure
    summary = result.summary()
    assert summary.failed_records == 3
    assert summary.passed_records == 0

    agg = next(r for r in result.aggregate_results if r.check_id == "need-100")
    assert agg.passed is False


def test_warning_aggregate_does_not_fail_rows(sample_df) -> None:
    """
    Verify that a warning-severity aggregate check failure does NOT mark rows as
    failed, but is visible in _dq_errors.
    """
    # Arrange
    check_set = CheckSet()
    # Warning aggregate check that will fail
    check_set.add_check(
        RowCountMinCheckConfig(
            check_id="warn-count", min_count=100, severity=Severity.WARNING
        )
    )

    engine = BatchDQEngine(check_set)

    # Act
    result = engine.run_batch(sample_df)

    # Assert: all rows pass (warning aggregate doesn't fail rows)
    summary = result.summary()
    assert summary.passed_records == 3
    assert summary.failed_records == 0

    # The aggregate result should still show failure
    agg = next(r for r in result.aggregate_results if r.check_id == "warn-count")
    assert agg.passed is False


def test_summary_includes_per_check_outcomes(sample_df) -> None:
    """
    Verify that summary().check_outcomes lists each check with its status.
    """
    # Arrange
    check_set = CheckSet()
    check_set.add_check(NullCheckConfig(check_id="null-name", columns=["name"]))
    check_set.add_check(RowCountMinCheckConfig(check_id="min-rows", min_count=1))
    check_set.add_check(RowCountMinCheckConfig(check_id="fail-count", min_count=100))

    engine = BatchDQEngine(check_set)

    # Act
    result = engine.run_batch(sample_df)
    summary = result.summary()

    # Assert: check_outcomes has entries for all checks
    assert summary.total_checks >= 2  # at least the aggregate checks

    outcome_ids = {o["check-id"] for o in summary.check_outcomes}
    assert "min-rows" in outcome_ids
    assert "fail-count" in outcome_ids

    # min-rows should pass, fail-count should fail
    min_rows_outcome = next(o for o in summary.check_outcomes if o["check-id"] == "min-rows")
    assert min_rows_outcome["status"] == "passed"

    fail_count_outcome = next(o for o in summary.check_outcomes if o["check-id"] == "fail-count")
    assert fail_count_outcome["status"] == "failed"
