"""
End-to-end regression tests for partial check failure scenarios.

These tests verify that when individual checks raise exceptions during execution
(e.g., MissingColumnError), the remaining checks continue to execute and produce
valid results. Errors are accumulated in check_errors for diagnostic visibility,
and errored checks do not affect the _dq_passed column.
"""

import pytest
from pyspark.sql import Row, SparkSession

from sparkdq.checks import (
    NullCheckConfig,
    NumericBetweenCheckConfig,
    RowCountMinCheckConfig,
)
from sparkdq.core import Severity
from sparkdq.core.check_results import CheckExecutionError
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


def test_row_check_missing_column_does_not_abort_others(sample_df) -> None:
    """
    Verify that a row check referencing a missing column records an error,
    while other row checks still produce valid results.
    """
    # Arrange
    check_set = CheckSet()
    # Valid check
    check_set.add_check(NullCheckConfig(check_id="null-name", columns=["name"]))
    # Check referencing non-existent column → should error
    check_set.add_check(NullCheckConfig(check_id="null-missing", columns=["nonexistent_col"]))

    engine = BatchDQEngine(check_set)

    # Act
    result = engine.run_batch(sample_df)

    # Assert: one error recorded for the missing column check
    assert len(result.check_errors) == 1
    err = result.check_errors[0]
    assert err.check_id == "null-missing"
    assert "MissingColumnError" in err.error

    # The valid null check should still have run
    summary = result.summary()
    assert summary.total_records == 3


def test_aggregate_check_error_does_not_abort_row_checks(sample_df) -> None:
    """
    Verify that an aggregate check error does not prevent row checks from executing.
    """
    # Arrange
    check_set = CheckSet()
    # Valid row check
    check_set.add_check(NullCheckConfig(check_id="null-name", columns=["name"]))
    # Aggregate check referencing non-existent column → should error
    check_set.add_check(
        NumericBetweenCheckConfig(
            check_id="between-missing",
            columns=["nonexistent_col"],
            min_value=0,
            max_value=100,
        )
    )

    engine = BatchDQEngine(check_set)

    # Act
    result = engine.run_batch(sample_df)

    # Assert: error recorded for aggregate check
    agg_errors = [e for e in result.check_errors if e.check_id == "between-missing"]
    assert len(agg_errors) == 1

    # Row check should still have executed
    assert "null-name" in result.df.columns


def test_multiple_errors_accumulated(sample_df) -> None:
    """
    Verify that when two checks error, both are recorded in check_errors.
    """
    # Arrange
    check_set = CheckSet()
    # Two checks referencing non-existent columns
    check_set.add_check(NullCheckConfig(check_id="err-1", columns=["col_a"]))
    check_set.add_check(NullCheckConfig(check_id="err-2", columns=["col_b"]))
    # One valid check
    check_set.add_check(NullCheckConfig(check_id="null-name", columns=["name"]))

    engine = BatchDQEngine(check_set)

    # Act
    result = engine.run_batch(sample_df)

    # Assert: both errors recorded
    assert len(result.check_errors) == 2
    error_ids = {e.check_id for e in result.check_errors}
    assert "err-1" in error_ids
    assert "err-2" in error_ids


def test_errored_checks_do_not_affect_pass_column(sample_df) -> None:
    """
    Verify that errored checks do not influence the _dq_passed column.
    Only successfully executed checks should determine row pass/fail status.
    """
    # Arrange
    check_set = CheckSet()
    # This will error (missing column)
    check_set.add_check(NullCheckConfig(check_id="err-check", columns=["nonexistent"]))
    # This will pass (no nulls in id column)
    check_set.add_check(NullCheckConfig(check_id="null-id", columns=["id"]))

    engine = BatchDQEngine(check_set)

    # Act
    result = engine.run_batch(sample_df)

    # Assert: all rows pass because the only successful check (null-id) passes all rows
    summary = result.summary()
    assert summary.passed_records == 3
    assert summary.failed_records == 0
    assert len(result.check_errors) == 1


def test_successful_checks_still_reflected_in_summary(sample_df) -> None:
    """
    Verify that after partial failure, passing checks still contribute to
    summary().check_outcomes.
    """
    # Arrange
    check_set = CheckSet()
    # This will error
    check_set.add_check(NullCheckConfig(check_id="err-agg", columns=["nonexistent"]))
    # Valid aggregate check
    check_set.add_check(RowCountMinCheckConfig(check_id="min-rows", min_count=1))

    engine = BatchDQEngine(check_set)

    # Act
    result = engine.run_batch(sample_df)
    summary = result.summary()

    # Assert: errored check is in outcomes
    errored = [o for o in summary.check_outcomes if o["status"] == "errored"]
    assert len(errored) == 1
    assert errored[0]["check-id"] == "err-agg"

    # Passed aggregate check is also in outcomes
    passed = [o for o in summary.check_outcomes if o["status"] == "passed"]
    assert any(o["check-id"] == "min-rows" for o in passed)


def test_all_checks_error_produces_empty_result(spark: SparkSession) -> None:
    """
    Verify that when all checks error, the result still has a valid DataFrame
    and all errors are recorded.
    """
    # Arrange
    df = spark.createDataFrame([(1, "A")], ["id", "name"])

    check_set = CheckSet()
    check_set.add_check(NullCheckConfig(check_id="err-1", columns=["missing_a"]))
    check_set.add_check(NullCheckConfig(check_id="err-2", columns=["missing_b"]))

    engine = BatchDQEngine(check_set)

    # Act
    result = engine.run_batch(df)

    # Assert: both errors recorded
    assert len(result.check_errors) == 2

    # All rows should pass (no successful checks to fail them)
    summary = result.summary()
    assert summary.passed_records == 1
    assert summary.errored_checks == 2


def test_error_objects_contain_check_metadata() -> None:
    """
    Verify that CheckExecutionError contains correct check, check_id, severity, and error fields.
    """
    # Arrange
    err = CheckExecutionError(
        check="NullCheck",
        check_id="test-id",
        severity="CRITICAL",
        error="MissingColumnError: Column 'x' not found. Available columns: ['id', 'name']",
    )

    # Assert
    assert err.check == "NullCheck"
    assert err.check_id == "test-id"
    assert err.severity == "CRITICAL"
    assert "MissingColumnError" in err.error

    # Verify to_dict
    d = err.to_dict()
    assert d["check"] == "NullCheck"
    assert d["check_id"] == "test-id"
    assert d["severity"] == "CRITICAL"
    assert "error" in d
