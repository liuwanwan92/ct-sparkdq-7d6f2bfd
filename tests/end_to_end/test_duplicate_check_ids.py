"""
End-to-end regression tests for duplicate check_id detection.

These tests verify that the framework correctly detects and rejects duplicate
check_id values at every registration point (CheckSet.add_check,
add_checks_from_dicts, and BatchCheckRunner.run), preventing silent result
overwrites that would corrupt data quality validation outcomes.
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
from sparkdq.engine.batch.check_runner import BatchCheckRunner
from sparkdq.exceptions import DuplicateCheckIdError
from sparkdq.management import CheckSet


@pytest.fixture
def sample_df(spark: SparkSession):
    return spark.createDataFrame(
        [Row(id=1, name="Alice"), Row(id=2, name=None), Row(id=3, name="Bob")]
    )


def test_duplicate_row_check_id_via_python_api_raises() -> None:
    """
    Verify that adding two row checks with the same check_id via the Python API raises.
    """
    # Arrange
    check_set = CheckSet()
    check_set.add_check(NullCheckConfig(check_id="dup-id", columns=["name"]))

    # Act & Assert
    with pytest.raises(DuplicateCheckIdError, match="dup-id"):
        check_set.add_check(NotNullCheckConfig(check_id="dup-id", columns=["name"]))


def test_duplicate_row_check_id_via_dicts_raises() -> None:
    """
    Verify that adding checks with duplicate IDs via add_checks_from_dicts raises.
    """
    # Arrange
    check_set = CheckSet()
    check_set.add_checks_from_dicts(
        [{"check": "null-check", "check-id": "first-id", "columns": ["name"]}]
    )

    # Act & Assert
    with pytest.raises(DuplicateCheckIdError, match="first-id"):
        check_set.add_checks_from_dicts(
            [{"check": "null-check", "check-id": "first-id", "columns": ["id"]}]
        )


def test_duplicate_aggregate_check_id_raises() -> None:
    """
    Verify that adding two aggregate checks with the same check_id raises.
    """
    # Arrange
    check_set = CheckSet()
    check_set.add_check(RowCountMinCheckConfig(check_id="dup-agg", min_count=1))

    # Act & Assert
    with pytest.raises(DuplicateCheckIdError, match="dup-agg"):
        check_set.add_check(RowCountMinCheckConfig(check_id="dup-agg", min_count=5))


def test_duplicate_across_row_and_aggregate_raises() -> None:
    """
    Verify that a row check and aggregate check sharing the same check_id raises.
    """
    # Arrange
    check_set = CheckSet()
    check_set.add_check(NullCheckConfig(check_id="shared-id", columns=["name"]))

    # Act & Assert
    with pytest.raises(DuplicateCheckIdError, match="shared-id"):
        check_set.add_check(RowCountMinCheckConfig(check_id="shared-id", min_count=1))


def test_duplicate_in_single_dict_batch_raises() -> None:
    """
    Verify that two dicts with the same check-id in a single add_checks_from_dicts call raises.
    """
    # Arrange
    check_set = CheckSet()

    # Act & Assert
    with pytest.raises(DuplicateCheckIdError, match="same-id"):
        check_set.add_checks_from_dicts(
            [
                {"check": "null-check", "check-id": "same-id", "columns": ["name"]},
                {"check": "null-check", "check-id": "same-id", "columns": ["id"]},
            ]
        )


def test_duplicate_in_mixed_python_and_dict_raises() -> None:
    """
    Verify that a check added via Python API conflicts with a dict check having the same ID.
    """
    # Arrange
    check_set = CheckSet()
    check_set.add_check(NullCheckConfig(check_id="mix-id", columns=["name"]))

    # Act & Assert
    with pytest.raises(DuplicateCheckIdError, match="mix-id"):
        check_set.add_checks_from_dicts(
            [{"check": "null-check", "check-id": "mix-id", "columns": ["id"]}]
        )


def test_runner_duplicate_id_guard(spark: SparkSession) -> None:
    """
    Verify that BatchCheckRunner.run() raises DuplicateCheckIdError when given
    checks with duplicate IDs, even if CheckSet validation was bypassed.
    """
    # Arrange
    from sparkdq.checks.row_level.null_checks.null_check import NullCheck

    check1 = NullCheck(check_id="dup", columns=["name"])
    check2 = NullCheck(check_id="dup", columns=["id"])
    df = spark.createDataFrame([Row(id=1, name="A")])

    runner = BatchCheckRunner([Severity.CRITICAL])

    # Act & Assert
    with pytest.raises(DuplicateCheckIdError, match="dup"):
        runner.run(df, [check1, check2])


def test_different_check_ids_coexist(sample_df) -> None:
    """
    Sanity check: checks with different IDs should register and execute without error.
    """
    # Arrange
    check_set = (
        CheckSet()
        .add_check(NullCheckConfig(check_id="null-name", columns=["name"]))
        .add_check(NotNullCheckConfig(check_id="notnull-id", columns=["id"]))
        .add_check(RowCountMinCheckConfig(check_id="count-min", min_count=1))
    )

    engine = BatchDQEngine(check_set)

    # Act
    result = engine.run_batch(sample_df)

    # Assert
    summary = result.summary()
    assert summary.total_records == 3
    assert len(result.check_errors) == 0
