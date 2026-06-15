"""
End-to-end regression tests for integrity check behavior when reference datasets
are missing or incorrectly named.

These tests verify that missing reference datasets are handled gracefully via
fault isolation: the errored check is recorded in check_errors, other checks
continue to execute, and the summary correctly reflects the errored state.
"""

import pytest
from pyspark.sql import SparkSession

from sparkdq.checks import ForeignKeyCheckConfig, NullCheckConfig, RowCountMinCheckConfig
from sparkdq.core import Severity
from sparkdq.core.check_results import CheckExecutionError
from sparkdq.engine import BatchDQEngine
from sparkdq.management import CheckSet


@pytest.fixture
def main_df(spark: SparkSession):
    return spark.createDataFrame(
        [(1, "A"), (2, "B"), (3, "C")],
        ["id", "category"],
    )


@pytest.fixture
def ref_df(spark: SparkSession):
    return spark.createDataFrame(
        [("A", "test"), ("B", "test")],
        ["category", "label"],
    )


def test_missing_reference_dataset_is_recorded_as_error(main_df) -> None:
    """
    Verify that an FK check with no reference_datasets provided records an error
    instead of aborting the entire run.
    """
    # Arrange
    check_set = CheckSet()
    check_set.add_check(
        ForeignKeyCheckConfig(
            check_id="fk-cat",
            column="category",
            reference_dataset="categories",
            reference_column="category",
        )
    )

    engine = BatchDQEngine(check_set)

    # Act: intentionally omit reference_datasets
    result = engine.run_batch(main_df, reference_datasets={})

    # Assert
    assert len(result.check_errors) == 1
    err = result.check_errors[0]
    assert err.check_id == "fk-cat"
    assert "MissingReferenceDatasetError" in err.error


def test_missing_reference_does_not_abort_other_checks(main_df, ref_df) -> None:
    """
    Verify that an FK check error does not prevent other checks from executing.
    """
    # Arrange
    check_set = CheckSet()
    # Null check that should succeed
    check_set.add_check(NullCheckConfig(check_id="null-cat", columns=["category"]))
    # FK check that will error (missing reference)
    check_set.add_check(
        ForeignKeyCheckConfig(
            check_id="fk-cat",
            column="category",
            reference_dataset="nonexistent",
            reference_column="category",
        )
    )
    # Row count check that should succeed
    check_set.add_check(RowCountMinCheckConfig(check_id="min-rows", min_count=1))

    engine = BatchDQEngine(check_set)

    # Act
    result = engine.run_batch(main_df, reference_datasets={})

    # Assert: FK check errored, but other checks still ran
    assert len(result.check_errors) == 1
    assert result.check_errors[0].check_id == "fk-cat"

    # Aggregate results should contain the row count check result
    agg_ids = {r.check_id for r in result.aggregate_results}
    assert "min-rows" in agg_ids

    # Row check should have run — null-cat column exists
    assert "null-cat" in result.df.columns


def test_summary_reflects_errored_checks(main_df) -> None:
    """
    Verify that summary().errored_checks correctly counts checks that raised exceptions.
    """
    # Arrange
    check_set = CheckSet()
    check_set.add_check(
        ForeignKeyCheckConfig(
            check_id="fk-missing",
            column="category",
            reference_dataset="does_not_exist",
            reference_column="category",
        )
    )

    engine = BatchDQEngine(check_set)

    # Act
    result = engine.run_batch(main_df, reference_datasets={})
    summary = result.summary()

    # Assert
    assert summary.errored_checks == 1
    assert len(summary.check_outcomes) >= 1

    errored_outcomes = [o for o in summary.check_outcomes if o["status"] == "errored"]
    assert len(errored_outcomes) == 1
    assert errored_outcomes[0]["check-id"] == "fk-missing"


def test_valid_reference_dataset_works(main_df, ref_df) -> None:
    """
    Verify that providing the correct reference dataset allows the FK check to execute
    without errors.
    """
    # Arrange
    check_set = CheckSet()
    check_set.add_check(
        ForeignKeyCheckConfig(
            check_id="fk-cat",
            column="category",
            reference_dataset="categories",
            reference_column="category",
        )
    )

    engine = BatchDQEngine(check_set)
    reference_datasets = {"categories": ref_df}

    # Act
    result = engine.run_batch(main_df, reference_datasets)

    # Assert: no errors, FK check found "C" as missing
    assert len(result.check_errors) == 0

    agg = next(r for r in result.aggregate_results if r.check_id == "fk-cat")
    assert agg.passed is False
    assert agg.metrics["missing_foreign_keys"] == 1


def test_wrong_reference_dataset_name_is_recorded(main_df, ref_df) -> None:
    """
    Verify that providing reference datasets with wrong names is recorded as an error.
    """
    # Arrange
    check_set = CheckSet()
    check_set.add_check(
        ForeignKeyCheckConfig(
            check_id="fk-wrong-name",
            column="category",
            reference_dataset="expected_name",
            reference_column="category",
        )
    )

    engine = BatchDQEngine(check_set)
    # Provide reference under a different name than expected
    reference_datasets = {"wrong_name": ref_df}

    # Act
    result = engine.run_batch(main_df, reference_datasets)

    # Assert
    assert len(result.check_errors) == 1
    err = result.check_errors[0]
    assert err.check_id == "fk-wrong-name"
    assert "MissingReferenceDatasetError" in err.error
