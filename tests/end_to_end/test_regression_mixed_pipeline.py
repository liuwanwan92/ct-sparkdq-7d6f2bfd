"""
End-to-end regression tests for mixing declarative configs with the Python API.

The unit suites in this change pin individual layers (CheckSet de-dup, registry collisions,
factory build). This module exercises the *whole* pipeline — config → CheckSet → engine →
runner → summary — and pins the behaviors that can make a run "look successful" while the data
quality judgement is actually distorted:

* row-level and aggregate-level checks running together without short-circuiting,
* the summary masking a failing **warning-level aggregate**,
* a duplicate ``check_id`` silently overwriting an earlier row check, and
* a missing reference table surfacing as an error rather than a silent pass.

It also pins that the declarative (dict) path and the Python-API path produce identical results.

These are characterization tests: they assert what the engine does *today*. If a future change to
the engine or plugin layer alters any of these behaviors, the relevant test turns red — which is
the point.

NOTE: requires PySpark + a JDK. The duplicate-id overwrite assertions in
``test_duplicate_check_id_row_overwrite`` depend on Spark ``withColumn`` replace semantics.
"""

import pytest
from pyspark.sql import Row, SparkSession

from sparkdq.checks import (
    ColumnsAreCompleteCheckConfig,
    ForeignKeyCheckConfig,
    NullCheckConfig,
)
from sparkdq.core import Severity
from sparkdq.engine import BatchDQEngine, BatchValidationResult
from sparkdq.exceptions import MissingReferenceDatasetError
from sparkdq.management import CheckSet


def _error_check_ids(df) -> set[str]:
    """Diagnostic: collect the distinct check-ids present in the ``_dq_errors`` arrays."""
    found: set[str] = set()
    for row in df.select("_dq_errors").collect():
        for error in row["_dq_errors"] or []:
            found.add(error["check-id"])
    return found


def test_row_and_aggregate_run_together_no_short_circuit(spark: SparkSession) -> None:
    """
    A warning row check and a critical aggregate check both run in one batch.

    Pins that: (a) both checks are evaluated (no short-circuit — the row check still records its
    verdict even though the aggregate fails), and (b) a failing *critical* aggregate flips every
    row to failed.
    """
    df = spark.createDataFrame(
        [Row(id=1, name="Alice"), Row(id=2, name=None), Row(id=3, name="Bob")]
    )
    check_set = CheckSet()
    check_set.add_checks_from_dicts(
        [
            {"check-id": "name-null", "check": "null-check", "columns": ["name"], "severity": "warning"},
            {
                "check-id": "name-complete",
                "check": "columns-are-complete-check",
                "columns": ["name"],
                "severity": "critical",
            },
        ]
    )

    result: BatchValidationResult = BatchDQEngine(check_set).run_batch(df)

    aggregate = next(r for r in result.aggregate_results if r.check_id == "name-complete")
    assert aggregate.passed is False

    summary = result.summary()
    assert summary.total_records == 3
    assert summary.passed_records == 0  # critical aggregate marks all rows as failed
    assert summary.failed_records == 3

    # Both the row-level and aggregate checks contributed errors -> neither was skipped.
    error_ids = _error_check_ids(result.df)
    assert "name-null" in error_ids
    assert "name-complete" in error_ids


def test_summary_masks_failing_warning_aggregate(spark: SparkSession) -> None:
    """
    A failing **warning-level** aggregate is invisible in the row-oriented summary.

    This is the core "result success but DQ judgement distorted" case: the aggregate failed, yet
    ``summary.all_passed`` / ``pass_rate`` report a clean run because the summary only counts rows
    and never inspects ``aggregate_results``. Callers MUST inspect ``aggregate_results`` separately.
    """
    df = spark.createDataFrame([Row(id=1, name="Alice"), Row(id=2, name=None)])
    check_set = CheckSet()
    check_set.add_checks_from_dicts(
        [
            {
                "check-id": "name-complete",
                "check": "columns-are-complete-check",
                "columns": ["name"],
                "severity": "warning",
            }
        ]
    )

    result = BatchDQEngine(check_set).run_batch(df)

    aggregate = result.aggregate_results[0]
    assert aggregate.check_id == "name-complete"
    assert aggregate.passed is False  # ground truth: the aggregate FAILED

    summary = result.summary()
    # ... but the summary says everything is fine:
    assert summary.failed_records == 0
    assert summary.pass_rate == 1.0
    assert summary.all_passed is True
    # (The only breadcrumb is summary.warning_records, since the warning aggregate error is
    #  concatenated onto every row; all_passed/pass_rate still report a clean run.)


def test_duplicate_check_id_row_overwrite(spark: SparkSession) -> None:
    """
    Two row checks sharing a ``check_id`` collapse: the second overwrites the first.

    Characterization of the silent-shadowing failure mode. Both checks are kept by the CheckSet,
    but the engine writes each row check's verdict to a column named after its ``check_id`` — so
    the second ``withColumn("dup", ...)`` overwrites the first. The net effect: only the second
    check's logic drives failures, and the first check is silenced.

    Data is arranged so the first check (``name`` is null) and the second (``score`` is null)
    each catch a different row; we prove the first is silenced because the row it alone would flag
    still passes.
    """
    df = spark.createDataFrame(
        [
            Row(id=1, name=None, score=1.0),  # only check A (name null) would catch this
            Row(id=2, name="x", score=None),  # only check B (score null) would catch this
            Row(id=3, name="y", score=2.0),  # clean
        ]
    )
    check_set = CheckSet()
    check_set.add_checks_from_dicts(
        [
            {"check-id": "dup", "check": "null-check", "columns": ["name"], "severity": "critical"},
            {"check-id": "dup", "check": "null-check", "columns": ["score"], "severity": "critical"},
        ]
    )
    assert len(check_set.get_all()) == 2  # no de-dup at the CheckSet layer

    result = BatchDQEngine(check_set).run_batch(df)

    # The second check's result column overwrote the first -> a single "dup" column survives.
    assert result.df.columns.count("dup") == 1

    # Only the second check's logic (score is null) drives failures; check A is silenced.
    failed_ids = {row["id"] for row in result.fail_df().collect()}
    assert failed_ids == {2}
    assert 1 not in failed_ids  # row 1 (name is null) escapes, even though check A was declared


def test_declarative_and_python_api_parity(spark: SparkSession) -> None:
    """The same checks built declaratively vs. via the Python API produce identical results."""
    df = spark.createDataFrame(
        [Row(id=1, name="Alice"), Row(id=2, name=None), Row(id=3, name="Bob")]
    )

    declarative = CheckSet()
    declarative.add_checks_from_dicts(
        [
            {"check-id": "name-null", "check": "null-check", "columns": ["name"], "severity": "warning"},
            {
                "check-id": "name-complete",
                "check": "columns-are-complete-check",
                "columns": ["name"],
                "severity": "critical",
            },
        ]
    )

    programmatic = CheckSet()
    programmatic.add_check(
        NullCheckConfig(check_id="name-null", columns=["name"], severity=Severity.WARNING)
    )
    programmatic.add_check(
        ColumnsAreCompleteCheckConfig(
            check_id="name-complete", columns=["name"], severity=Severity.CRITICAL
        )
    )

    result_decl = BatchDQEngine(declarative).run_batch(df)
    result_api = BatchDQEngine(programmatic).run_batch(df)

    s_decl, s_api = result_decl.summary(), result_api.summary()
    assert (
        s_decl.total_records,
        s_decl.passed_records,
        s_decl.failed_records,
        s_decl.pass_rate,
    ) == (
        s_api.total_records,
        s_api.passed_records,
        s_api.failed_records,
        s_api.pass_rate,
    )

    decl_passed = {r.check_id: r.passed for r in result_decl.aggregate_results}
    api_passed = {r.check_id: r.passed for r in result_api.aggregate_results}
    assert decl_passed == api_passed


def test_foreign_key_missing_reference_raises_e2e(spark: SparkSession) -> None:
    """
    Running an integrity check without injecting its reference table raises end-to-end.

    Pins that a missing reference dataset is a loud failure (``MissingReferenceDatasetError``) when
    driven through the engine, not a silent pass. The existing mixin unit test covers the helper in
    isolation; this covers the full ``run_batch`` path.
    """
    df = spark.createDataFrame([Row(id=1, category="A"), Row(id=2, category="B")])
    check_set = CheckSet().add_check(
        ForeignKeyCheckConfig(
            check_id="cat_fk",
            column="category",
            reference_dataset="categories",
            reference_column="category",
        )
    )
    engine = BatchDQEngine(check_set)

    with pytest.raises(MissingReferenceDatasetError):
        engine.run_batch(df)  # no reference_datasets provided
