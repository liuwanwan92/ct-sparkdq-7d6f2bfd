"""
End-to-end regression tests for custom plugin registration and name collision handling.

These tests verify that the CheckConfigRegistry correctly prevents duplicate check
type name registration, and that custom checks integrate seamlessly with built-in
checks through the complete validation pipeline.
"""

from typing import ClassVar, Type

import pytest
from pyspark.sql import DataFrame, SparkSession

from sparkdq.core.base_check import BaseRowCheck
from sparkdq.core.base_config import BaseRowCheckConfig
from sparkdq.core.check_results import AggregateEvaluationResult
from sparkdq.core.severity import Severity
from sparkdq.engine import BatchDQEngine
from sparkdq.management import CheckSet
from sparkdq.plugin.check_config_registry import CheckConfigRegistry


# --- Custom check definitions for testing ---


class AlwaysPassCheck(BaseRowCheck):
    """A trivial row-level check that always passes (adds a False column = no error)."""

    def __init__(self, check_id: str, columns: list[str], severity: Severity = Severity.CRITICAL):
        super().__init__(check_id=check_id, severity=severity)
        self.columns = columns

    def validate(self, df: DataFrame) -> DataFrame:
        from pyspark.sql import functions as F

        return df.withColumn(self.check_id, F.lit(False))


class AlwaysPassCheckConfig(BaseRowCheckConfig):
    check_class: ClassVar[Type[BaseRowCheck]] = AlwaysPassCheck
    columns: list[str]


def setup_module() -> None:
    """Clean up any leftover test registrations from prior runs."""
    for name in ["custom-pass-check", "custom-dup-check"]:
        if name in CheckConfigRegistry._registry:
            del CheckConfigRegistry._registry[name]


def teardown_module() -> None:
    """Clean up test registrations after this module."""
    for name in ["custom-pass-check", "custom-dup-check"]:
        if name in CheckConfigRegistry._registry:
            del CheckConfigRegistry._registry[name]


def test_registering_custom_check_with_builtin_name_raises() -> None:
    """
    Verify that registering a custom config under an existing built-in name raises ValueError.
    """
    # Arrange: Ensure built-in checks are loaded
    from sparkdq.plugin.check_config_registry import load_config_module

    load_config_module("sparkdq.checks")

    # Act & Assert
    with pytest.raises(ValueError, match="null-check"):
        CheckConfigRegistry.register("null-check", AlwaysPassCheckConfig)


def test_custom_check_with_unique_name_works(spark: SparkSession) -> None:
    """
    Verify that a custom check with a unique name can be registered and used end-to-end.
    """
    # Arrange
    if "custom-pass-check" not in CheckConfigRegistry._registry:
        CheckConfigRegistry.register("custom-pass-check", AlwaysPassCheckConfig)

    check_set = CheckSet()
    check_set.add_checks_from_dicts(
        [{"check": "custom-pass-check", "check-id": "cp1", "columns": ["name"]}]
    )

    df = spark.createDataFrame([(1, "Alice"), (2, "Bob")], ["id", "name"])
    engine = BatchDQEngine(check_set)

    # Act
    result = engine.run_batch(df)

    # Assert
    summary = result.summary()
    assert summary.passed_records == 2
    assert summary.failed_records == 0


def test_custom_check_via_dict_end_to_end(spark: SparkSession) -> None:
    """
    Verify that a custom check registered via the registry works through dict-based config.
    """
    # Arrange
    if "custom-pass-check" not in CheckConfigRegistry._registry:
        CheckConfigRegistry.register("custom-pass-check", AlwaysPassCheckConfig)

    config_dicts = [
        {"check": "custom-pass-check", "check-id": "custom-1", "columns": ["value"]},
        {"check": "null-check", "check-id": "null-1", "columns": ["value"]},
    ]

    check_set = CheckSet()
    check_set.add_checks_from_dicts(config_dicts)

    df = spark.createDataFrame([(1, None), (2, "hello")], ["id", "value"])
    engine = BatchDQEngine(check_set)

    # Act
    result = engine.run_batch(df)

    # Assert: null-check flags row 1 (null value), custom check passes all
    summary = result.summary()
    assert summary.total_records == 2
    assert summary.failed_records == 1  # row with null value fails null-check


def test_mixed_builtin_and_custom_checks_execute(spark: SparkSession) -> None:
    """
    Verify that built-in and custom checks in the same CheckSet all execute correctly.
    """
    # Arrange
    if "custom-pass-check" not in CheckConfigRegistry._registry:
        CheckConfigRegistry.register("custom-pass-check", AlwaysPassCheckConfig)

    check_set = CheckSet()
    # Add built-in check via Python API
    from sparkdq.checks import NullCheckConfig

    check_set.add_check(NullCheckConfig(check_id="builtin-null", columns=["name"]))
    # Add custom check via dict
    check_set.add_checks_from_dicts(
        [{"check": "custom-pass-check", "check-id": "custom-pass", "columns": ["name"]}]
    )

    df = spark.createDataFrame([(1, "A"), (2, None)], ["id", "name"])
    engine = BatchDQEngine(check_set)

    # Act
    result = engine.run_batch(df)

    # Assert: null-check catches the null, custom check passes all
    summary = result.summary()
    assert summary.total_records == 2
    assert summary.failed_records == 1
    assert len(result.check_errors) == 0


def test_registry_list_includes_custom_check() -> None:
    """
    Verify that after registration, list_registered() includes the custom check.
    """
    # Arrange
    if "custom-pass-check" not in CheckConfigRegistry._registry:
        CheckConfigRegistry.register("custom-pass-check", AlwaysPassCheckConfig)

    # Act
    registered = CheckConfigRegistry.list_registered()

    # Assert
    assert "custom-pass-check" in registered
    assert registered["custom-pass-check"] is AlwaysPassCheckConfig
