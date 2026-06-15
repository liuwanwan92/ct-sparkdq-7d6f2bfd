from typing import Any, List, Optional, Sequence, Tuple

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

from sparkdq.core.base_check import (
    BaseAggregateCheck,
    BaseCheck,
    BaseRowCheck,
    IntegrityCheckMixin,
    ReferenceDatasetDict,
)
from sparkdq.core.check_results import AggregateCheckResult, CheckExecutionError
from sparkdq.core.observable_check import ObservableAggregateCheck
from sparkdq.core.severity import Severity
from sparkdq.exceptions import DuplicateCheckIdError


class BatchCheckRunner:
    """
    Executes row-level and aggregate-level data quality checks on a Spark DataFrame.

    This class is designed for use in batch validation engines. It handles both the
    transformation of the input DataFrame with row-level error annotations, and the
    evaluation of aggregate-level checks that do not modify the DataFrame.

    Fault isolation is provided at the per-check level: if an individual check raises
    an exception, it is recorded as a ``CheckExecutionError`` and the remaining checks
    continue to execute. The errored check does not affect the ``_dq_passed`` column.

    Attributes:
        fail_levels (List[Severity]): The severities that are considered critical
            for determining whether a row should be marked as failed.
    """

    def __init__(self, fail_levels: List[Severity]):
        """
        Initializes the runner with severity levels that count as failures.

        Args:
            fail_levels (List[Severity]): List of severities that should be treated
                as failures when computing the _dq_passed column.
        """
        self.fail_levels = fail_levels

    def run(
        self,
        df: DataFrame,
        checks: List[BaseCheck],
        reference_datasets: Optional[ReferenceDatasetDict] = None,
    ) -> Tuple[DataFrame, List[AggregateCheckResult], List[CheckExecutionError]]:
        """
        Runs all provided checks against the input DataFrame.

        Individual checks that raise exceptions are recorded as ``CheckExecutionError``
        objects and do not abort the remaining checks. A duplicate check_id guard is
        enforced at the start of execution.

        Args:
            df (DataFrame): The Spark DataFrame to validate.
            checks (List[BaseCheck]): A list of BaseRowCheck or BaseAggregateCheck instances.
            reference_datasets (ReferenceDatasetDict, optional):
                A dictionary of named DataFrames used by integrity checks.
                Required for checks that compare values against external datasets
                (e.g., foreign key validation). Each key should match the
                `reference_dataset` name expected by the check.

        Returns:
            Tuple containing:
                - The annotated DataFrame.
                - List of aggregate check results.
                - List of check execution errors.

        Raises:
            DuplicateCheckIdError: If any two checks share the same check_id.
        """
        # Duplicate ID guard
        seen_ids: set[str] = set()
        for check in checks:
            if check.check_id in seen_ids:
                raise DuplicateCheckIdError(check.check_id)
            seen_ids.add(check.check_id)

        # Inject reference datasets into all compatible checks
        if reference_datasets is not None:
            for check in checks:
                if isinstance(check, IntegrityCheckMixin):
                    check.inject_reference_datasets(reference_datasets)

        # Split checks into row-level and aggregate-level
        row_checks = [c for c in checks if isinstance(c, BaseRowCheck)]
        agg_checks = [c for c in checks if isinstance(c, BaseAggregateCheck)]

        all_errors: List[CheckExecutionError] = []

        # Run row checks, collect error annotations and critical fail flags
        transformed_df, error_structs, fail_flags, row_errors = self._run_row_checks(df, row_checks)
        all_errors.extend(row_errors)

        # Compute _dq_passed column based on critical flags
        transformed_df = self._combine_failure_flags(transformed_df, fail_flags)

        # Combine all row-level error structs into _dq_errors array
        if error_structs:
            dq_errors_array = F.array(*error_structs)
            transformed_df = transformed_df.withColumn(
                "_dq_errors", F.filter(dq_errors_array, lambda x: x.isNotNull())
            )
        else:
            # No successful row checks — produce empty array
            from pyspark.sql.types import ArrayType, StringType, StructField, StructType

            empty_schema = ArrayType(
                StructType(
                    [
                        StructField("check", StringType(), True),
                        StructField("check-id", StringType(), True),
                        StructField("severity", StringType(), True),
                    ]
                )
            )
            transformed_df = transformed_df.withColumn(
                "_dq_errors", F.lit([]).cast(empty_schema)
            )

        # Run aggregate checks and collect results
        aggregate_results, agg_errors = self._run_aggregate_checks(df, agg_checks)
        all_errors.extend(agg_errors)

        failed_aggregates = [agg for agg in aggregate_results if not agg.passed]

        # Attach aggregate error information if any failed
        if failed_aggregates:
            transformed_df = self._attach_aggregate_errors(transformed_df, failed_aggregates)

            # If a failed aggregate has critical severity, mark all rows as failed
            if any(agg.severity in self.fail_levels for agg in failed_aggregates):
                transformed_df = transformed_df.withColumn("_dq_passed", F.lit(False))

        return transformed_df, aggregate_results, all_errors

    def _run_row_checks(
        self, df: DataFrame, row_checks: List[BaseRowCheck]
    ) -> Tuple[DataFrame, List[Column], List[Column], List[CheckExecutionError]]:
        """
        Applies all row-level checks and collects failure information.

        Each check is individually wrapped in try/except for fault isolation.
        Checks that raise exceptions are recorded as ``CheckExecutionError`` objects
        and skipped — they do not affect the ``_dq_passed`` column.

        Args:
            df (DataFrame): The DataFrame to validate.
            row_checks (List[BaseRowCheck]): The row-level checks to apply.

        Returns:
            Tuple containing:
                - The transformed DataFrame with error indicator columns.
                - A list of error struct expressions (used to build _dq_errors).
                - A list of boolean expressions indicating critical check failures.
                - A list of CheckExecutionError for checks that raised exceptions.
        """
        result_df = df
        error_structs: List[Column] = []
        fail_flags: List[Column] = []
        errors: List[CheckExecutionError] = []

        for check in row_checks:
            try:
                result_df = check.validate(result_df)
            except Exception as e:
                errors.append(
                    CheckExecutionError(
                        check=check.name,
                        check_id=check.check_id,
                        severity=check.severity.value,
                        error=f"{type(e).__name__}: {e}",
                    )
                )
                continue

            # Construct a struct column if the check failed
            error_expr = F.when(
                F.col(check.check_id),
                F.struct(
                    F.lit(check.name).alias("check"),
                    F.lit(check.check_id).alias("check-id"),
                    F.lit(check.severity.value).alias("severity"),
                ),
            )
            error_structs.append(error_expr)

            # Collect critical fail flags
            if check.severity in self.fail_levels:
                fail_flags.append(F.col(check.check_id))

        return result_df, error_structs, fail_flags, errors

    def _run_aggregate_checks(
        self, df: DataFrame, agg_checks: List[BaseAggregateCheck]
    ) -> Tuple[List[AggregateCheckResult], List[CheckExecutionError]]:
        """
        Evaluates all aggregate-level checks on the given DataFrame.

        Observable checks (implementing ObservableAggregateCheck) are batched into a
        single df.agg() call to avoid triggering one Spark job per check. Non-observable
        checks fall back to individual execution. Each check is individually wrapped
        in try/except for fault isolation.

        Args:
            df (DataFrame): The DataFrame to evaluate.
            agg_checks (List[BaseAggregateCheck]): The aggregate-level checks.

        Returns:
            Tuple containing:
                - List of aggregate check results, preserving the original order.
                - List of CheckExecutionError for checks that raised exceptions.
        """
        observable = [c for c in agg_checks if isinstance(c, ObservableAggregateCheck)]
        classic = [c for c in agg_checks if not isinstance(c, ObservableAggregateCheck)]

        errors: List[CheckExecutionError] = []

        # Run observable checks with fallback
        observable_results, obs_errors = self._run_observable_checks(df, observable)
        errors.extend(obs_errors)

        # Run classic checks individually with fault isolation
        classic_results: List[AggregateCheckResult] = []
        for check in classic:
            try:
                result = check.evaluate(df)
                classic_results.append(result)
            except Exception as e:
                errors.append(
                    CheckExecutionError(
                        check=check.name,
                        check_id=check.check_id,
                        severity=check.severity.value,
                        error=f"{type(e).__name__}: {e}",
                    )
                )

        # Restore original order, excluding errored checks
        result_map: dict[str, AggregateCheckResult] = {
            r.check_id: r for r in observable_results + classic_results
        }
        ordered_results = [
            result_map[check.check_id] for check in agg_checks if check.check_id in result_map
        ]

        return ordered_results, errors

    def _run_observable_checks(
        self,
        df: DataFrame,
        checks: Sequence[ObservableAggregateCheck],
    ) -> Tuple[List[AggregateCheckResult], List[CheckExecutionError]]:
        """
        Executes all observable aggregate checks in a single df.agg() Spark job.

        Each check's aggregation expressions are prefixed with its check_id to avoid
        key collisions. After the single agg() action, results are dispatched back to
        each check's _evaluate_from_agg_results() method.

        If the batch agg() call fails, falls back to individual per-check execution
        with fault isolation.

        Args:
            df (DataFrame): The DataFrame to aggregate over.
            checks (Sequence[ObservableAggregateCheck]): Checks that implement ObservableAggregateCheck.

        Returns:
            Tuple containing:
                - One result per successfully executed observable check.
                - List of CheckExecutionError for checks that raised exceptions.
        """
        if not checks:
            return [], []

        errors: List[CheckExecutionError] = []

        # Build a flat list of (alias, Column, check_index, metric_name) to avoid
        # any dependency on check_id formatting or separator conventions.
        aliased_exprs: list[tuple[str, Column, int, str]] = []
        for check_idx, check in enumerate(checks):
            for metric, expr in check.aggregations().items():
                alias = f"_obs_{check_idx}_{metric}"
                aliased_exprs.append((alias, expr, check_idx, metric))

        try:
            agg_row = df.agg(*[expr.alias(alias) for alias, expr, _, _ in aliased_exprs]).first()
        except Exception:
            # Batch agg failed — fall back to individual execution
            results: List[AggregateCheckResult] = []
            for check in checks:
                try:
                    result = check.evaluate(df)
                    results.append(result)
                except Exception as e:
                    errors.append(
                        CheckExecutionError(
                            check=check.name,
                            check_id=check.check_id,
                            severity=check.severity.value,
                            error=f"{type(e).__name__}: {e}",
                        )
                    )
            return results, errors

        flat_results: dict[str, Any] = agg_row.asDict() if agg_row else {}

        # Group results back per check index
        per_check_metrics: dict[int, dict[str, Any]] = {i: {} for i in range(len(checks))}
        for alias, _, check_idx, metric in aliased_exprs:
            per_check_metrics[check_idx][metric] = flat_results.get(alias)

        results = []
        for check_idx, check in enumerate(checks):
            try:
                check_metrics = per_check_metrics[check_idx]
                eval_result = check._evaluate_from_agg_results(check_metrics)
                results.append(
                    AggregateCheckResult(
                        check=check.name,
                        check_id=check.check_id,
                        severity=check.severity,
                        parameters=check._parameters(),
                        result=eval_result,
                    )
                )
            except Exception as e:
                errors.append(
                    CheckExecutionError(
                        check=check.name,
                        check_id=check.check_id,
                        severity=check.severity.value,
                        error=f"{type(e).__name__}: {e}",
                    )
                )

        return results, errors

    def _combine_failure_flags(self, df: DataFrame, fail_flags: List[Column]) -> DataFrame:
        """
        Combines all failure flags into a single _dq_passed column.

        If no failure flags exist, all rows are marked as passed.

        Args:
            df (DataFrame): The input DataFrame.
            fail_flags (List[Column]): Boolean expressions representing failed checks.

        Returns:
            DataFrame: The DataFrame with the _dq_passed column added.
        """
        if not fail_flags:
            return df.withColumn("_dq_passed", F.lit(True))

        combined_flag = F.aggregate(F.array(*fail_flags), F.lit(False), lambda acc, x: acc | x)

        return df.withColumn("_dq_passed", ~combined_flag)

    def _attach_aggregate_errors(
        self, df: DataFrame, failed_aggregates: List[AggregateCheckResult]
    ) -> DataFrame:
        """
        Appends aggregate check failures to the _dq_errors column.

        Also adds an optional _dq_aggregate_errors column for visibility.

        Args:
            df (DataFrame): The DataFrame being validated.
            failed_aggregates (List[AggregateCheckResult]): Failed checks.

        Returns:
            DataFrame: The DataFrame with aggregate errors included.
        """
        aggregates_error = F.array(
            *[
                F.struct(
                    F.lit(agg.check).alias("check"),
                    F.lit(agg.check_id).alias("check-id"),
                    F.lit(agg.severity.value).alias("severity"),
                )
                for agg in failed_aggregates
            ]
        )
        if failed_aggregates:
            df = df.withColumn("_dq_errors", F.concat(F.col("_dq_errors"), aggregates_error))

        return df
