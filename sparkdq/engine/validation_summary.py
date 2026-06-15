from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Dict, List


@dataclass(frozen=True)
class ValidationSummary:
    """
    Represents a summary of validation results including counts of records and pass/fail statistics.

    Attributes:
        total_records (int): Total number of records processed.
        passed_records (int): Number of records that passed validation.
        failed_records (int): Number of records that failed validation.
        warning_records (int): Number of records with warning-level checks (but still passed).
        pass_rate (float): Ratio of passed records to total records.
        timestamp (datetime): Timestamp of when the summary was created.
        total_checks (int): Total number of checks executed.
        errored_checks (int): Number of checks that raised exceptions during execution.
        check_outcomes (List[Dict[str, Any]]): Per-check outcome details including
            check name, check-id, status (passed/failed/errored), and severity.
    """

    total_records: int
    passed_records: int
    failed_records: int
    warning_records: int
    pass_rate: float
    timestamp: datetime
    total_checks: int = 0
    errored_checks: int = 0
    check_outcomes: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def all_passed(self) -> bool:
        """Returns True if all records passed validation (pass_rate == 1.0) and no checks errored."""
        return self.pass_rate == 1.0 and self.errored_checks == 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def __str__(self) -> str:
        ts = self.timestamp.strftime("%Y-%m-%d %H:%M:%S")
        lines = [
            f"Validation Summary ({ts})",
            f"Total records:   {self.total_records:,}",
            f"Passed records:  {self.passed_records:,}",
            f"Failed records:  {self.failed_records:,}",
            f"Warnings:        {self.warning_records:,}",
            f"Pass rate:       {self.pass_rate:.2%}",
            f"Total checks:    {self.total_checks}",
        ]
        if self.errored_checks:
            lines.append(f"Errored checks:  {self.errored_checks}")
        return "\n".join(lines)
