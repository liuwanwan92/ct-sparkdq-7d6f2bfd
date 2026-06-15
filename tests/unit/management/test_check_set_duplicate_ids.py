"""
Characterization tests for duplicate ``check_id`` handling in :class:`CheckSet`.

These tests pin the *current* behavior: ``CheckSet`` performs **no** de-duplication of
``check_id`` (``add_check`` simply appends, ``add_checks_from_dicts`` simply extends). Two
checks declared with the same id therefore coexist silently — there is no error, no warning,
and no "last one wins" collapse at this layer.

This matters because a duplicate ``check_id`` is a classic way for a rule to be silently
shadowed downstream: when two *row* checks share an id, the engine's per-check result column
(named after ``check_id``) gets overwritten, so the first rule's verdict is lost while the
summary still looks fine (see ``tests/end_to_end/test_regression_mixed_pipeline.py``).

The ``_duplicate_check_ids`` helper below is the test-only diagnostic surface: it makes the
collision explicit so a future regression that changes de-dup behavior turns these tests red.
"""

from collections import Counter
from typing import ClassVar, Type

from sparkdq.core.base_check import BaseRowCheck
from sparkdq.core.base_config import BaseRowCheckConfig
from sparkdq.core.severity import Severity
from sparkdq.management import CheckSet


class DummyRowCheck(BaseRowCheck):
    """Minimal row check used to exercise ``add_check`` without touching the registry."""

    def __init__(self, check_id: str, column: str, severity: Severity = Severity.CRITICAL):
        super().__init__(check_id=check_id, severity=severity)
        self.column = column

    def validate(self, df):  # pragma: no cover - not executed; CheckSet never runs checks
        return df


class DummyRowCheckConfig(BaseRowCheckConfig):
    check_class: ClassVar[Type[BaseRowCheck]] = DummyRowCheck
    column: str


def _duplicate_check_ids(check_set: CheckSet) -> dict[str, int]:
    """Diagnostic: return ``{check_id: count}`` for every id registered more than once."""
    counts = Counter(check.check_id for check in check_set.get_all())
    return {check_id: count for check_id, count in counts.items() if count > 1}


def test_add_check_does_not_deduplicate_check_id() -> None:
    """Two ``add_check`` calls with the same check-id both survive — no de-dup, no error."""
    check_set = CheckSet()
    check_set.add_check(DummyRowCheckConfig(check_id="dup", column="a"))
    check_set.add_check(DummyRowCheckConfig(check_id="dup", column="b"))

    assert len(check_set.get_all()) == 2
    assert len(check_set.get_row_checks()) == 2
    assert [check.check_id for check in check_set.get_all()] == ["dup", "dup"]
    assert _duplicate_check_ids(check_set) == {"dup": 2}


def test_add_checks_from_dicts_does_not_deduplicate_check_id() -> None:
    """Declarative (dict) registration also keeps duplicate check-ids."""
    check_set = CheckSet()
    check_set.add_checks_from_dicts(
        [
            {"check-id": "dup", "check": "null-check", "columns": ["a"]},
            {"check-id": "dup", "check": "null-check", "columns": ["b"]},
        ]
    )

    assert len(check_set.get_all()) == 2
    assert _duplicate_check_ids(check_set) == {"dup": 2}


def test_mixing_python_api_and_dicts_keeps_duplicate_check_id() -> None:
    """Mixing the Python API with declarative dicts does not reconcile duplicate ids."""
    check_set = CheckSet()
    check_set.add_check(DummyRowCheckConfig(check_id="dup", column="a"))
    check_set.add_checks_from_dicts([{"check-id": "dup", "check": "null-check", "columns": ["b"]}])

    assert len(check_set.get_all()) == 2
    assert _duplicate_check_ids(check_set) == {"dup": 2}
