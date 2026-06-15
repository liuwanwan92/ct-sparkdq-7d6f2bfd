"""
Characterization tests for the all-or-nothing build behavior of :class:`CheckFactory`.

``CheckFactory.from_list`` instantiates checks with a single list comprehension
(``sparkdq/plugin/check_factory.py``). A failure on *any* config — unknown check name, missing
``check`` field, or invalid parameters — aborts the whole batch: it raises and **no** checks are
produced. There is no partial result and (via ``CheckSet.add_checks_from_dicts``) no partial
registration.

These tests pin that behavior. The point the user raised — "a check fails to build but the summary
still reports totals as if nothing happened" — does *not* happen at build time: the build fails
loudly. The flip side, surfaced here, is that one typo in a single rule discards every other rule in
the same batch.
"""

import pytest
from pydantic import ValidationError

from sparkdq.exceptions import MissingCheckTypeError
from sparkdq.management import CheckSet
from sparkdq.plugin.check_factory import CheckFactory

GOOD = {"check-id": "good", "check": "null-check", "columns": ["a"]}


def test_unknown_check_name_aborts_whole_batch() -> None:
    """An unknown check type raises (naming the offender) and yields no checks at all."""
    configs = [GOOD, {"check-id": "bad", "check": "does-not-exist", "columns": ["a"]}]

    with pytest.raises(KeyError) as exc_info:
        CheckFactory.from_list(configs)

    assert "does-not-exist" in str(exc_info.value)


def test_missing_check_field_aborts_whole_batch() -> None:
    """A config lacking the 'check' field raises MissingCheckTypeError for the whole batch."""
    configs = [GOOD, {"check-id": "bad", "columns": ["a"]}]

    with pytest.raises(MissingCheckTypeError):
        CheckFactory.from_list(configs)


def test_invalid_parameters_abort_whole_batch() -> None:
    """Invalid parameters (here: null-check without 'columns') raise a pydantic ValidationError."""
    configs = [GOOD, {"check-id": "bad", "check": "null-check"}]

    with pytest.raises(ValidationError):
        CheckFactory.from_list(configs)


def test_failed_build_leaves_checkset_empty() -> None:
    """
    A failed ``add_checks_from_dicts`` registers nothing — not even the valid checks that
    preceded the bad one. One bad rule discards the entire batch (no partial state).
    """
    check_set = CheckSet()
    configs = [GOOD, {"check-id": "bad", "check": "does-not-exist", "columns": ["a"]}]

    with pytest.raises(KeyError):
        check_set.add_checks_from_dicts(configs)

    assert check_set.get_all() == []
