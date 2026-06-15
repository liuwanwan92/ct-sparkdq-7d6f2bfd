"""
Characterization tests for built-in vs. custom check-name collisions in the plugin registry.

``CheckConfigRegistry.register`` raises ``ValueError`` when a name is already taken
(``sparkdq/plugin/check_config_registry.py``). The generic custom/custom collision is already
covered by ``test_check_config_registry.py``; this module pins the specific case the user cares
about — registering a *custom* check under a name already owned by a *built-in* check is rejected,
and a rejected registration does **not** silently overwrite the existing mapping.

Registry hygiene
----------------
``CheckConfigRegistry._registry`` is a process-global class dict, and ``load_config_module`` relies
on ``importlib.import_module`` (cached). Some existing tests call a bare ``_registry.clear()``; if
one of those runs first, a cached import will not re-run the ``@register_check_config`` decorators,
so built-ins may be absent. To stay order-independent these tests:
  * never clear the registry,
  * snapshot and restore it via an autouse fixture, and
  * guarantee the built-in's slot is occupied (re-registering its real config if missing) before
    asserting the collision.
"""

from typing import ClassVar, Type

import pytest

from sparkdq.checks import NullCheckConfig
from sparkdq.core.base_check import BaseRowCheck
from sparkdq.core.base_config import BaseRowCheckConfig
from sparkdq.plugin.check_config_registry import CheckConfigRegistry, load_config_module

BUILTIN_NAME = "null-check"


class DummyRowCheck(BaseRowCheck):
    def validate(self, df):  # pragma: no cover - never executed
        return df


class CustomConfig(BaseRowCheckConfig):
    check_class: ClassVar[Type[BaseRowCheck]] = DummyRowCheck
    column: str


@pytest.fixture(autouse=True)
def restore_registry():
    """Snapshot the global registry and restore it exactly, leaving no cross-test pollution."""
    saved = dict(CheckConfigRegistry._registry)
    try:
        yield
    finally:
        CheckConfigRegistry._registry.clear()
        CheckConfigRegistry._registry.update(saved)


def test_registering_custom_over_builtin_name_raises() -> None:
    """A custom config cannot hijack a built-in check name; registration is rejected."""
    load_config_module("sparkdq.checks")
    # Guarantee the built-in slot is occupied regardless of prior test ordering / import caching.
    if BUILTIN_NAME not in CheckConfigRegistry._registry:
        CheckConfigRegistry.register(BUILTIN_NAME, NullCheckConfig)

    with pytest.raises(ValueError, match="already registered"):
        CheckConfigRegistry.register(BUILTIN_NAME, CustomConfig)

    # The rejected registration must not have overwritten the built-in mapping.
    assert CheckConfigRegistry.get(BUILTIN_NAME) is NullCheckConfig


def test_rejected_duplicate_registration_does_not_overwrite() -> None:
    """A failed (duplicate) registration leaves the original class mapping intact."""
    CheckConfigRegistry.register("custom-name", CustomConfig)

    class OtherConfig(BaseRowCheckConfig):
        check_class: ClassVar[Type[BaseRowCheck]] = DummyRowCheck
        column: str

    with pytest.raises(ValueError, match="already registered"):
        CheckConfigRegistry.register("custom-name", OtherConfig)

    assert CheckConfigRegistry.get("custom-name") is CustomConfig
