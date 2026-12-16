"""Unit tests for :mod:`decode.permissions.types` (ADR-0003 §1): the four permission modes."""

from decode.permissions.types import PermissionMode


def test_permission_mode_is_the_four_milestone2_modes():
    assert {m.value for m in PermissionMode} == {"default", "plan", "edit", "bypass"}
