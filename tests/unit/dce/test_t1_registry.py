"""Tests for T1 mapping method registry."""

import pytest

from osipy.common.exceptions import DataValidationError
from osipy.dce.t1_mapping.registry import get_t1_method, list_t1_methods


class TestT1Registry:
    @pytest.mark.parametrize("name", list_t1_methods())
    def test_get_method(self, name):
        func = get_t1_method(name)
        assert callable(func)

    def test_unknown_raises(self):
        with pytest.raises(DataValidationError, match="Unknown T1 method"):
            get_t1_method("unknown")

    def test_list_sorted(self):
        result = list_t1_methods()
        assert result == sorted(result)

    def test_builtin_methods_registered(self):
        assert {"hifi", "look_locker", "vfa"} <= set(list_t1_methods())

    def test_hifi_resolves_to_compute_t1_hifi(self):
        from osipy.dce.t1_mapping.hifi import compute_t1_hifi

        assert get_t1_method("hifi") is compute_t1_hifi
