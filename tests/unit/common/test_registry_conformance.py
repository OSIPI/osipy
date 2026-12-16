"""Conformance test for every component in every ``Registry``.

The test covers each registry that exists after the import of all osipy
subpackages. A registry whose ``kind`` starts with ``"test "`` belongs to a
unit test and is skipped.
"""

from __future__ import annotations

import importlib
import inspect
from typing import Any, Literal, get_args

import pytest

from osipy.common.config import METHOD_KEY
from osipy.common.models.base import BaseComponent
from osipy.common.registry import Registry, all_registries

_PACKAGES = (
    "osipy",
    "osipy.dce",
    "osipy.dsc",
    "osipy.asl",
    "osipy.ivim",
    "osipy.pipeline",
    "osipy.cli.config",
)
for _package in _PACKAGES:
    importlib.import_module(_package)

_KEYWORD_KINDS = (
    inspect.Parameter.POSITIONAL_OR_KEYWORD,
    inspect.Parameter.KEYWORD_ONLY,
)


def _builtin_registries() -> list[Registry[Any]]:
    return [reg for reg in all_registries() if not reg.kind.startswith("test ")]


_ENTRIES = [
    pytest.param(reg, name, id=f"{reg.kind}:{name}")
    for reg in _builtin_registries()
    for name in reg.names()
]


def test_fitter_registry_is_covered():
    kinds = [reg.kind for reg in _builtin_registries()]
    assert "fitter" in kinds
    ids = {entry.id for entry in _ENTRIES}
    for name in ["lm", "bayesian"]:
        assert f"fitter:{name}" in ids
    for name in ["sSVD", "cSVD", "oSVD", "tikhonov"]:
        assert f"fitter:{name}" not in ids
        assert f"deconvolution method:{name}" in ids


def test_dsc_registries_are_covered():
    kinds = [reg.kind for reg in _builtin_registries()]
    for kind in (
        "deconvolution method",
        "leakage correction method",
        "normalization method",
    ):
        assert kinds.count(kind) == 1
    ids = {entry.id for entry in _ENTRIES}
    for name in ["bsw", "none"]:
        assert f"leakage correction method:{name}" in ids
    for name in ["mean", "median", "robust_mean"]:
        assert f"normalization method:{name}" in ids


@pytest.mark.parametrize(
    "registry", _builtin_registries(), ids=lambda reg: reg.kind.replace(" ", "_")
)
def test_registry_is_well_formed(registry):
    assert issubclass(registry.base, BaseComponent)
    assert len(registry) > 0
    assert registry.names() == sorted(registry.names())
    assert list(registry) == registry.names()
    assert sorted(registry.configs) == registry.names()


@pytest.mark.parametrize(("registry", "name"), _ENTRIES)
def test_component_conforms(registry, name):
    cls = registry.component_class(name)
    assert issubclass(cls, BaseComponent)
    assert issubclass(cls, registry.base)

    component = registry.create(name)
    assert isinstance(component, cls)
    assert isinstance(component.name, str)
    assert component.name
    assert isinstance(component.reference, str)
    assert component.reference

    config = registry.config_class(name)
    method_field = config.model_fields[METHOD_KEY]
    assert method_field.annotation == Literal[name]
    assert get_args(method_field.annotation) == (name,)
    assert method_field.default == name
    assert config().method == name
    assert config.__doc__

    parameters = inspect.signature(cls.__init__).parameters
    for field_name, field in config.model_fields.items():
        if field_name == METHOD_KEY:
            continue
        assert field_name in parameters, (
            f"{config.__name__}.{field_name} is not a parameter of "
            f"{cls.__name__}.__init__"
        )
        parameter = parameters[field_name]
        assert parameter.kind in _KEYWORD_KINDS
        assert parameter.default is not inspect.Parameter.empty
        assert not field.is_required()
        assert field.get_default(call_default_factory=True) == parameter.default
        assert field.description, f"{config.__name__}.{field_name} has no description"
