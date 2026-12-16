"""Pydantic field that selects a component of a registry.

``Registry.choice()`` returns the field. A config model declares it in one
line:

    class SegmentedFittingConfig(MethodConfig):
        method: Literal["segmented"] = "segmented"
        fitter: MethodConfig = FITTERS.choice(default="lm")

The field reads the registry each time it validates a value. Thus it accepts
a component that is registered after the config model is defined.

A tool that reads a config model (the YAML template, the wizard, the docs
generator) finds the registry of a field with ``registry_choice_of``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast, get_args

from pydantic import BeforeValidator, Field, SerializeAsAny

from osipy.common.config import METHOD_KEY, MethodConfig, option_values
from osipy.common.exceptions import DataValidationError

if TYPE_CHECKING:
    from osipy.common.registry import Registry

# The annotation of a choice field is ``MethodConfig``. This pydantic marker
# makes ``model_dump()`` write all fields of the selected config model.
_SERIALIZE_ALL_FIELDS = get_args(SerializeAsAny[MethodConfig])[1]


class RegistryChoice:
    """Record of a config field that selects a component of a registry.

    ``Registry.choice()`` puts one record in the metadata of the field.

    Parameters
    ----------
    registry : Registry
        Registry that the field selects from.
    default : MethodConfig | None
        Default config of the field, or None.

    Attributes
    ----------
    registry : Registry
        Registry that the field selects from.
    default : MethodConfig | None
        Default config of the field, or None.
    """

    __slots__ = ("default", "registry")

    def __init__(self, registry: Registry[Any], default: MethodConfig | None) -> None:
        self.registry = registry
        self.default = default

    def __repr__(self) -> str:
        """Return a short description of the record."""
        return f"RegistryChoice({self.registry.kind!r}, default={self.default!r})"

    def current_default(self) -> MethodConfig:
        """Return the default config of the field at the time of the call.

        Returns
        -------
        MethodConfig
            ``default``, or a config with all defaults if the config model of
            the default component was replaced after ``default`` was made.

        Raises
        ------
        TypeError
            If the field has no default.
        """
        if self.default is None:
            msg = f"The {self.registry.kind} field has no default"
            raise TypeError(msg)
        return self.registry.to_config(self.default.method, self.default)

    def default_for(self, name: object) -> MethodConfig | None:
        """Return the default config if it is a config of the component ``name``.

        Parameters
        ----------
        name : object
            Registry name of the selected component.

        Returns
        -------
        MethodConfig | None
            ``default`` if its option values apply to the component ``name``,
            else None.
        """
        if not isinstance(name, str):
            return None
        # Do not build a config of ``name`` to find out: a config with a
        # required option cannot be built before the user's values are merged.
        return self.registry._default_for(self.default, name)

    def validate(self, value: object) -> MethodConfig:
        """Return the config instance that ``value`` selects.

        This is the validator of the field. It reads the registry at the time
        of the call.

        Parameters
        ----------
        value : object
            A config instance, a registry name, or a mapping (see
            ``Registry.choice``).

        Returns
        -------
        MethodConfig
            Config instance of the selected component.

        Raises
        ------
        ValueError
            If ``value`` does not select a registered component. Pydantic
            changes this error into a ``ValidationError``.
        pydantic.ValidationError
            If a mapping has a key or a value that the selected config model
            does not accept.
        """
        if isinstance(value, Mapping):
            return self._from_mapping(value)
        try:
            # ``to_config`` raises TypeError for a value that is not a name or
            # a config (for example a number from YAML). Pydantic reports only
            # a ValueError as a validation error.
            return self.registry.to_config(cast("Any", value), self.default)
        except (DataValidationError, TypeError) as exc:
            raise ValueError(str(exc)) from exc

    def _from_mapping(self, data: Mapping[Any, Any]) -> MethodConfig:
        """Build the config instance that a mapping selects."""
        registry = self.registry
        valid = ", ".join(registry.names())
        if METHOD_KEY in data:
            name = data[METHOD_KEY]
        elif self.default is not None:
            name = self.default.method
        else:
            msg = (
                f"A {registry.kind} block needs the '{METHOD_KEY}' key. Valid: {valid}"
            )
            raise ValueError(msg)
        if not isinstance(name, str) or name not in registry:
            msg = f"Unknown {registry.kind} '{name}'. Valid: {valid}"
            raise ValueError(msg)
        # A key that the mapping does not give takes its value from the
        # default config, if the mapping selects the default component.
        values: dict[Any, Any] = {}
        default = self.default_for(name)
        if default is not None:
            values = option_values(default)
        values.update(data)
        return registry.config_class(name).model_validate(values)


def choice_field(
    registry: Registry[Any], default: MethodConfig | None, **field_kwargs: Any
) -> Any:
    """Return the pydantic field that selects a component of ``registry``.

    Parameters
    ----------
    registry : Registry
        Registry that the field selects from.
    default : MethodConfig | None
        Default config of the field. If None, the field is required.
    **field_kwargs : Any
        Keyword arguments for ``pydantic.Field`` (for example
        ``description``).

    Returns
    -------
    Any
        A ``pydantic.fields.FieldInfo``. Its metadata holds the validator and
        the ``RegistryChoice`` record.
    """
    record = RegistryChoice(registry, default)
    if default is None:
        info = Field(**field_kwargs)
    else:
        info = Field(default_factory=record.current_default, **field_kwargs)
    info.metadata += [_SERIALIZE_ALL_FIELDS, BeforeValidator(record.validate), record]
    return info


def registry_choice_of(field: object) -> RegistryChoice | None:
    """Return the ``RegistryChoice`` record of a config field.

    Parameters
    ----------
    field : object
        A pydantic ``FieldInfo`` (an item of ``Model.model_fields``).

    Returns
    -------
    RegistryChoice | None
        The record, or None if the field was not made with
        ``Registry.choice()``.

    Examples
    --------
    >>> from osipy.asl import MultiPLDConfig
    >>> from osipy.common import registry_choice_of
    >>> record = registry_choice_of(MultiPLDConfig.model_fields["fitter"])
    >>> record.registry.kind
    'fitter'
    >>> "lm" in record.registry.names()
    True
    """
    for item in getattr(field, "metadata", ()):
        if isinstance(item, RegistryChoice):
            return item
    return None


__all__ = [
    "RegistryChoice",
    "choice_field",
    "registry_choice_of",
]
