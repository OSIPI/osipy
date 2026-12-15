"""Registry of the components that a user can select.

Each place in osipy where a user selects an algorithm (fitter, PK model,
deconvolution method, ...) has one ``Registry``. A component is a class that
inherits ``BaseComponent``. The class is registered under a name, together
with a pydantic ``MethodConfig`` that declares its options. The config fields
are the keyword parameters of the class constructor, with equal defaults.
The registry checks this when the class is registered.

A registry has five operations:

- ``register(name, config=...)`` adds a component (class decorator).
- ``names()`` lists the registered names.
- ``to_config(choice)`` changes a name or a config into a config.
- ``create(choice)`` makes the component from a name or a config.
- ``choice(default=...)`` declares a config field that selects a component.

Example
-------
>>> from typing import Literal
>>> from osipy.common.config import MethodConfig
>>> from osipy.common.models.base import BaseComponent
>>> from osipy.common.registry import Registry
>>> class Smoother(BaseComponent):
...     def __init__(self, width: int = 3) -> None:
...         self.width = width
...     @property
...     def name(self) -> str:
...         return "Smoother"
...     @property
...     def reference(self) -> str:
...         return "No literature reference"
>>> SMOOTHERS: Registry[Smoother] = Registry("smoother", Smoother)
>>> class BoxConfig(MethodConfig):
...     method: Literal["box"] = "box"
...     width: int = 3
>>> @SMOOTHERS.register("box", config=BoxConfig)
... class BoxSmoother(Smoother):
...     pass
>>> SMOOTHERS.names()
['box']
>>> SMOOTHERS.create("box").width
3
>>> SMOOTHERS.create(BoxConfig(width=5)).width
5

A config model selects a component with a ``choice()`` field. The field
accepts a config, a name, or a mapping.

>>> from pydantic import BaseModel
>>> class FilterConfig(BaseModel):
...     smoother: MethodConfig = SMOOTHERS.choice(default="box")
>>> FilterConfig(smoother={"width": 7}).smoother
BoxConfig(method='box', width=7)
"""

from __future__ import annotations

import inspect
import logging
from typing import TYPE_CHECKING, Any, Literal, cast, get_args

from pydantic import create_model

from osipy.common.config import METHOD_KEY, MethodConfig, option_values
from osipy.common.exceptions import DataValidationError
from osipy.common.models.base import BaseComponent
from osipy.common.registry_choice import choice_field

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

logger = logging.getLogger(__name__)

_REGISTRIES: list[Registry[Any]] = []

_KEYWORD_KINDS = (
    inspect.Parameter.POSITIONAL_OR_KEYWORD,
    inspect.Parameter.KEYWORD_ONLY,
)


def _is_subclass(obj: object, parent: type[Any]) -> bool:
    """Return True if ``obj`` is a class and a subclass of ``parent``."""
    return isinstance(obj, type) and issubclass(obj, parent)


class Registry[T: BaseComponent]:
    """Registry of the components of one type.

    Parameters
    ----------
    kind : str
        Noun phrase for the component type, used in messages (for example
        ``"fitter"``).
    base : type[T]
        Base class of every component in this registry. It must be a subclass
        of ``BaseComponent``.

    Raises
    ------
    TypeError
        If ``base`` is not a subclass of ``BaseComponent``.
    """

    def __init__(self, kind: str, base: type[T]) -> None:
        if not _is_subclass(base, BaseComponent):
            msg = f"Registry base for {kind} must be a BaseComponent subclass: {base!r}"
            raise TypeError(msg)
        self.kind = kind
        self.base = base
        self._classes: dict[str, type[T]] = {}
        self._configs: dict[str, type[MethodConfig]] = {}
        _REGISTRIES.append(self)

    def __repr__(self) -> str:
        """Return a short description of the registry."""
        return f"Registry({self.kind!r}, {self.base.__name__}, {self.names()})"

    def __contains__(self, name: object) -> bool:
        """Return True if ``name`` is a registered name."""
        return name in self._classes

    def __len__(self) -> int:
        """Return the number of registered components."""
        return len(self._classes)

    def __iter__(self) -> Iterator[str]:
        """Iterate over the registered names in sorted order."""
        return iter(sorted(self._classes))

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register[C: type[Any]](
        self, name: str, *, config: type[MethodConfig] | None = None
    ) -> Callable[[C], C]:
        """Return a class decorator that registers a component.

        Parameters
        ----------
        name : str
            Registry name of the component.
        config : type[MethodConfig] | None
            Config model of the component. Its ``method`` field must be a
            ``Literal`` with the single value ``name`` and the default
            ``name``. Each other field must be a keyword parameter of the
            class constructor with an equal default. If None, the registry
            generates a config that has only the ``method`` field. Use None
            for a component without options.

        Returns
        -------
        Callable
            Decorator that registers the class and returns it unchanged.

        Raises
        ------
        TypeError
            Raised by the decorator if the class is not a subclass of the
            registry base, or if ``config`` does not obey the rules above.

        Notes
        -----
        If ``name`` is already registered, the decorator logs a warning and
        replaces the entry.
        """

        def decorator(cls: C) -> C:
            if not _is_subclass(cls, self.base):
                msg = (
                    f"Cannot register {cls!r} as {self.kind} '{name}': "
                    f"it is not a subclass of {self.base.__name__}"
                )
                raise TypeError(msg)
            if config is None:
                config_cls = self._generate_config(name, cls)
            else:
                config_cls = config
                self._check_config(name, cls, config_cls)
            if name in self._classes:
                logger.warning(
                    "Overwriting %s '%s' (%s) with %s",
                    self.kind,
                    name,
                    self._classes[name].__name__,
                    cls.__name__,
                )
            self._classes[name] = cls
            self._configs[name] = config_cls
            return cls

        return decorator

    def _generate_config(self, name: str, cls: type[Any]) -> type[MethodConfig]:
        """Create a config model that has only the ``method`` field."""
        literal = cast("Any", Literal)[name]
        fields: dict[str, Any] = {METHOD_KEY: (literal, name)}
        model: type[MethodConfig] = create_model(
            f"{cls.__name__}Config", __base__=MethodConfig, **fields
        )
        model.__doc__ = f"Configuration of the {self.kind} '{name}' (no options)."
        return model

    def _check_config(
        self, name: str, cls: type[Any], config: type[MethodConfig]
    ) -> None:
        """Check ``config`` against ``name`` and the constructor of ``cls``."""
        prefix = f"Cannot register {self.kind} '{name}' ({cls.__name__})"
        if not _is_subclass(config, MethodConfig):
            msg = f"{prefix}: config must be a MethodConfig subclass, got {config!r}"
            raise TypeError(msg)

        method_field = config.model_fields[METHOD_KEY]
        literal_values = get_args(method_field.annotation)
        is_literal = getattr(method_field.annotation, "__origin__", None) is Literal
        if not is_literal or literal_values != (name,) or method_field.default != name:
            msg = (
                f"{prefix}: {config.__name__}.{METHOD_KEY} must be "
                f"Literal['{name}'] with default '{name}'"
            )
            raise TypeError(msg)

        parameters = inspect.signature(cls.__init__).parameters
        for field_name, field_info in config.model_fields.items():
            if field_name == METHOD_KEY:
                continue
            parameter = parameters.get(field_name)
            if parameter is None or parameter.kind not in _KEYWORD_KINDS:
                msg = (
                    f"{prefix}: config field '{field_name}' is not a keyword "
                    f"parameter of {cls.__name__}.__init__"
                )
                raise TypeError(msg)
            if parameter.default is inspect.Parameter.empty:
                continue
            if field_info.is_required():
                msg = (
                    f"{prefix}: config field '{field_name}' has no default, "
                    f"but {cls.__name__}.__init__ has {parameter.default!r}"
                )
                raise TypeError(msg)
            field_default = field_info.get_default(call_default_factory=True)
            if not bool(field_default == parameter.default):
                msg = (
                    f"{prefix}: default of config field '{field_name}' "
                    f"({field_default!r}) differs from the "
                    f"{cls.__name__}.__init__ default ({parameter.default!r})"
                )
                raise TypeError(msg)

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------

    def names(self) -> list[str]:
        """Return the registered names.

        Returns
        -------
        list[str]
            Registered names in sorted order.
        """
        return sorted(self._classes)

    def config_class(self, name: str) -> type[MethodConfig]:
        """Return the config model registered under ``name``.

        Parameters
        ----------
        name : str
            Registry name.

        Returns
        -------
        type[MethodConfig]
            The config model of the component.

        Raises
        ------
        DataValidationError
            If ``name`` is not registered.
        """
        if name not in self._classes:
            valid = ", ".join(sorted(self._classes))
            msg = f"Unknown {self.kind} '{name}'. Valid: {valid}"
            raise DataValidationError(msg)
        return self._configs[name]

    @property
    def configs(self) -> dict[str, type[MethodConfig]]:
        """Mapping of each registered name to its config model.

        Returns
        -------
        dict[str, type[MethodConfig]]
            A new dict on each access, built from the current registry
            content.
        """
        return dict(self._configs)

    def component_class(
        self, choice: str | MethodConfig, default: MethodConfig | None = None
    ) -> type[T]:
        """Return the class of the component that ``choice`` selects.

        Use this to read a class attribute without making an instance.

        Parameters
        ----------
        choice : str | MethodConfig
            A registry name, or a config instance.
        default : MethodConfig | None
            Default config of the field (see ``to_config``).

        Returns
        -------
        type[T]
            The registered class.

        Raises
        ------
        DataValidationError
            If ``choice`` does not select a registered component (see
            ``to_config``).
        """
        if isinstance(choice, str):
            # A name selects a class directly. Building a config here would
            # fail for a component whose config has a required option.
            self.config_class(choice)
            return self._classes[choice]
        return self._classes[self.to_config(choice, default).method]

    # ------------------------------------------------------------------
    # Selection
    # ------------------------------------------------------------------

    def _default_for(
        self, default: MethodConfig | None, name: str
    ) -> MethodConfig | None:
        """Return ``default`` if it is a valid config of the component ``name``.

        The default config does not apply (the result is None) when its
        ``method`` is not ``name``, or when the config model registered under
        ``name`` was replaced after the default was made.
        """
        if default is None or default.method != name:
            return None
        expected = self._configs.get(name)
        if expected is None or not isinstance(default, expected):
            return None
        return default

    def to_config(
        self, choice: str | MethodConfig, default: MethodConfig | None = None
    ) -> MethodConfig:
        """Return the config instance that ``choice`` selects.

        Parameters
        ----------
        choice : str | MethodConfig
            A registry name, or a config instance. A name gives the config of
            that component with all defaults.
        default : MethodConfig | None
            Default config of the field. If ``choice`` is the registry name
            of ``default``, the result is ``default``. Thus a field whose
            default has changed option values keeps those values when the
            user selects the same component by name.

        Returns
        -------
        MethodConfig
            Config instance of the selected component.

        Raises
        ------
        DataValidationError
            If the name is not registered, or if the config instance is not
            an instance of the config model registered for its ``method``.
        TypeError
            If ``choice`` is not a str or a ``MethodConfig``. ``to_config``
            does not accept a mapping. A ``choice()`` field validates a
            mapping.
        """
        candidate: object = choice
        if isinstance(candidate, str):
            matching_default = self._default_for(default, candidate)
            if matching_default is not None:
                return matching_default
            # An empty mapping gives the config with all defaults.
            return self.config_class(candidate).model_validate({})
        if not isinstance(candidate, MethodConfig):
            msg = (
                f"A {self.kind} is selected with a name or a MethodConfig, "
                f"got {type(candidate).__name__}"
            )
            raise TypeError(msg)
        expected = self.config_class(candidate.method)
        if not isinstance(candidate, expected):
            msg = (
                f"Config {type(candidate).__name__} does not match {self.kind} "
                f"'{candidate.method}'. Expected {expected.__name__}"
            )
            raise DataValidationError(msg)
        return candidate

    def create(
        self, choice: str | MethodConfig, default: MethodConfig | None = None
    ) -> T:
        """Make the component that ``choice`` selects.

        Each config field other than ``method`` is passed to the class
        constructor as a keyword argument. Field values are passed as they
        are, so a nested config object arrives intact.

        Parameters
        ----------
        choice : str | MethodConfig
            A registry name, or a config instance.
        default : MethodConfig | None
            Default config of the field (see ``to_config``).

        Returns
        -------
        T
            A new component instance.

        Raises
        ------
        DataValidationError
            If ``choice`` does not select a registered component (see
            ``to_config``).
        """
        config = self.to_config(choice, default)
        return self._classes[config.method](**option_values(config))

    def choice(
        self, default: str | MethodConfig | None = None, **field_kwargs: Any
    ) -> Any:
        """Return a pydantic field that selects a component of this registry.

        Declare the field with the annotation ``MethodConfig``::

            fitter: MethodConfig = FITTERS.choice(default="lm")

        The field reads the registry each time it validates a value. A
        component that is registered at any time before the validation is
        thus a valid selection. The field accepts these values:

        - A config instance. It must be an instance of the config model
          registered for its ``method``.
        - A registry name. The result is the config of that component with
          all defaults, or ``default`` if ``default`` has that name.
        - A mapping (for example a YAML block). The ``method`` key selects
          the config model. If the key is absent, the mapping selects the
          component of ``default``. If the mapping selects the component of
          ``default``, each key that the mapping does not give takes its
          value from ``default``. Unknown keys are rejected.

        The field value is a ``MethodConfig``. ``model_dump()`` writes all
        fields of the selected config model.

        Parameters
        ----------
        default : str | MethodConfig | None
            Default selection of the field: a registry name or a config
            instance. If None, the field is required, a mapping must have the
            ``method`` key, and the defaults of the config model complete the
            mapping.
        **field_kwargs : Any
            Keyword arguments for ``pydantic.Field`` (for example
            ``description``).

        Returns
        -------
        Any
            A ``pydantic.fields.FieldInfo``.

        Raises
        ------
        DataValidationError
            If ``default`` does not select a registered component.
        """
        default_config = None if default is None else self.to_config(default)
        return choice_field(self, default_config, **field_kwargs)


def all_registries() -> tuple[Registry[Any], ...]:
    """Return every ``Registry`` instance, in creation order.

    Returns
    -------
    tuple[Registry, ...]
        All registries created in this process. A registry of a subpackage
        is included only after that subpackage is imported.
    """
    return tuple(_REGISTRIES)


__all__ = [
    "Registry",
    "all_registries",
]
