"""Base class of the component configuration models.

Each component that a user can select (a fitter, a pharmacokinetic model, a
deconvolution method, ...) has a ``MethodConfig``. The config has the
``method`` field, which holds the registry name of the component, and one
field for each option of the component. The config fields are the keyword
parameters of the component constructor, with equal defaults.

A ``Registry`` (``osipy.common.registry``) stores each component with its
config. ``registry.to_config(name_or_config)`` returns the config instance,
and ``registry.create(name_or_config)`` returns the component.

Example
-------
>>> from osipy.common.fitting import FITTERS, LMFitterConfig
>>> fitter = FITTERS.create("lm")
>>> fitter = FITTERS.create(LMFitterConfig(max_iterations=50))
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

METHOD_KEY = "method"


class MethodConfig(BaseModel):
    """Base class for the configuration model of a component.

    A subclass sets the ``method`` field to a ``Literal`` of its registry
    name. Then it lists the options of the component as pydantic fields::

        class OSVDConfig(MethodConfig):
            method: Literal["oSVD"] = "oSVD"
            oscillation_index: float = Field(default=0.035, gt=0.0)

    The config rejects a key that is not a field (``extra="forbid"``). Thus a
    typing error in a YAML file gives a validation error.

    A config instance is immutable (``frozen=True``). A default config
    instance can thus be shared between component instances. To change a
    value, build a new instance, for example with
    ``config.model_copy(update={...})``.

    Attributes
    ----------
    method : str
        Registry name of the component that this config selects.
    """

    model_config = {"extra": "forbid", "frozen": True}

    method: str


def option_values(config: MethodConfig) -> dict[str, Any]:
    """Return the option values of a config.

    Parameters
    ----------
    config : MethodConfig
        A config instance.

    Returns
    -------
    dict[str, Any]
        Each field name other than ``method``, with its value. A nested
        config object is not converted.
    """
    return {
        field: getattr(config, field)
        for field in type(config).model_fields
        if field != METHOD_KEY
    }


__all__ = [
    "METHOD_KEY",
    "MethodConfig",
    "option_values",
]
