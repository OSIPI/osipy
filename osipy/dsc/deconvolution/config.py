"""Config models for DSC deconvolution methods.

Each deconvolution method declares its tunable knobs as a
:class:`~osipy.common.config.MethodConfig`. These compose into a discriminated
union for the CLI config, and :func:`make_deconvolver` builds the corresponding
fitter from a config instance or a method name.

References
----------
.. [1] Ostergaard L et al. MRM 1996;36(5):715-725.
.. [2] Wu O et al. MRM 2003;50(1):164-174.
.. [3] Calamante F et al. MRM 2003;50(6):1237-1247.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from osipy.common.config import MethodConfig, construct_from_config
from osipy.common.exceptions import DataValidationError
from osipy.common.fitting.registry import FITTER_REGISTRY

# Registers the DSC fitters in FITTER_REGISTRY.
from osipy.dsc.deconvolution import svd_fitters as _svd_fitters  # noqa: F401


class SSVDConfig(MethodConfig):
    """Standard truncated-SVD deconvolution (single global threshold)."""

    method: Literal["sSVD"] = "sSVD"
    threshold: float = Field(
        0.2, gt=0.0, lt=1.0, description="SVD truncation threshold (fraction of max)"
    )


class CSVDConfig(MethodConfig):
    """Block-circulant SVD deconvolution (delay-insensitive)."""

    method: Literal["cSVD"] = "cSVD"
    threshold: float = Field(
        0.2, gt=0.0, lt=1.0, description="SVD truncation threshold (fraction of max)"
    )


class OSVDConfig(MethodConfig):
    """Oscillation-index SVD deconvolution (per-voxel adaptive threshold)."""

    method: Literal["oSVD"] = "oSVD"
    oscillation_index: float = Field(
        0.035, gt=0.0, description="target oscillation index (Wu et al. 2003)"
    )
    default_threshold: float = Field(
        0.2, gt=0.0, lt=1.0, description="fallback truncation threshold"
    )


class TikhonovConfig(MethodConfig):
    """Tikhonov deconvolution, lambda chosen per voxel by the L-curve."""

    method: Literal["Tikhonov"] = "Tikhonov"


#: name -> config model (source for the discriminated union)
DECONVOLVER_CONFIGS: dict[str, type[MethodConfig]] = {
    "sSVD": SSVDConfig,
    "cSVD": CSVDConfig,
    "oSVD": OSVDConfig,
    "Tikhonov": TikhonovConfig,
}

#: name -> fitter class, taken from FITTER_REGISTRY so the names cannot drift
DECONVOLVER_REGISTRY: dict[str, type] = {
    name: FITTER_REGISTRY[name] for name in DECONVOLVER_CONFIGS
}


def make_deconvolver(spec: str | MethodConfig) -> Any:
    """Build a deconvolution fitter from a method name or a config.

    Parameters
    ----------
    spec : str or MethodConfig
        A method name (``"sSVD"``, ``"cSVD"``, ``"oSVD"``, ``"Tikhonov"``),
        which uses that method's defaults, or a config such as
        ``CSVDConfig(threshold=0.1)``.

    Returns
    -------
    BaseFitter
        The fitter, carrying the config's parameters.

    Raises
    ------
    DataValidationError
        If the name is not a known method.
    """
    if isinstance(spec, str):
        if spec not in DECONVOLVER_CONFIGS:
            valid = ", ".join(sorted(DECONVOLVER_CONFIGS))
            msg = f"Unknown deconvolution method '{spec}'. Valid: {valid}"
            raise DataValidationError(msg)
        spec = DECONVOLVER_CONFIGS[spec]()
    return construct_from_config(DECONVOLVER_REGISTRY, spec)


__all__ = [
    "DECONVOLVER_CONFIGS",
    "DECONVOLVER_REGISTRY",
    "CSVDConfig",
    "OSVDConfig",
    "SSVDConfig",
    "TikhonovConfig",
    "make_deconvolver",
]
