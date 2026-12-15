"""Base class and parameter container for IVIM signal models.

An IVIM signal model predicts the diffusion-weighted signal at a set of
b-values from its parameters. The b-values come from the data. A model
holds only its tunable options.

References
----------
.. [1] Le Bihan D et al. (1988). Separation of diffusion and perfusion
   in intravoxel incoherent motion MR imaging. Radiology 168(2):497-505.
   doi:10.1148/radiology.168.2.3393671. PMID 3393671.
"""

from abc import abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from osipy.common.backend.array_module import get_array_module
from osipy.common.checks import is_finite_number
from osipy.common.exceptions import DataValidationError
from osipy.common.models.base import BaseSignalModel

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


def check_b_threshold(b_threshold: object) -> None:
    """Check a b-value threshold.

    Parameters
    ----------
    b_threshold : object
        Threshold in s/mm^2.

    Raises
    ------
    DataValidationError
        If ``b_threshold`` is not a finite number above 0.
    """
    if not is_finite_number(b_threshold) or float(b_threshold) <= 0:
        msg = f"b_threshold must be a finite number above 0, got {b_threshold!r}"
        raise DataValidationError(msg)


@dataclass
class IVIMParams:
    """Parameters for IVIM model.

    All diffusion parameters are stored in SI-consistent units (mm^2/s).

    Attributes
    ----------
    s0 : float
        Signal intensity at b=0 (arbitrary units).
    d : float
        Tissue diffusion coefficient (D) in mm^2/s.
        Typical range: 0.5e-3 to 2.0e-3 mm^2/s.
    d_star : float
        Pseudo-diffusion coefficient (D*) in mm^2/s.
        Represents perfusion contribution.
        Typical range: 5e-3 to 20e-3 mm^2/s (much higher than D).
    f : float
        Perfusion fraction (f), dimensionless [0, 1].
        Fraction of signal from perfusion compartment.
        Typical range: 0.05-0.30.

    References
    ----------
    .. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
    """

    s0: float = 1.0
    d: float = 1.0e-3  # mm^2/s
    d_star: float = 10.0e-3  # mm^2/s
    f: float = 0.1


class IVIMModel(BaseSignalModel):
    """Abstract base class for IVIM models."""

    def predict(
        self,
        b_values: "NDArray[np.floating[Any]]",
        params: "Any",
        xp: Any = None,
    ) -> "NDArray[np.floating[Any]]":
        """Predict signal at given b-values.

        Accepts both dict/dataclass and array parameters transparently.

        Parameters
        ----------
        b_values : NDArray[np.floating]
            Diffusion weighting values in s/mm².
        params : NDArray or dict or IVIMParams
            Parameter array ``(n_params,)`` / ``(n_params, n_voxels)``,
            or a dict / dataclass that will be converted automatically.
        xp : module, optional
            Array module (numpy or cupy). Inferred from *b_values* when omitted.

        Returns
        -------
        NDArray[np.floating]
            Predicted signal intensity.
        """
        if xp is None:
            xp = get_array_module(b_values)
        if not hasattr(params, "ndim"):
            params = xp.asarray(self.params_to_array(params), dtype=xp.float64)
        return self._predict(b_values, params, xp)

    @abstractmethod
    def _predict(
        self,
        b_values: "NDArray[np.floating[Any]]",
        params: "NDArray[np.floating[Any]]",
        xp: Any,
    ) -> "NDArray[np.floating[Any]]":
        """Core prediction — model implementers override this.

        Uses ``xp`` operations for both single-voxel and batch
        prediction via broadcasting.

        ``b_values`` is in s/mm², shape ``(n_b,)`` for single voxel and
        ``(n_b, 1)`` for batch. ``params`` has shape ``(n_params,)`` for single
        voxel and ``(n_params, n_voxels)`` for batch.
        """
        ...

    def predict_batch(
        self,
        b_values: "NDArray[np.floating[Any]]",
        params_batch: "NDArray[np.floating[Any]]",
        xp: Any,
    ) -> "NDArray[np.floating[Any]]":
        """Predict signal for multiple voxels simultaneously.

        Reshapes *b_values* to a column vector and delegates to
        :meth:`_predict`, which handles broadcasting.

        Parameters
        ----------
        b_values : NDArray[np.floating]
            b-values in s/mm², shape (n_b,).
        params_batch : NDArray[np.floating]
            Parameter values, shape (n_params, n_voxels).
        xp : module
            Array module (numpy or cupy).

        Returns
        -------
        NDArray[np.floating]
            Predicted signal, shape (n_b, n_voxels).
        """
        b_col = b_values[:, xp.newaxis]  # (n_b, 1)
        return self._predict(b_col, params_batch, xp)


__all__ = ["IVIMModel", "IVIMParams", "check_b_threshold"]
