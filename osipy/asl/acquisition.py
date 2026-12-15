"""Check of the acquisition parameters for the ASL pipeline.

The acquisition class of ASL is ``osipy.common.types.ASLAcquisitionParams``.
It holds the values that the acquisition fixes: the labeling type, the
post-labeling delay, the labeling duration, the bolus duration and the
order of the label and control volumes. A quantification method reads these
values from it and holds only its assumed constants.
"""

from __future__ import annotations

from osipy.common.checks import check_instance
from osipy.common.types import ASLAcquisitionParams


def check_acquisition(acquisition: object) -> ASLAcquisitionParams:
    """Return ``acquisition`` if it is an ``ASLAcquisitionParams``.

    Parameters
    ----------
    acquisition : object
        Object to check.

    Returns
    -------
    ASLAcquisitionParams
        The same object.

    Raises
    ------
    DataValidationError
        If the object is not an ``ASLAcquisitionParams``.
    """
    return check_instance(
        acquisition, ASLAcquisitionParams, "ASL acquisition parameters"
    )


__all__ = ["check_acquisition"]
