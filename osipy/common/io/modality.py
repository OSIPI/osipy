"""Resolution of a modality name to a :class:`~osipy.common.types.Modality`."""

from osipy.common.exceptions import IOError as OsipyIOError
from osipy.common.types import Modality


def resolve_modality(modality: Modality | str | None) -> Modality | None:
    """Return the :class:`Modality` for a modality name.

    Parameters
    ----------
    modality : Modality | str | None
        A ``Modality``, or a name such as ``"DCE"``, ``"dce"`` or
        ``"DCE-MRI"``. The match ignores case and a ``-MRI`` suffix, and
        accepts the member name or the member value.

    Returns
    -------
    Modality | None
        The matching ``Modality``. None if ``modality`` is None.

    Raises
    ------
    IOError
        If no ``Modality`` matches the name.
    """
    if modality is None or isinstance(modality, Modality):
        return modality
    m = str(modality).upper().replace("-MRI", "")
    for candidate in Modality:
        if candidate.name == m or candidate.value.upper() == m:
            return candidate
    msg = f"Unknown modality: {modality}"
    raise OsipyIOError(msg)


__all__ = ["resolve_modality"]
