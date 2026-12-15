"""Progress reports of the pipeline steps."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Generator


@contextmanager
def progress_step(
    progress_callback: Callable[[str, float], None] | None, name: str
) -> Generator[Callable[[float], None]]:
    """Report the start and the end of one pipeline step.

    The context reports the fraction 0.0 when the step starts and 1.0 when
    the step ends without an exception.

    Parameters
    ----------
    progress_callback : Callable[[str, float], None] | None
        Callback of the pipeline that receives the step name and the
        fraction of the step that is done. If None, there are no reports.
    name : str
        Name of the step.

    Yields
    ------
    Callable[[float], None]
        Callback for the progress inside the step. It sends the step name
        with each fraction to ``progress_callback``.
    """

    def report(fraction: float) -> None:
        if progress_callback:
            progress_callback(name, fraction)

    report(0.0)
    yield report
    report(1.0)


__all__ = ["progress_step"]
