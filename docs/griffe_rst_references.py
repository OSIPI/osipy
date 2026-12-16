"""Griffe extension: render the reST citations of a References section.

The docstrings of osipy write the References section in the numpydoc form
(``.. [1] Author (year). Title.``). mkdocstrings renders a docstring as
Markdown, where that form is plain text. This extension changes each
citation into an item of a Markdown numbered list before the docstring is
parsed. It also changes a bare URL in a citation into a link. The text of
the citation does not change, and the source files do not change.

``mkdocs.yml`` loads this file in the ``extensions`` option of the
mkdocstrings Python handler.
"""

from __future__ import annotations

import re
from typing import Any

import griffe

# A citation line: indentation, ``.. [1]``, text.
_CITATION = re.compile(r"^(?P<indent>[ \t]*)\.\. \[(?P<number>\d+)\] (?P<text>.*)$")
# A bare URL. A period, comma, semicolon, colon or closing bracket at the
# end is not part of the URL.
_URL = re.compile(r"(?<![<(\[\w])(https?://[^\s<>]*[^\s<>.,;:)\]])")


def convert_citations(text: str) -> str:
    """Return ``text`` with each reST citation as a Markdown list item.

    A citation is a ``.. [n]`` line and the lines after it that have more
    indentation. Text that is not a citation is returned as it is.
    """
    lines = text.split("\n")
    indent: int | None = None  # indentation of the citation in progress
    for index, line in enumerate(lines):
        match = _CITATION.match(line)
        if match is not None:
            indent = len(match["indent"])
            lines[index] = f"{match['indent']}{match['number']}. {match['text']}"
        elif indent is not None and (
            not line.strip() or len(line) - len(line.lstrip()) <= indent
        ):
            indent = None
        if indent is not None:
            lines[index] = _URL.sub(r"<\1>", lines[index])
    return "\n".join(lines)


class RstReferences(griffe.Extension):
    """Change the reST citations of each docstring into a Markdown list."""

    def on_instance(self, *, obj: griffe.Object, **kwargs: Any) -> None:  # noqa: ARG002
        """Convert the docstring of ``obj`` when griffe creates the object."""
        if obj.docstring is not None:
            obj.docstring.value = convert_citations(obj.docstring.value)
