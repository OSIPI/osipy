"""Tests for the griffe extension that renders reST citations.

``docs/griffe_rst_references.py`` changes the ``.. [1]`` citations of a
References section into a Markdown numbered list for the API reference.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("griffe")

REPO_ROOT = Path(__file__).resolve().parents[3]

DOCSTRING = """Summary line with https://example.org/not-a-citation.

References
----------
.. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
.. [2] Tofts PS, Kermode AG. MRM 1991;17(2):357-367.
       doi:10.1002/mrm.1910170208 (see https://example.org/a).

Examples
--------
>>> url = "https://example.org/code"
"""


@pytest.fixture(scope="module")
def extension():
    """Load ``docs/griffe_rst_references.py`` as a module."""
    spec = importlib.util.spec_from_file_location(
        "griffe_rst_references", REPO_ROOT / "docs" / "griffe_rst_references.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_citations_become_a_numbered_list(extension):
    lines = extension.convert_citations(DOCSTRING).split("\n")
    assert lines[4] == "1. OSIPI CAPLEX, <https://osipi.github.io/OSIPI_CAPLEX/>"
    assert lines[5] == "2. Tofts PS, Kermode AG. MRM 1991;17(2):357-367."
    # A continuation line keeps its text. The period after a URL stays out.
    assert lines[6] == (
        "       doi:10.1002/mrm.1910170208 (see <https://example.org/a>)."
    )


def test_text_that_is_not_a_citation_does_not_change(extension):
    before = DOCSTRING.split("\n")
    after = extension.convert_citations(DOCSTRING).split("\n")
    assert len(after) == len(before)
    assert after[:4] == before[:4]
    assert after[7:] == before[7:]


def test_conversion_is_idempotent(extension):
    once = extension.convert_citations(DOCSTRING)
    assert extension.convert_citations(once) == once


def test_docstring_without_citation_is_returned_unchanged(extension):
    text = "Summary.\n\nNotes\n-----\nSee https://example.org/page.\n"
    assert extension.convert_citations(text) == text


def test_mkdocs_loads_the_extension():
    """The API reference shows raw citations if ``mkdocs.yml`` drops the line."""
    config = (REPO_ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    assert "- docs/griffe_rst_references.py" in config
