"""Tests for the generated YAML configuration reference page.

``docs/gen_config_docs.py`` makes the page ``reference/cli-config.md`` from
the config models and the registries.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

pytest.importorskip("mkdocs_gen_files")

REPO_ROOT = Path(__file__).resolve().parents[3]

_HEADING = re.compile(r"^(#+) (?P<text>.*?)(?: \{ #(?P<anchor>[\w-]+) \})?$")
_LINK = re.compile(r"\]\(#(?P<anchor>[^)]+)\)")


@pytest.fixture(scope="module")
def generator():
    """Load ``docs/gen_config_docs.py`` as a module."""
    spec = importlib.util.spec_from_file_location(
        "gen_config_docs", REPO_ROOT / "docs" / "gen_config_docs.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def page(generator) -> str:
    return str(generator.generate())


def _sections(generator, page: str) -> dict[str, list[str]]:
    """Return the lines of each section of the page, with the anchor as the key."""
    sections: dict[str, list[str]] = {}
    current: list[str] = []
    for line in page.splitlines():
        match = _HEADING.match(line)
        if match is None:
            current.append(line)
            continue
        anchor = match["anchor"] or generator._heading_to_anchor(match["text"])
        assert anchor not in sections, f"anchor {anchor!r} occurs two times"
        current = sections.setdefault(anchor, [])
    return sections


def _default_of(section: list[str], field: str) -> str:
    """Return the Default cell of a field row of a table."""
    for line in section:
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if cells[0] == f"`{field}`":
            return cells[-2]
    raise AssertionError(f"no row for {field}")


def test_anchors_are_unique(generator, page):
    # ``_sections`` fails on an anchor that occurs two times.
    sections = _sections(generator, page)
    assert len(sections) > 50


def test_headings_with_the_same_text_have_different_anchors(generator, page):
    """DCE and IVIM both have a ``pipeline.model`` and a ``fitting.fitter`` block."""
    sections = _sections(generator, page)
    for anchor in (
        "dce-pipeline-model-tofts",
        "ivim-pipeline-model-simplified",
        "dce-pipeline-fitting-fitter-lm",
        "asl-pipeline-quantification-fitter-lm",
        "ivim-pipeline-fitting-fitter-bayesian",
    ):
        assert anchor in sections


def test_dsc_blocks_have_a_table_for_each_method(generator, page):
    """Each DSC leakage and deconvolution method has a table with its options."""
    sections = _sections(generator, page)
    assert _default_of(sections["dsc-pipeline-leakage-bsw"], "use_t1_correction") == (
        "true"
    )
    assert "dsc-pipeline-leakage-none" in sections
    assert _default_of(sections["dsc-pipeline-deconvolution-ssvd"], "threshold") == (
        "`0.2`"
    )
    assert _default_of(sections["dsc-pipeline-deconvolution-csvd"], "threshold") == (
        "`0.2`"
    )
    osvd = sections["dsc-pipeline-deconvolution-osvd"]
    assert _default_of(osvd, "oscillation_index") == "`0.035`"
    assert _default_of(osvd, "default_threshold") == "`0.2`"
    assert _default_of(sections["dsc-pipeline-deconvolution-tikhonov"], "lambda_") == (
        "`0.1`"
    )
    acquisition = sections["pipelineacquisition-dscacquisitionyaml"]
    assert _default_of(acquisition, "te") == "`30.0`"
    assert _default_of(acquisition, "baseline_frames") == "`10`"


def test_each_link_has_a_target(generator, page):
    sections = _sections(generator, page)
    links = {match["anchor"] for match in _LINK.finditer(page)}
    assert links
    assert links <= set(sections), sorted(links - set(sections))


def test_links_of_a_selection_stay_in_the_modality(generator, page):
    """A selection field links to the tables of its own modality."""
    sections = _sections(generator, page)
    for anchor, lines in sections.items():
        modality = anchor.split("-")[0]
        if modality not in ("dce", "dsc", "asl", "ivim"):
            continue
        for match in _LINK.finditer("\n".join(lines)):
            assert match["anchor"].startswith(f"{modality}-"), (anchor, match["anchor"])


def test_ivim_nested_fitter_shows_the_defaults_of_the_fitting_method(generator, page):
    sections = _sections(generator, page)
    for method in ("segmented", "full"):
        parent = "\n".join(sections[f"ivim-pipeline-fitting-{method}"])
        assert "(#ivim-pipeline-fitting-fitter-lm-for-full-segmented)" in parent
    lm = sections["ivim-pipeline-fitting-fitter-lm-for-full-segmented"]
    assert _default_of(lm, "max_iterations") == "`500`"
    assert _default_of(lm, "tolerance") == "`1e-06`"

    parent = "\n".join(sections["ivim-pipeline-fitting-bayesian"])
    assert "(#ivim-pipeline-fitting-fitter-lm-for-bayesian)" in parent
    stage_1 = sections["ivim-pipeline-fitting-fitter-lm-for-bayesian"]
    assert _default_of(stage_1, "max_iterations") == "`100`"


def test_dce_look_locker_nested_fitter_shows_its_tolerance(generator, page):
    sections = _sections(generator, page)
    parent = "\n".join(sections["dce-pipeline-t1_mapping-look_locker"])
    assert "(#dce-pipeline-t1_mapping-fitter-lm-for-look_locker)" in parent
    look_locker = sections["dce-pipeline-t1_mapping-fitter-lm-for-look_locker"]
    assert _default_of(look_locker, "tolerance") == "`1e-08`"
    vfa = sections["dce-pipeline-t1_mapping-fitter-lm-for-vfa"]
    assert _default_of(vfa, "tolerance") == "`1e-06`"


def test_one_table_when_the_defaults_are_equal(generator, page):
    """A nested block with one set of defaults has one table."""
    sections = _sections(generator, page)
    assert "asl-pipeline-quantification-fitter-lm" in sections
    assert "dce-pipeline-fitting-fitter-lm" in sections
    assert not [a for a in sections if a.startswith("asl-") and "-for-" in a]
    bayesian = [a for a in sections if a.startswith("ivim-pipeline-fitting-fitter-b")]
    assert bayesian == ["ivim-pipeline-fitting-fitter-bayesian"]
