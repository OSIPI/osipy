"""Tests for the generated YAML configuration reference page.

``docs/gen_config_docs.py`` makes the page ``reference/cli-config.md`` from
the config models and the registries.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest
import yaml

from osipy.cli.config import PipelineConfig, dump_defaults

pytest.importorskip("mkdocs_gen_files")

REPO_ROOT = Path(__file__).resolve().parents[3]

_HEADING = re.compile(r"^(#+) (?P<text>.*?)(?: \{ #(?P<anchor>[\w-]+) \})?$")
_LINK = re.compile(r"\]\(#(?P<anchor>[^)]+)\)")
# A cell separator: a ``|`` that is not escaped and not in a code span.
_CELL = re.compile(r"((?:`[^`]*`|\\.|[^|`\\])*)\|")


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


def _cells(line: str) -> list[str]:
    """Return the cells of a table row, split as the table parser splits them."""
    assert line.startswith("|")
    assert line.endswith("|")
    return [cell.strip() for cell in _CELL.findall(line[1:])]


def _rows(section: list[str]) -> list[dict[str, str]]:
    """Return the field rows of the table of a section: column name to cell."""
    lines = [line for line in section if line.startswith("|")]
    header = _cells(lines[0])
    return [dict(zip(header, _cells(line), strict=True)) for line in lines[2:]]


def _default_of(section: list[str], field: str) -> str:
    """Return the Default cell of a field row of a table."""
    for row in _rows(section):
        if row["Field"] == f"`{field}`":
            return row["Default"]
    raise AssertionError(f"no row for {field}")


def test_opening_names_the_cli_commands(page):
    opening = page.split("\n## ", 1)[0]
    assert "`osipy --dump-defaults <modality>`" in opening
    assert "`osipy --validate <file>`" in opening


@pytest.mark.parametrize("modality", ["dce", "dsc", "asl", "ivim"])
def test_each_modality_has_its_default_config(page, modality):
    start = page.index(f'??? example "Default {modality.upper()} config"')
    body = page[start:].split("    ```yaml\n", 1)[1].split("\n    ```", 1)[0]
    text = "\n".join(line.removeprefix("    ") for line in body.splitlines())
    assert text == "\n".join(
        line.rstrip() for line in dump_defaults(modality).splitlines()
    )
    config = PipelineConfig(**yaml.safe_load(text))
    assert config.modality == modality
    config.get_modality_config()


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


def test_each_row_has_the_cells_of_the_header(generator, page):
    """A ``|`` in a cell is escaped, so a cell does not move to a different column."""
    md = pytest.importorskip("markdown")
    tables = 0
    lines = page.splitlines()
    for index, line in enumerate(lines):
        if not line.startswith("|") or lines[index - 1].startswith("|"):
            continue
        tables += 1
        header = _cells(line)
        assert header == ["Field", "Type", "Default", "Valid values", "Description"]
        end = index
        while end < len(lines) and lines[end].startswith("|"):
            assert len(_cells(lines[end])) == len(header), lines[end]
            end += 1
        # The Markdown table parser gives the same number of cells.
        html = md.markdown("\n".join(lines[index:end]), extensions=["tables"])
        for row in re.findall(r"<tr>(.*?)</tr>", html, flags=re.DOTALL):
            assert len(re.findall(r"<t[dh]", row)) == len(header), row
    assert tables > 50


def _selection_rows(generator):
    """Yield (anchor, field name, default config) of each selection field row."""
    from osipy.cli.config import _MODALITY_PIPELINE_MODELS
    from osipy.common.registry_choice import registry_choice_of

    for modality, parent in _MODALITY_PIPELINE_MODELS.items():
        for model, heading, _level in generator._headings(parent):
            for name, field in model.model_fields.items():
                if registry_choice_of(field) is not None:
                    anchor = generator._heading_to_anchor(heading)
                    yield anchor, name, generator._field_default(field)
        tables, _links = generator._modality_component_tables(parent, modality)
        for table in tables:
            for name, field in table.model.model_fields.items():
                if registry_choice_of(field) is not None:
                    yield table.anchor, name, getattr(table.defaults, name)


def test_default_of_a_selection_is_the_registry_name(generator, page):
    """The Default cell of a selection field shows the default registry name."""
    sections = _sections(generator, page)
    rows = list(_selection_rows(generator))
    assert len(rows) >= 17
    for anchor, name, default in rows:
        cell = _default_of(sections[anchor], name)
        match = re.fullmatch(r"\[`(?P<name>[^`]+)`\]\(#(?P<anchor>[^)]+)\)", cell)
        assert match is not None, (anchor, name, cell)
        assert match["name"] == default.method, (anchor, name, cell)
        assert match["anchor"] in sections


def test_top_level_selection_defaults(generator, page):
    """Spot check against the registry choices of the CLI schema."""
    sections = _sections(generator, page)
    dce = sections["pipeline-dcepipelineyaml"]
    assert _default_of(dce, "model").startswith("[`extended_tofts`]")
    assert _default_of(dce, "aif").startswith("[`population`]")
    assert _default_of(sections["pipeline-ivimpipelineyaml"], "fitting").startswith(
        "[`segmented`]"
    )
    assert _default_of(sections["dce-pipeline-aif-population"], "model").startswith(
        "[`parker`]"
    )


def test_each_field_has_a_description(generator, page):
    sections = _sections(generator, page)
    for anchor, lines in sections.items():
        if not any(line.startswith("|") for line in lines):
            continue
        for row in _rows(lines):
            assert row["Description"], (anchor, row["Field"])


def test_literal_and_enum_fields_show_their_values(generator, page):
    """A ``Literal`` or ``Enum`` option of a component lists its values."""
    sections = _sections(generator, page)
    vfa = {row["Field"]: row for row in _rows(sections["dce-pipeline-t1_mapping-vfa"])}
    assert vfa["`fit_method`"]["Type"] == "string"
    assert vfa["`fit_method`"]["Valid values"] == "`linear`, `nonlinear`"
    acquisition = {
        row["Field"]: row
        for row in _rows(sections["pipelineacquisition-aslacquisitionyaml"])
    }
    labeling = acquisition["`labeling_type`"]
    assert labeling["Default"] == '`"pcasl"`'
    assert "`pcasl`" in labeling["Valid values"]
    assert "`pasl`" in labeling["Valid values"]
    # A union type stays in one cell.
    assert acquisition["`pld`"]["Type"] == r"number \| list of numbers"
    assert acquisition["`pld`"]["Default"] == "`1800.0`"


def test_markdown_characters_in_a_description_are_escaped(generator, page):
    """A ``*`` in a description stays a character and does not start emphasis.

    The check is for the table rows. A code block shows the text as it is.
    """
    table_rows = [line for line in page.splitlines() if line.startswith("|")]
    rows = [line for line in table_rows if "T2* of calibration tissue" in line]
    assert not rows
    escaped = [line for line in table_rows if r"T2\* of calibration" in line]
    assert escaped
