"""Run the Python examples of the how-to pages and validate their YAML blocks.

Each page in ``HOWTO_PAGES`` must contain one or more fenced ``python``
blocks. The blocks of a page run in order in one fresh namespace. Then each
fenced ``yaml`` block of the page that is a full config (it has a
``modality:`` line) is validated with the config model of the CLI, in the
same process. Thus a YAML block can select a component that a Python block
of the page registers.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from osipy.cli.config import PipelineConfig
from osipy.common.registry import all_registries

REPO_ROOT = Path(__file__).resolve().parents[3]

# Add a how-to page here when its examples are complete and runnable.
HOWTO_PAGES = [
    "docs/how-to/add-fitter.md",
    "docs/how-to/add-asl-quantification-model.md",
    "docs/how-to/add-pharmacokinetic-model.md",
    "docs/how-to/add-ivim-component.md",
    "docs/how-to/add-dsc-component.md",
]

_FENCE = re.compile(
    r"^(?P<indent>[ \t]*)```(?P<lang>\w+)[^\n]*\n(?P<body>.*?)^(?P=indent)```[ \t]*$",
    re.DOTALL | re.MULTILINE,
)
_MODALITY = re.compile(r"^modality:", re.MULTILINE)


def extract_blocks(text: str, lang: str) -> list[str]:
    """Return the content of each fenced block of a language, without its indent."""
    blocks = []
    for match in _FENCE.finditer(text):
        if match.group("lang") != lang:
            continue
        indent = match.group("indent")
        lines = match.group("body").splitlines()
        blocks.append(
            "\n".join(line.removeprefix(indent) for line in lines) + "\n",
        )
    return blocks


def extract_python_blocks(text: str) -> list[str]:
    """Return the content of each fenced ``python`` block, without its indent."""
    return extract_blocks(text, "python")


def extract_config_blocks(text: str) -> list[str]:
    """Return each fenced ``yaml`` block that is a full config of the CLI."""
    return [block for block in extract_blocks(text, "yaml") if _MODALITY.search(block)]


@pytest.fixture
def restore_registries():
    """Remove the components that an example registers."""
    saved = [(reg, dict(reg._classes), dict(reg._configs)) for reg in all_registries()]
    yield
    for reg, classes, configs in saved:
        reg._classes.clear()
        reg._classes.update(classes)
        reg._configs.clear()
        reg._configs.update(configs)


def test_extract_python_blocks():
    text = (
        "Text\n\n```python\na = 1\n```\n\n```yaml\nb: 2\n```\n\n"
        '!!! example "Indented"\n\n    ```python\n    c = a + 1\n    ```\n'
    )
    assert extract_python_blocks(text) == ["a = 1\n", "c = a + 1\n"]


def test_extract_config_blocks():
    text = (
        "```yaml\nb: 2\n```\n\n```python\nmodality = 1\n```\n\n"
        "```yaml\nmodality: dce\npipeline:\n  model: tofts\n```\n\n"
        '??? example "Indented"\n\n    ```yaml\n    modality: asl\n    ```\n'
    )
    assert extract_config_blocks(text) == [
        "modality: dce\npipeline:\n  model: tofts\n",
        "modality: asl\n",
    ]


def test_each_howto_page_has_a_config_block():
    for page in HOWTO_PAGES:
        text = (REPO_ROOT / page).read_text(encoding="utf-8")
        assert extract_config_blocks(text), f"{page} has no YAML config block"


@pytest.mark.parametrize("page", HOWTO_PAGES)
@pytest.mark.usefixtures("restore_registries")
def test_howto_examples_run(page):
    text = (REPO_ROOT / page).read_text(encoding="utf-8")
    blocks = extract_python_blocks(text)
    assert blocks, f"{page} has no python block"

    namespace: dict[str, object] = {"__name__": "__howto__"}
    for index, block in enumerate(blocks):
        try:
            code = compile(block, f"{page}[block {index}]", "exec", dont_inherit=True)
            exec(code, namespace)
        except Exception as exc:
            pytest.fail(
                f"{page}, python block {index} raised {type(exc).__name__}: {exc}"
            )

    # The YAML blocks select the components that the Python blocks registered.
    for index, block in enumerate(extract_config_blocks(text)):
        try:
            PipelineConfig(**yaml.safe_load(block)).get_modality_config()
        except Exception as exc:
            pytest.fail(
                f"{page}, yaml config block {index} raised {type(exc).__name__}: {exc}"
            )


def test_yaml_blocks_need_the_components_of_the_page():
    """A YAML block that selects an example component is not valid without it."""
    page = HOWTO_PAGES[0]
    block = extract_config_blocks((REPO_ROOT / page).read_text(encoding="utf-8"))[0]
    assert "example_" in block
    with pytest.raises(ValueError, match="example_"):
        PipelineConfig(**yaml.safe_load(block)).get_modality_config()
