"""Run the Python examples of the how-to pages.

Each page in ``HOWTO_PAGES`` must contain one or more fenced ``python``
blocks. The blocks of a page run in order in one fresh namespace.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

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
    r"^(?P<indent>[ \t]*)```python[^\n]*\n(?P<body>.*?)^(?P=indent)```[ \t]*$",
    re.DOTALL | re.MULTILINE,
)


def extract_python_blocks(text: str) -> list[str]:
    """Return the content of each fenced ``python`` block, without its indent."""
    blocks = []
    for match in _FENCE.finditer(text):
        indent = match.group("indent")
        lines = match.group("body").splitlines()
        blocks.append(
            "\n".join(line.removeprefix(indent) for line in lines) + "\n",
        )
    return blocks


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
