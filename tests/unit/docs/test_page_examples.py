"""Run the Python examples of each documentation page, as a reader does.

Each page of the site navigation, and the README, runs in a new process
and an empty working directory. The fenced ``python`` blocks of a page run
in order in one namespace. Thus a page must make its own example data (in
its collapsed "Make example data" block) before an example uses it.

A block that cannot run on synthetic data has the line
``<!-- no-run: reason -->`` directly above its fence. The test skips it.

The pages in ``HOWTO_PAGES`` of ``test_howto_examples.py`` are not run
here: that test runs them and also validates their YAML blocks.

Each fenced ``yaml`` block of a page that is a full config (it has a
``modality:`` line) must also validate with the config model of the CLI.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from osipy.cli.config import PipelineConfig
from tests.unit.docs.test_howto_examples import HOWTO_PAGES

REPO_ROOT = Path(__file__).resolve().parents[3]

_NAV_PAGE = re.compile(r"^\s*-\s*(?:[^:\n]+:\s*)?([\w./-]+\.md)\s*$", re.MULTILINE)
_OPEN = re.compile(r"^(?P<indent>[ \t]*)(?P<fence>`{3,})(?P<lang>\w*)")

_CHILD = """
import json, sys
import matplotlib
matplotlib.use("Agg")
for block in json.load(open(sys.argv[1], encoding="utf-8")):
    try:
        exec(compile(block["code"], f"<line {block['line']}>", "exec"), globals())
    except BaseException as error:
        sys.exit(f"block at line {block['line']}: {type(error).__name__}: {error}")
"""


def nav_pages() -> list[str]:
    """Return the Markdown pages of the site navigation, and the README."""
    config = (REPO_ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    nav = config[config.index("\nnav:") :]
    pages = ["README.md"]
    for name in _NAV_PAGE.findall(nav):
        page = f"docs/{name}"
        if page not in pages and (REPO_ROOT / page).exists():
            pages.append(page)
    return pages


def python_blocks(text: str) -> list[dict[str, object]]:
    """Return the runnable ``python`` blocks of a page, with their line numbers."""
    return fenced_blocks(text, ("python", "py"))


def fenced_blocks(text: str, languages: tuple[str, ...]) -> list[dict[str, object]]:
    """Return the fenced blocks of the languages that have no ``no-run`` comment."""
    lines = text.splitlines()
    blocks: list[dict[str, object]] = []
    last_text = ""
    index = 0
    while index < len(lines):
        match = _OPEN.match(lines[index])
        if match is None:
            if lines[index].strip():
                last_text = lines[index].strip()
            index += 1
            continue
        indent, fence = match["indent"], match["fence"]
        end = index + 1
        while end < len(lines) and lines[end].strip() != fence:
            end += 1
        body = [line.removeprefix(indent) for line in lines[index + 1 : end]]
        if match["lang"] in languages and not last_text.startswith("<!-- no-run"):
            blocks.append({"line": index + 1, "code": "\n".join(body)})
        last_text = fence
        index = end + 1
    return blocks


PAGES = [page for page in nav_pages() if page not in HOWTO_PAGES]


def test_python_blocks_skips_a_no_run_block():
    """A fence below a ``no-run`` comment is not an example to run."""
    text = (
        "```python\na = 1\n```\n\n"
        "<!-- no-run: needs a DICOM folder -->\n```python\nb = 2\n```\n\n"
        '??? example "Data"\n\n    ```python\n    c = 3\n    ```\n'
    )
    assert [block["code"] for block in python_blocks(text)] == ["a = 1", "c = 3"]


def test_the_navigation_has_pages():
    """The page list is not empty, so the test below runs real pages."""
    assert "docs/tutorials/getting-started.md" in PAGES
    assert len(PAGES) > 20


@pytest.mark.slow
@pytest.mark.parametrize("page", PAGES)
def test_page_examples_run(page: str, tmp_path: Path):
    """The Python blocks of the page run in order in an empty directory."""
    blocks = python_blocks((REPO_ROOT / page).read_text(encoding="utf-8"))
    if not blocks:
        pytest.skip("the page has no Python example to run")
    block_file = tmp_path / "_blocks.json"
    block_file.write_text(json.dumps(blocks), encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()
    result = subprocess.run(
        [sys.executable, "-c", _CHILD, str(block_file)],
        cwd=work,
        env={**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"},
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=900,
        check=False,
    )
    assert result.returncode == 0, f"{page}: {result.stderr.strip()[-600:]}"


@pytest.mark.parametrize("page", PAGES)
def test_page_configs_are_valid(page: str):
    """Each full YAML config of the page validates with the CLI config model."""
    text = (REPO_ROOT / page).read_text(encoding="utf-8")
    for block in fenced_blocks(text, ("yaml", "yml")):
        code = str(block["code"])
        if re.search(r"^modality:", code, re.MULTILINE):
            try:
                PipelineConfig(**yaml.safe_load(code)).get_modality_config()
            except Exception as error:
                pytest.fail(f"{page} line {block['line']}: {error}")
