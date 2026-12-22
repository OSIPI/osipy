"""Tests of the top-level ``osipy`` namespace."""

from __future__ import annotations

import subprocess
import sys


def test_subpackages_available_after_import_osipy() -> None:
    """``import osipy`` alone gives access to each subpackage.

    Runs in a new interpreter: in the test process the subpackages are already
    imported by other tests, which would hide a missing lazy import.
    """
    code = (
        "import osipy\n"
        "for name in ('asl', 'common', 'dce', 'dsc', 'ivim', 'pipeline'):\n"
        "    getattr(osipy, name)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
