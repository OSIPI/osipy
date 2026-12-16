"""Golden-output regression test.

Each case calls the public API on synthetic data. The test compares the
result with a baseline that ``tests/regression/capture.py`` wrote from a git
ref or from the working tree. The baseline is not in the repository. Without
a baseline, the tests of that backend are skipped.

Use it when a change must not change results::

    python -m tests.regression.capture --ref main
    pytest tests/regression

The comparison is bitwise on the CPU and on the GPU. Capture the GPU baseline
on the machine that runs the test.
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.regression import baseline
from tests.regression.cases import Case, all_cases, run_case

pytestmark = pytest.mark.regression

CASES = all_cases()
HOW_TO = "Capture one with: python -m tests.regression.capture [--ref <git ref>]"


def _manifest(backend: str) -> dict[str, Any]:
    """Return the manifest of the baseline, or skip the test."""
    manifest = baseline.read_manifest(baseline.baseline_dir(backend))
    if manifest is None:
        option = " --backend gpu" if backend == "gpu" else ""
        pytest.skip(f"No {backend} regression baseline. {HOW_TO}{option}")
    return manifest


@pytest.fixture(params=baseline.BACKENDS)
def backend(request: pytest.FixtureRequest) -> Any:
    """Select the backend for one test and restore the old one after it."""
    from osipy.common.backend.config import get_backend, is_gpu_available
    from osipy.common.backend.config import set_backend as osipy_set_backend

    name: str = request.param
    _manifest(name)
    if name == "gpu" and not is_gpu_available():
        pytest.skip("The GPU backend is not available")
    previous = get_backend()
    baseline.set_backend(name)
    yield name
    osipy_set_backend(previous)


@pytest.mark.parametrize("case", CASES, ids=[case.id for case in CASES])
def test_output_is_identical_to_the_baseline(case: Case, backend: str) -> None:
    manifest = _manifest(backend)
    source = manifest.get("source", "unknown source")
    if case.id not in manifest["cases"]:
        pytest.skip(f"Case is not in the baseline from {source} (new case)")

    arrays, error = run_case(case)

    expected_error = manifest["errors"].get(case.id)
    if expected_error is not None or error is not None:
        assert error == expected_error, (
            f"{case.id} on {backend}: the baseline from {source} gave "
            f"{expected_error or 'a result'}, now {error or 'a result'}"
        )
        return
    expected = baseline.read_case(baseline.baseline_dir(backend), case.id)
    problems = baseline.compare(expected, arrays)
    assert not problems, (
        f"{case.id} on {backend} differs from the baseline from {source}:\n  "
        + "\n  ".join(problems)
    )


def test_each_baseline_case_still_exists(backend: str) -> None:
    manifest = _manifest(backend)
    missing = sorted(set(manifest["cases"]) - {case.id for case in CASES})
    assert not missing, (
        f"The baseline from {manifest.get('source')} holds cases that do not "
        f"exist now: {missing}. If the removal is intended, capture a new baseline."
    )
