"""Capture a baseline for the golden-output regression test.

Run from the root of the repository::

    python -m tests.regression.capture                  # the current tree
    python -m tests.regression.capture --ref main       # a git ref
    python -m tests.regression.capture --backend gpu

With ``--ref``, the ``osipy`` package of that ref is exported to a temporary
directory with ``git archive`` and the cases run against it. The cases, the
inputs and the output format always come from the current tree. The working
tree and the branch do not change.

The baseline goes to ``tests/regression/baseline/<backend>/``, which git
ignores. A baseline is never committed.
"""

from __future__ import annotations

import argparse
import io
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def _capture_here(backend: str, out_root: Path | None, source: str) -> int:
    """Run each case against the ``osipy`` package that is importable now."""
    import numpy as np

    import osipy
    from tests.regression import baseline
    from tests.regression.cases import all_cases, run_case

    baseline.set_backend(backend)
    directory = baseline.baseline_dir(backend, out_root)
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)

    errors: dict[str, str] = {}
    case_ids: list[str] = []
    for case in all_cases():
        arrays, error = run_case(case)
        case_ids.append(case.id)
        if error is not None:
            errors[case.id] = error
        else:
            baseline.write_case(directory, case.id, arrays)
    baseline.write_manifest(
        directory,
        {
            "backend": backend,
            "source": source,
            "osipy_file": str(Path(osipy.__file__).resolve()),
            "captured": datetime.now(UTC).isoformat(timespec="seconds"),
            "numpy": np.__version__,
            "python": sys.version.split()[0],
            "cases": case_ids,
            "errors": errors,
        },
    )
    print(
        f"Captured {len(case_ids)} cases ({len(errors)} raise an error) "
        f"from {source} on {backend} to {directory}"
    )
    return 0


def _capture_ref(ref: str, backend: str, out_root: Path | None) -> int:
    """Export ``osipy/`` of a git ref and capture against it in a new process."""
    commit = _git("rev-parse", "--short", ref)
    with tempfile.TemporaryDirectory(prefix="osipy-ref-") as tmp:
        archive = subprocess.run(
            ["git", "archive", "--format=tar", ref, "osipy"],
            cwd=REPO_ROOT,
            capture_output=True,
            check=True,
        ).stdout
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(tmp, filter="data")
        command = [
            sys.executable,
            "-c",
            # The exported package goes before the repository on the path.
            "import sys; sys.path.insert(0, sys.argv[1]); sys.path.insert(1, sys.argv[2]); "
            "from tests.regression.capture import main; "
            "sys.exit(main(sys.argv[3:]))",
            tmp,
            str(REPO_ROOT),
            "--backend",
            backend,
            "--source-label",
            f"{ref} ({commit})",
        ]
        if out_root is not None:
            command += ["--out", str(out_root)]
        environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        return subprocess.run(command, cwd=tmp, env=environment, check=False).returncode


def main(argv: list[str] | None = None) -> int:
    """Run the capture script."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--ref", help="git ref to capture from (default: the current tree)"
    )
    parser.add_argument("--backend", choices=["cpu", "gpu"], default="cpu")
    parser.add_argument("--out", type=Path, help="baseline root directory")
    parser.add_argument("--source-label", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.ref:
        return _capture_ref(args.ref, args.backend, args.out)
    if args.source_label:
        source = args.source_label
    else:
        dirty = "+changes" if _git("status", "--porcelain", "--", "osipy") else ""
        source = f"working tree ({_git('rev-parse', '--short', 'HEAD')}{dirty})"
    return _capture_here(args.backend, args.out, source)


if __name__ == "__main__":
    sys.exit(main())
