"""CLI tests for the IVIM component types.

Each test writes a YAML config, runs the real runner function on small
synthetic NIfTI data with b-values, and reads the output maps. A value that
is not the default must change the result, unless it is a known limitation
that the value has no effect today.
"""

from __future__ import annotations

import json
import shutil
from typing import TYPE_CHECKING, Any

import nibabel as nib
import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from osipy.cli.config import IVIMPipelineYAML, dump_defaults, load_config
from osipy.cli.runner import run_pipeline
from osipy.common.exceptions import DataValidationError
from osipy.common.validation.comparison import DEFAULT_TOLERANCES
from tests.conftest import generate_ivim_model_signal, generate_synthetic_ivim_data

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.integration

MODELS = ["biexponential", "simplified"]
METHODS = ["segmented", "full", "bayesian"]


def _write_nifti(path: Path, data: np.ndarray) -> None:
    nib.save(nib.Nifti1Image(np.asarray(data), np.eye(4)), str(path))


@pytest.fixture(scope="module")
def ivim_files(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Write IVIM series, the mask and the b-values to disk.

    The parameter maps come from the shared IVIM generator. ``noisy`` holds
    the noisy signals of the generator. The other series come from the model
    equations and have no noise: ``biexponential``, ``simplified`` (cutoff
    200 s/mm^2) and ``simplified_cutoff_0``.
    """
    root = tmp_path_factory.mktemp("ivim_cli")
    data = generate_synthetic_ivim_data(shape=(16, 16, 2))
    mask = data["mask"]
    b_values = data["b_values"].astype(float)
    d, d_star, f = (data[key].astype(float) for key in ("d", "d_star", "f"))

    series = {
        "noisy": data["signal"],
        "biexponential": generate_ivim_model_signal(b_values, d, f, d_star=d_star),
        "simplified": generate_ivim_model_signal(b_values, d, f),
        "simplified_cutoff_0": generate_ivim_model_signal(
            b_values, d, f, b_threshold=0.0
        ),
    }
    files: dict[str, Any] = {}
    for name, signal in series.items():
        files[name] = root / f"{name}.nii.gz"
        _write_nifti(files[name], signal.astype(np.float32))
    _write_nifti(root / "mask.nii.gz", mask.astype(np.uint8))
    np.savetxt(root / "dwi.bval", b_values[np.newaxis, :], fmt="%g")
    files.update({"mask": mask, "b_values": b_values, "D": d, "D*": d_star, "f": f})
    return files


def _run(
    tmp_path: Path,
    data_file: Path,
    pipeline: dict[str, Any] | None = None,
    *,
    tag: str = "run",
    base_text: str | None = None,
    data: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Write the YAML, run the runner, and return the output maps."""
    if base_text is None:
        config: dict[str, Any] = {"modality": "ivim", "pipeline": pipeline or {}}
    else:
        config = yaml.safe_load(base_text)
        config["pipeline"].update(pipeline or {})
    config.setdefault("data", {})
    config["data"].update(data or {"mask": "mask.nii.gz", "b_values_file": "dwi.bval"})

    config_path = tmp_path / f"{tag}.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    out_dir = tmp_path / tag
    run_pipeline(load_config(config_path), data_file, output_dir=out_dir)
    return {
        path.name.removesuffix(".nii.gz"): np.asarray(nib.load(str(path)).dataobj)
        for path in sorted(out_dir.glob("*.nii.gz"))
    }


def _stack(maps: dict[str, np.ndarray]) -> np.ndarray:
    return np.stack([maps[key].astype(float) for key in ("d", "d_star", "f", "s0")])


def _differs(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> bool:
    return not np.allclose(_stack(a), _stack(b), rtol=1e-3, atol=1e-9)


def _within_default_tolerance(
    estimate: np.ndarray, truth: np.ndarray, parameter: str
) -> np.ndarray:
    """Apply the OSIPI tolerance rule of ``validate_against_dro``."""
    tolerance = DEFAULT_TOLERANCES[parameter]
    absolute = np.abs(estimate - truth)
    relative = absolute / (np.abs(truth) + 1e-10)
    return (absolute <= tolerance["absolute"]) | (relative <= tolerance["relative"])


class TestSelections:
    """``model: {method: ...}`` and ``fitting: {method: ...}``."""

    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize("model", MODELS)
    def test_each_selection_runs_and_recovers_the_truth(
        self, tmp_path, ivim_files, model: str, method: str
    ) -> None:
        # Known limitation: the method ``full`` replaces the cutoff of the
        # simplified model with 0. It thus recovers a signal that has the
        # perfusion term only at b = 0.
        series = model
        if (model, method) == ("simplified", "full"):
            series = "simplified_cutoff_0"
        maps = _run(
            tmp_path,
            ivim_files[series],
            {"model": {"method": model}, "fitting": {"method": method}},
        )
        assert sorted(maps) == ["d", "d_star", "f", "quality_mask", "s0"]
        mask = ivim_files["mask"]
        assert maps["quality_mask"][mask].all()
        assert not maps["quality_mask"][~mask].any()
        names = [("d", "D"), ("f", "f")]
        if model == "biexponential":
            names.append(("d_star", "D*"))
        else:
            # The simplified model has no D*. The output map holds zeros.
            assert not maps["d_star"].any()
        for key, name in names:
            within = _within_default_tolerance(
                maps[key][mask], ivim_files[name][mask], name
            )
            assert within.all(), f"{name}: {within.mean():.1%} within tolerance"

    def test_names_without_a_block(self, tmp_path, ivim_files) -> None:
        """A selection can be the registry name in place of a mapping."""
        block = _run(
            tmp_path,
            ivim_files["noisy"],
            {"model": {"method": "simplified"}, "fitting": {"method": "full"}},
            tag="block",
        )
        name = _run(
            tmp_path,
            ivim_files["noisy"],
            {"model": "simplified", "fitting": "full"},
            tag="name",
        )
        np.testing.assert_array_equal(_stack(block), _stack(name))

    def test_model_selection_changes_the_result(self, tmp_path, ivim_files) -> None:
        base = _run(tmp_path, ivim_files["noisy"], tag="base")
        changed = _run(
            tmp_path, ivim_files["noisy"], {"model": {"method": "simplified"}}
        )
        assert _differs(base, changed)

    @pytest.mark.parametrize("method", ["full", "bayesian"])
    def test_fitting_selection_changes_the_result(
        self, tmp_path, ivim_files, method: str
    ) -> None:
        base = _run(tmp_path, ivim_files["noisy"], tag="base")
        changed = _run(tmp_path, ivim_files["noisy"], {"fitting": {"method": method}})
        assert not np.array_equal(_stack(base), _stack(changed))

    def test_inline_b_values_equal_the_b_values_file(
        self, tmp_path, ivim_files
    ) -> None:
        from_file = _run(tmp_path, ivim_files["noisy"], tag="file")
        inline = _run(
            tmp_path,
            ivim_files["noisy"],
            tag="inline",
            data={
                "mask": "mask.nii.gz",
                "b_values": [float(b) for b in ivim_files["b_values"]],
            },
        )
        np.testing.assert_array_equal(_stack(from_file), _stack(inline))

    def test_b_values_file_not_found_raises(self, tmp_path, ivim_files) -> None:
        with pytest.raises(DataValidationError, match="b-values file not found"):
            _run(
                tmp_path,
                ivim_files["noisy"],
                data={"mask": "mask.nii.gz", "b_values_file": "absent.bval"},
            )

    def test_b_values_are_necessary(self, tmp_path, ivim_files) -> None:
        with pytest.raises(DataValidationError, match="b-values must be provided"):
            _run(tmp_path, ivim_files["noisy"], data={"mask": "mask.nii.gz"})

    def test_sidecar_without_b_values_gives_no_default(
        self, tmp_path, ivim_files
    ) -> None:
        data_file = tmp_path / "dwi.nii.gz"
        shutil.copy(ivim_files["noisy"], data_file)
        shutil.copy(ivim_files["noisy"].parent / "mask.nii.gz", tmp_path)
        (tmp_path / "dwi.json").write_text('{"RepetitionTime": 3.0}')
        with pytest.raises(DataValidationError, match="b-values must be provided"):
            _run(tmp_path, data_file, data={"mask": "mask.nii.gz"})

    def test_b_values_come_from_the_sidecar(self, tmp_path, ivim_files) -> None:
        data_file = tmp_path / "dwi.nii.gz"
        shutil.copy(ivim_files["noisy"], data_file)
        shutil.copy(ivim_files["noisy"].parent / "mask.nii.gz", tmp_path)
        sidecar = {"bValues": ivim_files["b_values"].tolist()}
        (tmp_path / "dwi.json").write_text(json.dumps(sidecar))
        from_sidecar = _run(tmp_path, data_file, data={"mask": "mask.nii.gz"})
        from_file = _run(tmp_path, ivim_files["noisy"], tag="file")
        np.testing.assert_array_equal(_stack(from_sidecar), _stack(from_file))


class TestOptions:
    """An option in the YAML changes the result."""

    @pytest.mark.parametrize(
        ("base", "changed"),
        [
            ({}, {"fitting": {"b_threshold": 50.0}}),
            ({}, {"fitting": {"bounds": {"D": [1.5e-3, 3.0e-3]}}}),
            ({}, {"fitting": {"bounds": {"D*": [0.03, 0.05]}}}),
            ({}, {"fitting": {"initial_guess": {"D": 3.0e-3, "f": 0.5}}}),
            ({}, {"fitting": {"fitter": {"max_iterations": 2}}}),
            ({}, {"fitting": {"fitter": {"tolerance": 0.5}}}),
            ({}, {"fitting": {"fitter": {"method": "bayesian"}}}),
            (
                {"fitting": {"method": "full"}},
                {"fitting": {"method": "full", "fitter": {"max_iterations": 2}}},
            ),
            (
                {"fitting": {"method": "full"}},
                {"fitting": {"method": "full", "fitter": {"tolerance": 0.5}}},
            ),
            (
                {"fitting": {"method": "full"}},
                {"fitting": {"method": "full", "bounds": {"D": [1.5e-3, 3.0e-3]}}},
            ),
            (
                {"fitting": {"method": "full"}},
                {"fitting": {"method": "full", "initial_guess": {"D": 3.0e-3}}},
            ),
            (
                {"fitting": {"method": "bayesian"}},
                {"fitting": {"method": "bayesian", "b_threshold": 50.0}},
            ),
            (
                {"fitting": {"method": "bayesian"}},
                {"fitting": {"method": "bayesian", "prior_scale": 0.05}},
            ),
            (
                {"fitting": {"method": "bayesian"}},
                {"fitting": {"method": "bayesian", "noise_std": 0.2}},
            ),
            (
                {"fitting": {"method": "bayesian"}},
                {"fitting": {"method": "bayesian", "fitter": {"max_iterations": 2}}},
            ),
            (
                {"fitting": {"method": "bayesian"}},
                {"fitting": {"method": "bayesian", "fitter": {"tolerance": 0.5}}},
            ),
            (
                {"model": {"method": "simplified"}},
                {"model": {"method": "simplified", "b_threshold": 50.0}},
            ),
            (
                {"model": {"method": "simplified"}, "fitting": {"method": "bayesian"}},
                {
                    "model": {"method": "simplified", "b_threshold": 50.0},
                    "fitting": {"method": "bayesian"},
                },
            ),
            ({}, {"normalize_signal": False}),
        ],
        ids=[
            "segmented_b_threshold",
            "segmented_bounds",
            "segmented_bounds_d_star",
            "segmented_initial_guess",
            "segmented_fitter_max_iterations",
            "segmented_fitter_tolerance",
            "segmented_fitter_method",
            "full_fitter_max_iterations",
            "full_fitter_tolerance",
            "full_bounds",
            "full_initial_guess",
            "bayesian_b_threshold",
            "bayesian_prior_scale",
            "bayesian_noise_std",
            "bayesian_fitter_max_iterations",
            "bayesian_fitter_tolerance",
            "simplified_b_threshold",
            "simplified_b_threshold_bayesian",
            "normalize_signal",
        ],
    )
    def test_option_changes_the_result(
        self, tmp_path, ivim_files, base: dict[str, Any], changed: dict[str, Any]
    ) -> None:
        default = _run(tmp_path, ivim_files["noisy"], base, tag="base")
        other = _run(tmp_path, ivim_files["noisy"], changed, tag="changed")
        assert _differs(default, other)

    def test_fitting_and_model_thresholds_are_separate_options(
        self, tmp_path, ivim_files
    ) -> None:
        def run(tag: str, model_cutoff: float, split: float) -> dict[str, np.ndarray]:
            return _run(
                tmp_path,
                ivim_files["noisy"],
                {
                    "model": {"method": "simplified", "b_threshold": model_cutoff},
                    "fitting": {"method": "segmented", "b_threshold": split},
                },
                tag=tag,
            )

        both = run("both", 50.0, 50.0)
        assert _differs(both, run("model", 50.0, 200.0))
        assert _differs(both, run("fitting", 200.0, 50.0))

    @pytest.mark.parametrize("method", METHODS)
    def test_fitter_r2_threshold_does_not_change_the_result(
        self, tmp_path, ivim_files, method: str
    ) -> None:
        """Known limitation: ``r2_threshold`` has no effect on the output.

        The fitters do not apply an R-squared cutoff to the quality mask,
        and the IVIM quality mask has no R-squared term.
        """
        base = _run(
            tmp_path, ivim_files["noisy"], {"fitting": {"method": method}}, tag="base"
        )
        changed = _run(
            tmp_path,
            ivim_files["noisy"],
            {"fitting": {"method": method, "fitter": {"r2_threshold": 0.999}}},
            tag="changed",
        )
        np.testing.assert_array_equal(_stack(base), _stack(changed))
        np.testing.assert_array_equal(base["quality_mask"], changed["quality_mask"])

    def test_model_cutoff_does_not_change_the_result_with_full(
        self, tmp_path, ivim_files
    ) -> None:
        """Known limitation: ``full`` replaces the cutoff of the model with 0."""
        pipeline: dict[str, Any] = {
            "model": {"method": "simplified"},
            "fitting": {"method": "full"},
        }
        base = _run(tmp_path, ivim_files["noisy"], pipeline, tag="base")
        pipeline["model"] = {"method": "simplified", "b_threshold": 50.0}
        changed = _run(tmp_path, ivim_files["noisy"], pipeline, tag="changed")
        np.testing.assert_array_equal(_stack(base), _stack(changed))

    def test_compute_uncertainty_does_not_change_the_output_files(
        self, tmp_path, ivim_files
    ) -> None:
        """Known limitation: the runner writes no uncertainty maps.

        ``IVIMFitResult`` has no field for the ``{param}_std`` maps of the
        bayesian method.
        """
        base = _run(
            tmp_path, ivim_files["noisy"], {"fitting": {"method": "bayesian"}}, tag="a"
        )
        changed = _run(
            tmp_path,
            ivim_files["noisy"],
            {"fitting": {"method": "bayesian", "compute_uncertainty": False}},
            tag="b",
        )
        assert sorted(base) == sorted(changed)
        np.testing.assert_array_equal(_stack(base), _stack(changed))


class TestDumpDefaults:
    """``--dump-defaults ivim`` comes from the same models as the validation."""

    def test_dump_defaults_validates(self) -> None:
        raw = yaml.safe_load(dump_defaults("ivim"))
        validated = IVIMPipelineYAML(**raw["pipeline"])
        assert validated == IVIMPipelineYAML()

    def test_dump_defaults_content(self) -> None:
        raw = yaml.safe_load(dump_defaults("ivim"))
        assert sorted(raw["pipeline"]) == ["fitting", "model", "normalize_signal"]
        assert raw["pipeline"]["model"] == {"method": "biexponential"}
        fitting = raw["pipeline"]["fitting"]
        assert fitting["method"] == "segmented"
        assert fitting["b_threshold"] == 200.0
        assert fitting["fitter"]["method"] == "lm"
        assert fitting["fitter"]["max_iterations"] == 500
        assert fitting["fitter"]["r2_threshold"] == 0.5
        assert "max_iterations" not in fitting
        assert "tolerance" not in fitting
        assert raw["pipeline"]["normalize_signal"] is True

    def test_dump_defaults_lists_the_registered_names(self) -> None:
        text = dump_defaults("ivim")
        assert "    method: biexponential  # biexponential | simplified\n" in text
        assert "    method: segmented  # bayesian | full | segmented\n" in text
        assert "      method: lm  # bayesian | lm | wls\n" in text

    def test_examples_use_the_parameter_names_of_the_model(self) -> None:
        text = dump_defaults("ivim")
        assert "D_star" not in text
        # Remove the comment marker of the two example blocks.
        lines = []
        for line in text.splitlines():
            stripped = line.lstrip()
            in_example = line.startswith("    #") and (
                stripped.startswith(("# bounds:", "# initial_guess:", "#   "))
            )
            lines.append(line.replace("# ", "", 1) if in_example else line)
        raw = yaml.safe_load("\n".join(lines))
        validated = IVIMPipelineYAML(**raw["pipeline"])
        assert sorted(validated.fitting.bounds) == ["D", "D*", "S0", "f"]
        assert validated.fitting.bounds["D*"] == (2.0e-3, 0.1)
        assert validated.fitting.initial_guess == {"D": 1.0e-3, "D*": 0.01, "f": 0.1}

    def test_dump_defaults_runs_and_equals_empty_pipeline(
        self, tmp_path, ivim_files
    ) -> None:
        dumped = _run(
            tmp_path, ivim_files["noisy"], base_text=dump_defaults("ivim"), tag="dump"
        )
        empty = _run(tmp_path, ivim_files["noisy"], tag="empty")
        assert sorted(dumped) == sorted(empty)
        for key, value in dumped.items():
            np.testing.assert_array_equal(value, empty[key])

    @pytest.mark.parametrize(
        ("default_line", "changed_line"),
        [
            ("      max_iterations: 500", "      max_iterations: 2"),
            ("    b_threshold: 200.0", "    b_threshold: 50.0"),
            ("    method: biexponential", "    method: simplified"),
        ],
        ids=["fitter_max_iterations", "b_threshold", "model"],
    )
    def test_value_in_dump_defaults_changes_the_result(
        self, tmp_path, ivim_files, default_line: str, changed_line: str
    ) -> None:
        text = dump_defaults("ivim")
        assert text.count(default_line) == 1
        base = _run(tmp_path, ivim_files["noisy"], base_text=text, tag="base")
        changed = _run(
            tmp_path,
            ivim_files["noisy"],
            base_text=text.replace(default_line, changed_line),
            tag="changed",
        )
        assert _differs(base, changed)


class TestUnknownKeys:
    """Unknown keys and names are rejected at every level of the IVIM block."""

    @pytest.mark.parametrize(
        "pipeline",
        [
            {"no_such_key": 1},
            {"fitting_method": "segmented"},
            {"signal_model": "simplified"},
            {"b_threshold": 200.0},
            {"max_iterations": 100},
            {"acquisition": {"b_values": [0, 50, 100, 200]}},
            {"model": {"model": "simplified"}},
            {"model": {"method": "biexponential", "b_threshold": 150.0}},
            {"model": {"method": "no_such_model"}},
            {"fitting": {"method": "no_such_method"}},
            {"fitting": {"method": "lm"}},
            {"fitting": {"method": "segmented", "max_iterations": 100}},
            {"fitting": {"method": "segmented", "tolerance": 1.0e-4}},
            {"fitting": {"method": "bayesian", "max_iterations": 100}},
            {"fitting": {"method": "segmented", "prior_scale": 2.0}},
            {"fitting": {"method": "full", "b_threshold": 150.0}},
            {"fitting": {"method": "bayesian", "prior_std": 2.0}},
            {"fitting": {"method": "bayesian", "bayesian_params": {"prior_scale": 2}}},
            {"fitting": {"fitter": {"method": "lm", "no_such_option": 1}}},
            {"fitting": {"fitter": {"method": "no_such_fitter"}}},
            {"fitting": {"initial_guess": {"D_star": 0.01}}},
            {"fitting": {"bounds": {"d": [1.0e-4, 3.0e-3]}}},
            {"model": "simplified", "fitting": {"bounds": {"D*": [0.002, 0.1]}}},
            {"fitting": {"bounds": {"D": [3.0e-3, 1.0e-4]}}},
            {"fitting": {"bounds": {"D": [1.0e-4]}}},
        ],
        ids=[
            "top_level",
            "flat_fitting_method",
            "flat_signal_model",
            "flat_b_threshold",
            "flat_max_iterations",
            "acquisition_block",
            "model_old_discriminator",
            "biexponential_b_threshold",
            "unknown_model",
            "unknown_fitting_method",
            "fitter_name_as_fitting_method",
            "segmented_flat_max_iterations",
            "segmented_flat_tolerance",
            "bayesian_flat_max_iterations",
            "segmented_prior_scale",
            "full_b_threshold",
            "bayesian_prior_std",
            "bayesian_params",
            "fitter_option",
            "unknown_fitter",
            "initial_guess_d_star_key",
            "bounds_lower_case_key",
            "bounds_d_star_with_simplified",
            "bounds_order",
            "bounds_length",
        ],
    )
    def test_rejected(self, tmp_path, pipeline) -> None:
        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            yaml.safe_dump({"modality": "ivim", "pipeline": pipeline}),
            encoding="utf-8",
        )
        with pytest.raises(ValidationError):
            load_config(config_path)

    def test_bounds_message_lists_the_valid_names(self, tmp_path) -> None:
        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            yaml.safe_dump(
                {
                    "modality": "ivim",
                    "pipeline": {"fitting": {"bounds": {"D_star": [0.002, 0.1]}}},
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValidationError) as excinfo:
            load_config(config_path)
        message = str(excinfo.value)
        assert "bounds names parameters that the model does not have: D_star" in message
        assert "Valid: S0, D, D*, f" in message
