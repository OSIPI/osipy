"""CLI tests for the DCE acquisition block and the DCE component types.

Each test writes a YAML config, runs the real runner function on small
synthetic NIfTI data, and reads the output maps. A value that is not the
default must change the result, unless it is a known limitation that the
value has no effect today.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import nibabel as nib
import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from osipy.cli.config import DCEPipelineYAML, PipelineConfig, dump_defaults, load_config
from osipy.cli.runner import run_pipeline
from osipy.common.exceptions import AIFError, DataValidationError
from osipy.common.validation.comparison import DEFAULT_TOLERANCES
from tests.conftest import generate_synthetic_dce_data

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.integration

TR_MS = 5.0
FLIP_ANGLE_DEG = 15.0
RELAXIVITY = 4.5
ACQUISITION = {"tr": TR_MS, "flip_angles": [FLIP_ANGLE_DEG], "baseline_frames": 1}


def _write_nifti(path: Path, data: np.ndarray, dt: float | None = None) -> None:
    image = nib.Nifti1Image(np.asarray(data), np.eye(4))
    if dt is not None:
        image.header.set_zooms((1.0, 1.0, 1.0, dt))
        image.header.set_xyzt_units("mm", "sec")
    nib.save(image, str(path))


@pytest.fixture(scope="module")
def dce_files(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Write a DCE signal series, a T1 map and a mask to disk.

    The concentration curves, the T1 map and the truth maps come from the
    shared DCE generator. The signal comes from the SPGR signal equation.
    """
    root = tmp_path_factory.mktemp("dce_cli")
    truth = generate_synthetic_dce_data(shape=(8, 8, 2), n_timepoints=40)
    concentration = truth["signal"].astype(np.float64)
    concentration[..., 0] = 0.0
    t1 = truth["t1_map"].astype(np.float64)
    time = truth["time"].astype(np.float64) * 60.0
    dt = float(time[1] - time[0])

    r1 = 1000.0 / t1[..., np.newaxis] + RELAXIVITY * concentration
    e1 = np.exp(-(TR_MS / 1000.0) * r1)
    alpha = np.deg2rad(FLIP_ANGLE_DEG)
    signal = 1000.0 * np.sin(alpha) * (1.0 - e1) / (1.0 - e1 * np.cos(alpha))

    _write_nifti(root / "dce.nii.gz", signal.astype(np.float32), dt=dt)
    _write_nifti(root / "t1_map.nii.gz", t1.astype(np.float32))
    _write_nifti(root / "mask.nii.gz", truth["mask"].astype(np.uint8))
    np.savetxt(root / "aif.txt", truth["aif"])
    return {
        "data": root / "dce.nii.gz",
        "mask": truth["mask"],
        "Ktrans": truth["ktrans"].astype(np.float64),
        "ve": truth["ve"].astype(np.float64),
        "vp": truth["vp"].astype(np.float64),
    }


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
    config: dict[str, Any] = (
        {"modality": "dce", "pipeline": {}}
        if base_text is None
        else yaml.safe_load(base_text)
    )
    override = dict(pipeline or {})
    # The acquisition of the test data replaces the values of the base text.
    # An ``acquisition`` block in ``pipeline`` replaces the two.
    acquisition = {
        **config["pipeline"].get("acquisition", {}),
        **ACQUISITION,
        **override.pop("acquisition", {}),
    }
    config["pipeline"].update(override)
    config["pipeline"]["acquisition"] = acquisition
    config.setdefault("data", {})
    config["data"].update({"mask": "mask.nii.gz", "t1_map": "t1_map.nii.gz"})
    config["data"].update(data or {})

    config_path = tmp_path / f"{tag}.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    out_dir = tmp_path / tag
    run_pipeline(load_config(config_path), data_file, output_dir=out_dir)
    return {
        path.name.removesuffix(".nii.gz"): np.asarray(nib.load(str(path)).dataobj)
        for path in sorted(out_dir.glob("*.nii.gz"))
    }


def _differs(a: np.ndarray, b: np.ndarray) -> bool:
    return not np.allclose(a, b, rtol=1e-3, atol=1e-6)


def _within_default_tolerance(
    estimate: np.ndarray, truth: np.ndarray, parameter: str
) -> np.ndarray:
    """Apply the OSIPI tolerance rule of ``validate_against_dro``."""
    tolerance = DEFAULT_TOLERANCES[parameter]
    absolute = np.abs(estimate - truth)
    relative = absolute / (np.abs(truth) + 1e-10)
    return (absolute <= tolerance["absolute"]) | (relative <= tolerance["relative"])


AIF_GEORGIOU = {"method": "population", "model": {"method": "georgiou"}}


class TestDefaults:
    """The default DCE pipeline from the YAML."""

    def test_output_maps(self, tmp_path, dce_files) -> None:
        maps = _run(tmp_path, dce_files["data"])
        assert set(maps) == {"ktrans", "ve", "vp", "quality_mask"}
        np.testing.assert_array_equal(maps["quality_mask"] > 0, dce_files["mask"])
        assert np.all(maps["ktrans"][dce_files["mask"]] > 0)

    def test_empty_pipeline_equals_explicit_defaults(self, tmp_path, dce_files) -> None:
        explicit = {
            "t1_mapping": {"method": "vfa"},
            "concentration": {"method": "spgr"},
            "aif": {"method": "population", "model": {"method": "parker"}},
            "model": {"method": "extended_tofts"},
            "fitting": {"fitter": {"method": "lm"}, "fit_delay": False},
        }
        from_empty = _run(tmp_path, dce_files["data"], {}, tag="empty")
        from_explicit = _run(tmp_path, dce_files["data"], explicit, tag="explicit")
        for name, values in from_empty.items():
            np.testing.assert_array_equal(from_explicit[name], values)


class TestSelections:
    """Each selection and each option of the YAML reaches the pipeline."""

    @pytest.mark.parametrize(
        "pipeline",
        [
            {"concentration": {"method": "linear"}},
            {"aif": AIF_GEORGIOU},
            {"aif": {"method": "population", "model": {"method": "weinmann"}}},
            {"fitting": {"fitter": {"method": "bayesian"}}},
            {"fitting": {"fitter": {"method": "lm", "max_iterations": 2}}},
            {"fitting": {"fitter": {"method": "lm", "tolerance": 0.5}}},
            {"fitting": {"fitter": {"method": "bayesian", "n_samples": 3}}},
            {"fitting": {"bounds": {"Ktrans": [0.0, 0.05]}}},
            {"acquisition": {"relaxivity": 9.0}},
        ],
        ids=[
            "concentration",
            "aif.model.georgiou",
            "aif.model.weinmann",
            "fitter.method",
            "fitter.max_iterations",
            "fitter.tolerance",
            "fitter.n_samples",
            "fitting.bounds",
            "acquisition.relaxivity",
        ],
    )
    def test_value_changes_ktrans(self, tmp_path, dce_files, pipeline) -> None:
        base = _run(tmp_path, dce_files["data"], {}, tag="base")
        changed = _run(tmp_path, dce_files["data"], pipeline, tag="changed")
        assert _differs(changed["ktrans"], base["ktrans"])

    @pytest.mark.parametrize(
        ("model", "maps"),
        [
            ("tofts", {"ktrans", "ve"}),
            ("extended_tofts", {"ktrans", "ve", "vp"}),
            ("patlak", {"ktrans", "vp"}),
            ("2cum", {"fp", "ps", "vp"}),
        ],
    )
    def test_model_selects_the_output_maps(
        self, tmp_path, dce_files, model, maps
    ) -> None:
        # ``2cxm`` is not in the list. On the CPU, its model function gives a
        # divide-by-zero RuntimeWarning on these curves, and a warning is an
        # error in this test suite.
        result = _run(tmp_path, dce_files["data"], {"model": {"method": model}})
        assert set(result) == maps | {"quality_mask"}

    def test_fit_delay_adds_the_delay_map(self, tmp_path, dce_files) -> None:
        result = _run(
            tmp_path,
            dce_files["data"],
            {"model": {"method": "tofts"}, "fitting": {"fit_delay": True}},
        )
        assert set(result) == {"ktrans", "ve", "delay", "quality_mask"}

    def test_initial_guess_changes_a_short_fit(self, tmp_path, dce_files) -> None:
        fitter = {"method": "lm", "max_iterations": 1}
        base = _run(
            tmp_path, dce_files["data"], {"fitting": {"fitter": fitter}}, tag="a"
        )
        changed = _run(
            tmp_path,
            dce_files["data"],
            {
                "fitting": {
                    "fitter": fitter,
                    "initial_guess": {"Ktrans": 0.4, "ve": 0.5, "vp": 0.08},
                }
            },
            tag="b",
        )
        assert _differs(changed["ktrans"], base["ktrans"])

    def test_fitter_r2_threshold_has_no_effect(self, tmp_path, dce_files) -> None:
        # Known limitation: the fitters do not apply ``r2_threshold`` to the
        # quality mask, thus no output changes.
        base = _run(tmp_path, dce_files["data"], {}, tag="base")
        changed = _run(
            tmp_path,
            dce_files["data"],
            {"fitting": {"fitter": {"method": "lm", "r2_threshold": 1.0}}},
            tag="changed",
        )
        for name, values in base.items():
            np.testing.assert_array_equal(changed[name], values)

    @pytest.mark.parametrize(
        "t1_mapping",
        [
            {"method": "look_locker"},
            {"method": "vfa", "fit_method": "nonlinear"},
            {
                "method": "vfa",
                "fit_method": "nonlinear",
                "fitter": {"method": "lm", "max_iterations": 1},
            },
        ],
        ids=["look_locker", "vfa.fit_method", "vfa.fitter"],
    )
    def test_t1_mapping_has_no_effect_on_nifti_input(
        self, tmp_path, dce_files, t1_mapping
    ) -> None:
        # Known limitation: the runner gives the pipeline no T1 mapping data
        # for NIfTI input. The pipeline uses the T1 map file or the assumed
        # T1, thus the T1 mapping selection changes no output.
        base = _run(tmp_path, dce_files["data"], {}, tag="base")
        changed = _run(
            tmp_path, dce_files["data"], {"t1_mapping": t1_mapping}, tag="changed"
        )
        for name, values in base.items():
            np.testing.assert_array_equal(changed[name], values)

    @pytest.mark.parametrize("cluster_size", [2, 4])
    def test_detected_aif_option_reaches_the_detector(
        self, tmp_path, dce_files, cluster_size
    ) -> None:
        # The test data has tissue curves only. The detector runs and names
        # the ``cluster_size`` of the YAML config in its error.
        pipeline = {
            "aif": {
                "method": "detected",
                "detector": {"method": "multi_criteria", "cluster_size": cluster_size},
            }
        }
        with pytest.raises(AIFError, match=f"need {cluster_size}"):
            _run(tmp_path, dce_files["data"], pipeline)

    def test_no_t1_value_raises(self, tmp_path, dce_files) -> None:
        with pytest.raises(DataValidationError, match="needs a T1 value"):
            _run(tmp_path, dce_files["data"], data={"t1_map": None})

    def test_concentration_content_needs_no_t1(self, tmp_path, dce_files) -> None:
        """Concentration input is fitted as it is, and a T1 value is an error."""
        truth = generate_synthetic_dce_data(shape=(8, 8, 2), n_timepoints=40)
        time = truth["time"].astype(np.float64) * 60.0
        data_file = dce_files["data"].parent / "concentration.nii.gz"
        concentration = truth["signal"].astype(np.float32)
        concentration[..., 0] = 0.0
        _write_nifti(data_file, concentration, dt=float(time[1] - time[0]))
        content = {"t1_map": None, "content": "concentration"}
        maps = _run(tmp_path, data_file, data=content)
        mask = dce_files["mask"]
        estimate = maps["ktrans"][mask].astype(np.float64)
        within = _within_default_tolerance(
            estimate, dce_files["Ktrans"][mask], "Ktrans"
        )
        assert within.all()
        with pytest.raises(DataValidationError, match="does no conversion"):
            _run(tmp_path, data_file, data={"content": "concentration"})

    def test_assumed_t1_replaces_the_t1_map(self, tmp_path, dce_files) -> None:
        with_map = _run(tmp_path, dce_files["data"], tag="map")
        assumed = _run(
            tmp_path,
            dce_files["data"],
            {"acquisition": {"t1_assumed": 1400.0}},
            tag="assumed",
            data={"t1_map": None},
        )
        assert _differs(with_map["ktrans"], assumed["ktrans"])

    def test_provided_aif_raises_without_aif_file(self, tmp_path, dce_files) -> None:
        with pytest.raises(DataValidationError, match="needs an AIF"):
            _run(tmp_path, dce_files["data"], {"aif": {"method": "provided"}})

    def test_provided_aif_reads_the_aif_file(self, tmp_path, dce_files) -> None:
        # ``aif.txt`` holds the Parker AIF of the generator, thus the result
        # agrees with the default population source.
        default = _run(tmp_path, dce_files["data"], {}, tag="default")
        provided = _run(
            tmp_path,
            dce_files["data"],
            {"aif": {"method": "provided"}},
            tag="provided",
            data={"aif_file": "aif.txt"},
        )
        mask = dce_files["mask"]
        np.testing.assert_allclose(
            provided["ktrans"][mask], default["ktrans"][mask], rtol=1e-4, atol=1e-6
        )

    def test_provided_aif_file_changes_the_result(self, tmp_path, dce_files) -> None:
        root = dce_files["data"].parent
        aif = np.loadtxt(root / "aif.txt")
        np.save(root / "aif_double.npy", 2.0 * aif)
        np.save(root / "aif_same.npy", aif)
        runs = {
            name: _run(
                tmp_path,
                dce_files["data"],
                {"aif": {"method": "provided"}},
                tag=name,
                data={"aif_file": file_name},
            )
            for name, file_name in (
                ("text", "aif.txt"),
                ("same", "aif_same.npy"),
                ("double", "aif_double.npy"),
            )
        }
        mask = dce_files["mask"]
        np.testing.assert_array_equal(runs["same"]["ktrans"], runs["text"]["ktrans"])
        assert not np.allclose(
            runs["double"]["ktrans"][mask], runs["text"]["ktrans"][mask], rtol=0.05
        )

    def test_aif_file_not_found_raises(self, tmp_path, dce_files) -> None:
        with pytest.raises(DataValidationError, match="AIF file not found"):
            _run(
                tmp_path,
                dce_files["data"],
                {"aif": {"method": "provided"}},
                data={"aif_file": "no_such_file.txt"},
            )

    def test_aif_file_with_other_source_raises(self, tmp_path, dce_files) -> None:
        with pytest.raises(DataValidationError, match="AIF source is 'population'"):
            _run(tmp_path, dce_files["data"], {}, data={"aif_file": "aif.txt"})

    def test_aif_file_that_is_not_1d_raises(self, tmp_path, dce_files) -> None:
        root = dce_files["data"].parent
        np.save(root / "aif_2d.npy", np.ones((4, 2)))
        with pytest.raises(DataValidationError, match="1-D array"):
            _run(
                tmp_path,
                dce_files["data"],
                {"aif": {"method": "provided"}},
                data={"aif_file": "aif_2d.npy"},
            )


class TestRecovery:
    """The CLI result agrees with the truth of the shared generator."""

    def test_default_pipeline_recovers_the_truth(self, tmp_path, dce_files) -> None:
        # The generator makes its curves with the Parker AIF. The default
        # pipeline (Parker population AIF) thus recovers the truth.
        result = _run(tmp_path, dce_files["data"], {})
        mask = dce_files["mask"]
        for parameter in ("Ktrans", "ve", "vp"):
            estimate = result[parameter.lower()][mask].astype(np.float64)
            within = _within_default_tolerance(
                estimate, dce_files[parameter][mask], parameter
            )
            assert within.all(), parameter


class TestDumpDefaults:
    """``--dump-defaults dce``."""

    def test_dump_defaults_validates(self) -> None:
        raw = yaml.safe_load(dump_defaults("dce"))
        config = PipelineConfig(**raw)
        pipeline = config.get_modality_config()
        assert pipeline == DCEPipelineYAML()
        assert pipeline.t1_mapping.method == "vfa"
        assert pipeline.concentration.method == "spgr"
        assert pipeline.aif.method == "population"
        assert pipeline.aif.model.method == "parker"
        assert pipeline.model.method == "extended_tofts"
        assert pipeline.fitting.fitter.method == "lm"

    def test_dump_defaults_content(self) -> None:
        raw = yaml.safe_load(dump_defaults("dce"))
        assert list(raw["pipeline"]) == [
            "acquisition",
            "t1_mapping",
            "concentration",
            "aif",
            "model",
            "fitting",
        ]
        lm = {
            "method": "lm",
            "max_iterations": 100,
            # PyYAML reads ``1e-06`` as a string. Pydantic converts it.
            "tolerance": "1e-06",
            "r2_threshold": 0.5,
        }
        assert raw["pipeline"]["t1_mapping"] == {
            "method": "vfa",
            "fit_method": "linear",
            "fitter": lm,
        }
        assert raw["pipeline"]["aif"] == {
            "method": "population",
            "model": {"method": "parker"},
        }
        assert raw["pipeline"]["fitting"] == {"fitter": lm, "fit_delay": False}

    def test_dump_defaults_runs_and_equals_empty_pipeline(
        self, tmp_path, dce_files
    ) -> None:
        from_dump = _run(
            tmp_path, dce_files["data"], base_text=dump_defaults("dce"), tag="dump"
        )
        from_empty = _run(tmp_path, dce_files["data"], {}, tag="empty")
        for name, values in from_empty.items():
            np.testing.assert_array_equal(from_dump[name], values)
        assert np.any(from_dump["ktrans"] > 0)

    @pytest.mark.parametrize(
        ("default_line", "changed_line"),
        [
            ("      max_iterations: 100", "      max_iterations: 2"),
            ("      method: parker", "      method: georgiou"),
            ("    method: spgr", "    method: linear"),
            ("    relaxivity: 4.5", "    relaxivity: 9.0"),
        ],
        ids=["fitting.fitter", "aif.model", "concentration", "acquisition"],
    )
    def test_value_in_dump_defaults_changes_ktrans(
        self, tmp_path, dce_files, default_line, changed_line
    ) -> None:
        text = dump_defaults("dce")
        assert default_line in text
        # Change the last occurrence: for ``max_iterations`` that is the
        # fitter of the ``fitting`` block, after the T1 mapping fitter.
        head, _, tail = text.rpartition(default_line)
        base = _run(tmp_path, dce_files["data"], base_text=text, tag="base")
        changed = _run(
            tmp_path,
            dce_files["data"],
            base_text=head + changed_line + tail,
            tag="changed",
        )
        assert _differs(changed["ktrans"], base["ktrans"])


class TestUnknownKeys:
    """Unknown keys are rejected at every level of the DCE block."""

    @pytest.mark.parametrize(
        "pipeline",
        [
            {"no_such_key": 1},
            {"save_intermediate": False},
            {"aif_source": "population"},
            {"population_aif": {"name": "parker"}},
            {"t1_mapping_method": {"method": "vfa"}},
            {"acquisition": {"no_such_key": 1}},
            {"t1_mapping": {"method": "no_such_method"}},
            {"t1_mapping": {"method": "look_locker", "fit_method": "linear"}},
            {"t1_mapping": {"method": "vfa", "fitter": {"method": "lm", "x": 1}}},
            {"concentration": {"method": "spgr", "relaxivity": 4.5}},
            {"concentration": {"method": "no_such_model"}},
            {"aif": {"method": "detect"}},
            {"aif": {"method": "manual"}},
            {"aif": {"method": "population", "name": "parker"}},
            {"aif": {"method": "population", "model": {"name": "parker"}}},
            {"aif": {"method": "population", "model": {"method": "fritz-hansen"}}},
            {"aif": {"method": "provided", "model": {"method": "parker"}}},
            {"aif": {"method": "detected", "detector": {"method": "no_such"}}},
            {
                "aif": {
                    "method": "detected",
                    "detector": {"method": "multi_criteria", "no_such_option": 1},
                }
            },
            {"model": {"method": "no_such_model"}},
            {"model": {"method": "tofts", "no_such_option": 1}},
            {"fitting": {"max_iterations": 50}},
            {"fitting": {"tolerance": 1e-4}},
            {"fitting": {"r2_threshold": 0.8}},
            {"fitting": {"fitter": {"method": "lm", "n_samples": 10}}},
            {"fitting": {"fitter": {"method": "no_such_fitter"}}},
            {"fitting": {"no_such_key": 1}},
        ],
        ids=[
            "top_level",
            "save_intermediate",
            "flat_aif_source",
            "flat_population_aif",
            "old_t1_key",
            "acquisition_key",
            "unknown_t1_method",
            "look_locker_fit_method",
            "t1_fitter_option",
            "concentration_option",
            "unknown_concentration",
            "old_aif_detect",
            "old_aif_manual",
            "aif_name_key",
            "aif_model_name_key",
            "aif_model_alias",
            "provided_option",
            "unknown_detector",
            "detector_option",
            "unknown_model",
            "model_option",
            "flat_max_iterations",
            "flat_tolerance",
            "flat_r2_threshold",
            "fitter_cross_option",
            "unknown_fitter",
            "fitting_key",
        ],
    )
    def test_rejected(self, tmp_path, pipeline) -> None:
        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            yaml.safe_dump({"modality": "dce", "pipeline": pipeline}),
            encoding="utf-8",
        )
        with pytest.raises(ValidationError):
            load_config(config_path)

    def test_bare_fitter_name_selects_the_default_config(self, tmp_path) -> None:
        """A bare name in place of a block selects the method with its defaults."""
        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            yaml.safe_dump(
                {"modality": "dce", "pipeline": {"fitting": {"fitter": "lm"}}}
            ),
            encoding="utf-8",
        )
        named = load_config(config_path).get_modality_config()
        config_path.write_text("modality: dce\n", encoding="utf-8")
        assert named == load_config(config_path).get_modality_config()
