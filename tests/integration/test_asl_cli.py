"""CLI tests for the ASL acquisition block and the ASL component types.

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

from osipy.cli.config import PipelineConfig, dump_defaults, load_config
from osipy.cli.runner import run_pipeline
from osipy.common.exceptions import DataValidationError, FittingError
from tests.conftest import (
    generate_asl_multi_pld_signal,
    generate_asl_single_pld_signal,
    generate_synthetic_asl_data,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.integration

MULTI_PLDS = [500.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0, 3500.0]
# The default fitter settings do not converge on M0-normalized multi-PLD data
# (known limitation). These settings converge.
TIGHT_FITTER = {"method": "lm", "max_iterations": 500, "tolerance": 1e-12}


def _write_nifti(path: Path, data: np.ndarray) -> None:
    nib.save(nib.Nifti1Image(np.asarray(data), np.eye(4)), str(path))


@pytest.fixture(scope="module")
def asl_files(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Write single-PLD and multi-PLD ASL series, M0 image and mask to disk.

    The parameter maps come from the shared ASL generator. The signals are
    free of noise. The single-PLD series has a signal drift, thus each
    difference method gives a different result.
    """
    root = tmp_path_factory.mktemp("asl_cli")
    truth = generate_synthetic_asl_data(shape=(8, 8, 2))
    mask = truth["mask"]
    cbf = truth["cbf"].astype(float)
    att_ms = truth["att"].astype(float) * 1000.0
    m0 = np.where(mask, truth["m0"].astype(float), 1000.0)

    # Single PLD: 4 label/control pairs, label first.
    delta_m = generate_asl_single_pld_signal(cbf, m0)
    single = np.empty((*mask.shape, 8))
    for k in range(8):
        baseline = m0 + 0.2 * k**2
        single[..., k] = baseline - (delta_m if k % 2 == 0 else 0.0)
    _write_nifti(root / "asl_single.nii.gz", single.astype(np.float32))

    # Multi PLD: one label/control pair for each PLD, label first.
    delta_multi = generate_asl_multi_pld_signal(tuple(MULTI_PLDS), cbf, att_ms, m0)
    multi = np.empty((*mask.shape, 2 * len(MULTI_PLDS)))
    multi[..., 0::2] = m0[..., np.newaxis] - delta_multi
    multi[..., 1::2] = m0[..., np.newaxis]
    _write_nifti(root / "asl_multi.nii.gz", multi.astype(np.float32))

    _write_nifti(root / "m0.nii.gz", m0.astype(np.float32))
    _write_nifti(root / "mask.nii.gz", mask.astype(np.uint8))
    return {
        "single": root / "asl_single.nii.gz",
        "multi": root / "asl_multi.nii.gz",
    }


def _run(
    tmp_path: Path,
    data_file: Path,
    pipeline: dict[str, Any] | None = None,
    *,
    tag: str = "run",
    base_text: str | None = None,
) -> dict[str, np.ndarray]:
    """Write the YAML, run the runner, and return the output maps."""
    if base_text is None:
        config: dict[str, Any] = {"modality": "asl", "pipeline": pipeline or {}}
    else:
        config = yaml.safe_load(base_text)
        config["pipeline"].update(pipeline or {})
    config.setdefault("data", {})
    config["data"].update({"mask": "mask.nii.gz", "m0_data": "m0.nii.gz"})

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


class TestAcquisitionBlock:
    """``acquisition: {...}``."""

    @pytest.mark.parametrize(
        ("base", "changed"),
        [
            ({}, {"labeling_type": "pasl"}),
            ({}, {"pld": 2500.0}),
            ({}, {"labeling_duration": 1200.0}),
            ({"labeling_type": "casl"}, {"labeling_type": "casl", "pld": 2500.0}),
            (
                {"labeling_type": "casl"},
                {"labeling_type": "casl", "labeling_duration": 1200.0},
            ),
            ({"labeling_type": "pasl"}, {"labeling_type": "pasl", "pld": 2500.0}),
            (
                {"labeling_type": "pasl"},
                {"labeling_type": "pasl", "bolus_duration": 1000.0},
            ),
        ],
        ids=[
            "labeling_type",
            "pcasl_pld",
            "pcasl_labeling_duration",
            "casl_pld",
            "casl_labeling_duration",
            "pasl_pld",
            "pasl_bolus_duration",
        ],
    )
    def test_field_changes_cbf(self, tmp_path, asl_files, base, changed) -> None:
        result_base = _run(
            tmp_path, asl_files["single"], {"acquisition": base}, tag="base"
        )
        result_changed = _run(
            tmp_path, asl_files["single"], {"acquisition": changed}, tag="changed"
        )
        assert set(result_base) == {"cbf", "quality_mask"}
        assert np.any(result_base["cbf"] > 0)
        assert _differs(result_changed["cbf"], result_base["cbf"])

    @pytest.mark.parametrize("flavor", ["pasl_fair", "pasl_epistar", "pasl_picore"])
    def test_pulsed_variant_equals_pasl(self, tmp_path, asl_files, flavor) -> None:
        pasl = _run(
            tmp_path,
            asl_files["single"],
            {"acquisition": {"labeling_type": "pasl"}},
            tag="pasl",
        )
        variant = _run(
            tmp_path,
            asl_files["single"],
            {"acquisition": {"labeling_type": flavor}},
            tag=flavor,
        )
        np.testing.assert_array_equal(variant["cbf"], pasl["cbf"])

    @pytest.mark.parametrize(
        "pipeline",
        [
            {"acquisition": {"labeling_type": "vsasl"}},
            {
                "acquisition": {"labeling_type": "vsasl", "pld": [500.0, 1500.0]},
                "quantification": {"method": "multi_pld"},
            },
        ],
        ids=["single_pld", "multi_pld"],
    )
    def test_vsasl_fails_at_config_validation(self, tmp_path, pipeline) -> None:
        """A labeling type without an equation fails when the config is loaded."""
        config_path = tmp_path / "vsasl.yaml"
        config_path.write_text(
            yaml.safe_dump({"modality": "asl", "pipeline": pipeline}), encoding="utf-8"
        )
        with pytest.raises(ValidationError, match="no equation for labeling_type"):
            load_config(config_path)

    def test_incorrect_label_control_order_raises(self, tmp_path, asl_files) -> None:
        """The data is label first. The other order gives no valid voxel."""
        label_first = _run(
            tmp_path,
            asl_files["single"],
            {"acquisition": {"label_control_order": "label_first"}},
            tag="label_first",
        )
        assert np.any(label_first["cbf"] > 0)
        with pytest.raises(FittingError, match="No voxel has a valid result"):
            _run(
                tmp_path,
                asl_files["single"],
                {"acquisition": {"label_control_order": "control_first"}},
                tag="control_first",
            )
        assert not list((tmp_path / "control_first").glob("*.nii.gz"))

    def test_run_without_m0_saves_the_relative_cbf(self, tmp_path, asl_files) -> None:
        """Without M0 no voxel is in the valid CBF range. The map is saved."""
        config_path = tmp_path / "config.yaml"
        config_path.write_text("modality: asl\ndata:\n  mask: mask.nii.gz\n")
        run_pipeline(load_config(config_path), asl_files["single"], output_dir=tmp_path)
        cbf = np.asarray(nib.load(str(tmp_path / "cbf.nii.gz")).dataobj)
        assert np.any(cbf > 0)

    @pytest.mark.parametrize("key", ["mask", "m0_data"])
    def test_file_not_found_raises(self, tmp_path, asl_files, key) -> None:
        config_path = tmp_path / "config.yaml"
        config_path.write_text(f"modality: asl\ndata:\n  {key}: absent.nii.gz\n")
        with pytest.raises(DataValidationError, match="not found"):
            run_pipeline(
                load_config(config_path), asl_files["single"], output_dir=tmp_path
            )

    def test_method_and_pld_kind_are_checked_at_load(self, tmp_path) -> None:
        """The config is rejected when it is loaded, before any data is read."""

        def load(pipeline: dict[str, Any]) -> None:
            path = tmp_path / "config.yaml"
            path.write_text(
                yaml.safe_dump({"modality": "asl", "pipeline": pipeline}),
                encoding="utf-8",
            )
            load_config(path)

        with pytest.raises(ValidationError, match="needs one PLD"):
            load({"acquisition": {"pld": MULTI_PLDS}})
        with pytest.raises(ValidationError, match="needs a sequence of PLDs"):
            load({"quantification": {"method": "multi_pld"}})
        load(
            {
                "acquisition": {"pld": MULTI_PLDS},
                "quantification": {"method": "multi_pld"},
            }
        )

    @pytest.mark.parametrize(
        "acquisition",
        [
            {"pld": 0.0},
            {"pld": -100.0},
            {"pld": []},
            {"pld": [500.0, 0.0]},
            {"pld": float("nan")},
            {"labeling_duration": 0.0},
            {"bolus_duration": -1.0},
        ],
        ids=[
            "pld_zero",
            "pld_negative",
            "pld_empty",
            "pld_list_zero",
            "pld_nan",
            "labeling_duration_zero",
            "bolus_duration_negative",
        ],
    )
    def test_invalid_timing_is_rejected(self, acquisition) -> None:
        with pytest.raises(ValidationError):
            PipelineConfig(
                modality="asl", pipeline={"acquisition": acquisition}
            ).get_modality_config()


class TestQuantificationSelection:
    """``quantification: {method: ...}`` and its options."""

    @pytest.mark.parametrize("scheme", ["pcasl", "casl", "pasl"])
    @pytest.mark.parametrize(
        ("option", "value"),
        [
            ("t1_blood", 1900.0),
            ("partition_coefficient", 0.7),
            ("labeling_efficiency", 0.6),
        ],
    )
    def test_single_pld_option_changes_cbf(
        self, tmp_path, asl_files, scheme, option, value
    ) -> None:
        acquisition = {"labeling_type": scheme}
        base = _run(
            tmp_path,
            asl_files["single"],
            {"acquisition": acquisition, "quantification": {"method": "single_pld"}},
            tag="base",
        )
        changed = _run(
            tmp_path,
            asl_files["single"],
            {
                "acquisition": acquisition,
                "quantification": {"method": "single_pld", option: value},
            },
            tag="changed",
        )
        assert np.any(base["cbf"] > 0)
        assert _differs(changed["cbf"], base["cbf"])

    @pytest.mark.parametrize(
        ("block", "option", "value"),
        [
            ("acquisition", "pld", [p + 200.0 for p in MULTI_PLDS]),
            ("acquisition", "labeling_duration", 1400.0),
            ("quantification", "t1_blood", 1900.0),
            ("quantification", "t1_tissue", 1100.0),
            ("quantification", "partition_coefficient", 0.7),
            ("quantification", "labeling_efficiency", 0.6),
            ("quantification", "fitter", {"method": "lm", "max_iterations": 1}),
        ],
    )
    def test_multi_pld_value_changes_output(
        self, tmp_path, asl_files, block, option, value
    ) -> None:
        pipeline = {
            "acquisition": {"pld": MULTI_PLDS},
            "quantification": {"method": "multi_pld", "fitter": TIGHT_FITTER},
        }
        base = _run(tmp_path, asl_files["multi"], pipeline, tag="base")
        changed_pipeline = {
            **pipeline,
            block: {**pipeline[block], option: value},
        }
        changed = _run(tmp_path, asl_files["multi"], changed_pipeline, tag="changed")
        assert set(base) == {"att", "cbf", "quality_mask"}
        assert _differs(changed["cbf"], base["cbf"]) or _differs(
            changed["att"], base["att"]
        )

    def test_multi_pld_ignores_the_labeling_type(self, tmp_path, asl_files) -> None:
        """Known limitation: multi_pld runs the pCASL model for each labeling scheme."""
        quantification = {"method": "multi_pld", "fitter": TIGHT_FITTER}
        results = {
            scheme: _run(
                tmp_path,
                asl_files["multi"],
                {
                    "acquisition": {"pld": MULTI_PLDS, "labeling_type": scheme},
                    "quantification": quantification,
                },
                tag=scheme,
            )
            for scheme in ("pcasl", "pasl", "casl")
        }
        for scheme in ("pasl", "casl"):
            np.testing.assert_array_equal(
                results[scheme]["cbf"], results["pcasl"]["cbf"]
            )
            np.testing.assert_array_equal(
                results[scheme]["att"], results["pcasl"]["att"]
            )


class TestDifferenceSelection:
    """``difference: {method: ...}``."""

    def test_method_changes_cbf(self, tmp_path, asl_files) -> None:
        results = {
            method: _run(
                tmp_path,
                asl_files["single"],
                {"difference": {"method": method}},
                tag=method,
            )["cbf"]
            for method in ("pairwise", "surround", "mean")
        }
        assert _differs(results["pairwise"], results["surround"])
        assert _differs(results["mean"], results["surround"])
        # With the same number of controls and labels, the mean of the pair
        # differences is the difference of the means.
        np.testing.assert_allclose(
            results["mean"], results["pairwise"], rtol=1e-4, atol=1e-4
        )


class TestM0Selection:
    """``m0: {method: ...}`` and its options."""

    @pytest.mark.parametrize("method", ["single", "voxelwise", "reference_region"])
    @pytest.mark.parametrize(
        ("base_options", "changed_options"),
        [
            ({}, {"tr_m0": 2000.0}),
            ({"tr_m0": 2000.0}, {"tr_m0": 2000.0, "t1_tissue": 1600.0}),
            ({}, {"t2_star_tissue": 50.0}),
            (
                {"t2_star_tissue": 50.0, "te_m0": 13.0},
                {"t2_star_tissue": 50.0, "te_m0": 30.0},
            ),
        ],
        ids=["tr_m0", "t1_tissue", "t2_star_tissue", "te_m0"],
    )
    def test_option_changes_cbf(
        self, tmp_path, asl_files, method, base_options, changed_options
    ) -> None:
        base = _run(
            tmp_path,
            asl_files["single"],
            {"m0": {"method": method, **base_options}},
            tag="base",
        )
        changed = _run(
            tmp_path,
            asl_files["single"],
            {"m0": {"method": method, **changed_options}},
            tag="changed",
        )
        assert _differs(changed["cbf"], base["cbf"])

    def test_method_and_reference_region_do_not_change_cbf(
        self, tmp_path, asl_files
    ) -> None:
        """Known limitation: the pipeline discards the calibrated data.

        The quantification uses only the corrected M0 image, which is the
        same for all methods and all reference regions.
        """
        blocks = {
            "single": {"method": "single"},
            "voxelwise": {"method": "voxelwise"},
            "csf": {"method": "reference_region", "reference_region": "csf"},
            "wm": {"method": "reference_region", "reference_region": "white_matter"},
            "custom": {"method": "reference_region", "reference_region": "custom"},
        }
        results = {
            tag: _run(tmp_path, asl_files["single"], {"m0": block}, tag=tag)["cbf"]
            for tag, block in blocks.items()
        }
        for tag in blocks:
            np.testing.assert_array_equal(results[tag], results["single"])


class TestDumpDefaults:
    """``--dump-defaults asl``."""

    def test_dump_defaults_validates(self) -> None:
        raw = yaml.safe_load(dump_defaults("asl"))
        config = PipelineConfig(**raw)
        pipeline = config.get_modality_config()
        assert pipeline.acquisition.labeling_type == "pcasl"
        assert pipeline.acquisition.label_control_order == "label_first"
        assert pipeline.m0.method == "single"
        assert pipeline.difference.method == "pairwise"
        assert pipeline.quantification.method == "single_pld"

    def test_dump_defaults_content(self) -> None:
        raw = yaml.safe_load(dump_defaults("asl"))
        assert set(raw["pipeline"]) == {
            "acquisition",
            "m0",
            "difference",
            "quantification",
        }
        assert raw["pipeline"]["acquisition"] == {
            "labeling_type": "pcasl",
            "pld": 1800.0,
            "labeling_duration": 1800.0,
            "label_control_order": "label_first",
        }
        assert raw["pipeline"]["quantification"] == {
            "method": "single_pld",
            "t1_blood": 1650.0,
            "partition_coefficient": 0.9,
            "labeling_efficiency": 0.85,
        }

    def test_dump_defaults_runs_and_equals_empty_pipeline(
        self, tmp_path, asl_files
    ) -> None:
        from_dump = _run(
            tmp_path, asl_files["single"], base_text=dump_defaults("asl"), tag="dump"
        )
        from_empty = _run(tmp_path, asl_files["single"], {}, tag="empty")
        np.testing.assert_array_equal(from_dump["cbf"], from_empty["cbf"])
        assert np.any(from_dump["cbf"] > 0)

    @pytest.mark.parametrize(
        ("default_line", "changed_line"),
        [
            ("    pld: 1800.0", "    pld: 2500.0"),
            ("    t1_blood: 1650.0", "    t1_blood: 1900.0"),
            ("    tr_m0: 6000.0", "    tr_m0: 2000.0"),
        ],
        ids=["acquisition", "quantification", "m0"],
    )
    def test_value_in_dump_defaults_changes_cbf(
        self, tmp_path, asl_files, default_line, changed_line
    ) -> None:
        text = dump_defaults("asl")
        assert default_line in text
        base = _run(tmp_path, asl_files["single"], base_text=text, tag="base")
        changed = _run(
            tmp_path,
            asl_files["single"],
            base_text=text.replace(default_line, changed_line),
            tag="changed",
        )
        assert _differs(changed["cbf"], base["cbf"])


class TestUnknownKeys:
    """Unknown keys are rejected at every level of the ASL block."""

    @pytest.mark.parametrize(
        "pipeline",
        [
            {"labeling_type": "pcasl"},
            {"pld": 1800.0},
            {"label_control_order": "label_first"},
            {"m0_method": "single"},
            {"no_such_key": 1},
            {"acquisition": {"no_such_key": 1}},
            {"acquisition": {"t1_blood": 1650.0}},
            {"acquisition": {"labeling_type": "no_such_type"}},
            {"acquisition": {"labeling_scheme": "pcasl"}},
            {"acquisition": {"label_duration": 1800.0}},
            {"acquisition": {"label_control_order": "labels_first"}},
            {"quantification": {"mode": "single_pld"}},
            {"quantification": {"method": "single_pld", "t1_tissue": 1330.0}},
            {"quantification": {"method": "single_pld", "pld": 1800.0}},
            {"quantification": {"method": "multi_pld", "plds": [500.0, 1000.0]}},
            {"quantification": {"method": "multi_pld", "att_model": "buxton"}},
            {"quantification": {"method": "pcasl_single_pld"}},
            {"m0": {"method": "single", "reference_region": "csf"}},
            {"m0": {"method": "no_such_method"}},
            {"difference": {"method": "pairwise", "window": 3}},
            {"difference": {"method": "no_such_method"}},
            {
                "quantification": {
                    "method": "multi_pld",
                    "fitter": {"method": "lm", "no_such_option": 1},
                }
            },
        ],
        ids=[
            "flat_labeling_type",
            "flat_pld",
            "flat_label_control_order",
            "m0_method",
            "top_level",
            "acquisition_key",
            "acquisition_method_option",
            "acquisition_type",
            "acquisition_old_scheme_key",
            "acquisition_old_duration_key",
            "acquisition_order",
            "mode",
            "single_pld_t1_tissue",
            "single_pld_pld",
            "multi_pld_plds",
            "att_model",
            "removed_model_name",
            "single_m0_reference_region",
            "unknown_m0",
            "difference_option",
            "unknown_difference",
            "fitter_option",
        ],
    )
    def test_rejected(self, tmp_path, pipeline) -> None:
        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            yaml.safe_dump({"modality": "asl", "pipeline": pipeline}),
            encoding="utf-8",
        )
        with pytest.raises(ValidationError):
            load_config(config_path)
