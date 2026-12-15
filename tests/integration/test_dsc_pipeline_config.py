"""Tests for the DSC component types in the pipeline and in the CLI.

The pipeline tests build ``DSCPipelineConfig`` from names and from config
instances. The CLI tests write a YAML config, run the real runner function
on small synthetic NIfTI data, and read the output maps. A value that is not
the default must change the result, unless the test states why it cannot.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import nibabel as nib
import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from osipy.cli.config import DSCPipelineYAML, dump_defaults, load_config
from osipy.cli.runner import run_pipeline
from osipy.common.exceptions import DataValidationError
from osipy.common.types import DCEAcquisitionParams, DSCAcquisitionParams
from osipy.dsc import (
    DECONVOLUTION_METHODS,
    LEAKAGE_METHODS,
    BSWConfig,
    CSVDConfig,
    OSVDConfig,
    SSVDConfig,
    TikhonovConfig,
    compute_perfusion_maps,
    correct_leakage,
    signal_to_delta_r2,
)
from osipy.pipeline import DSCPipeline, DSCPipelineConfig, run_analysis
from tests.conftest import generate_synthetic_dsc_data

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.integration

MAP_NAMES = ("cbv", "cbf", "mtt", "ttp", "tmax", "delay")


@pytest.fixture(scope="module")
def dsc_data() -> dict[str, Any]:
    """Small DSC series from the shared generator, as float64 arrays."""
    data = generate_synthetic_dsc_data(shape=(12, 12, 2), n_timepoints=60)
    return {
        "signal": data["signal"].astype(np.float64),
        "time": data["time"].astype(np.float64),
        "mask": data["mask"],
    }


def _values(result: Any) -> np.ndarray:
    maps = result.perfusion_maps
    return np.stack([getattr(maps, name).values for name in MAP_NAMES])


def _run_pipeline(data: dict[str, Any], **config: Any) -> Any:
    return DSCPipeline(DSCPipelineConfig(**config)).run(
        data["signal"], data["time"], mask=data["mask"]
    )


class TestDSCPipelineConfig:
    """``DSCPipelineConfig`` resolves and validates its selections."""

    def test_defaults(self) -> None:
        config = DSCPipelineConfig()
        assert config.acquisition_params == DSCAcquisitionParams(
            te=30.0, baseline_frames=10
        )
        assert config.leakage == BSWConfig()
        assert config.deconvolution == OSVDConfig()
        assert config.hematocrit_ratio == 0.73

    def test_names_resolve_to_default_configs(self) -> None:
        config = DSCPipelineConfig(leakage="none", deconvolution="tikhonov")
        assert config.leakage == LEAKAGE_METHODS.to_config("none")
        assert config.deconvolution == TikhonovConfig()

    def test_config_instances_are_kept(self) -> None:
        leakage = BSWConfig(use_t1_correction=False)
        deconvolution = SSVDConfig(threshold=0.1)
        config = DSCPipelineConfig(leakage=leakage, deconvolution=deconvolution)
        assert config.leakage is leakage
        assert config.deconvolution is deconvolution

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"deconvolution": "no_such_method"},
            {"leakage": "bidirectional"},
            {"deconvolution": BSWConfig()},
            {"leakage": OSVDConfig()},
            {"acquisition_params": DCEAcquisitionParams()},
            {"acquisition_params": DSCAcquisitionParams()},
        ],
    )
    def test_invalid_selection_raises(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises(DataValidationError):
            DSCPipelineConfig(**kwargs)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"acquisition_params": DSCAcquisitionParams(te=0.0)},
            {"acquisition_params": DSCAcquisitionParams(te=-30.0)},
            {"acquisition_params": DSCAcquisitionParams(te=float("nan"))},
            {"acquisition_params": DSCAcquisitionParams(te=float("inf"))},
            {"acquisition_params": DSCAcquisitionParams(te="30")},  # type: ignore[arg-type]
            {"acquisition_params": DSCAcquisitionParams(te=30.0, baseline_frames=0)},
            {"acquisition_params": DSCAcquisitionParams(te=30.0, baseline_frames=-2)},
            {
                "acquisition_params": DSCAcquisitionParams(
                    te=30.0,
                    baseline_frames=2.5,  # type: ignore[arg-type]
                )
            },
            {"hematocrit_ratio": 0.0},
            {"hematocrit_ratio": -0.5},
            {"hematocrit_ratio": float("nan")},
        ],
    )
    def test_invalid_acquisition_or_ratio_raises(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises(DataValidationError):
            DSCPipelineConfig(**kwargs)

    def test_numpy_scalars_are_accepted(self) -> None:
        config = DSCPipelineConfig(
            acquisition_params=DSCAcquisitionParams(
                te=np.float32(25.0),  # type: ignore[arg-type]
                baseline_frames=np.int64(8),  # type: ignore[arg-type]
            ),
            hematocrit_ratio=np.float64(0.45),  # type: ignore[arg-type]
        )
        assert config.acquisition_params is not None
        assert config.acquisition_params.te == 25.0

    @pytest.mark.parametrize("field", ["leakage", "deconvolution"])
    def test_selection_of_wrong_type_raises(self, field: str) -> None:
        with pytest.raises(TypeError):
            DSCPipelineConfig(**{field: None})


class TestDSCPipelineSelections:
    """Each selection of the pipeline reaches its component."""

    def test_pipeline_matches_the_component_functions(
        self, dsc_data: dict[str, Any]
    ) -> None:
        """The pipeline gives the result of the three functions in sequence."""
        signal, time, mask = dsc_data["signal"], dsc_data["time"], dsc_data["mask"]
        aif_signal = signal[mask].mean(axis=0)
        config = DSCPipelineConfig(
            acquisition_params=DSCAcquisitionParams(te=25.0, baseline_frames=8),
            leakage=BSWConfig(use_t1_correction=False),
            deconvolution=CSVDConfig(threshold=0.1),
            hematocrit_ratio=0.45,
        )
        result = DSCPipeline(config).run(signal, time, aif_signal=aif_signal, mask=mask)

        delta_r2 = signal_to_delta_r2(signal, 25.0, baseline_frames=8)
        aif = signal_to_delta_r2(aif_signal, 25.0, baseline_frames=8)
        corrected = correct_leakage(
            delta_r2, aif, time, mask, method=BSWConfig(use_t1_correction=False)
        ).corrected_delta_r2
        expected = compute_perfusion_maps(
            corrected,
            aif,
            time,
            mask,
            deconvolution=CSVDConfig(threshold=0.1),
            hematocrit_ratio=0.45,
        )

        np.testing.assert_array_equal(result.aif, aif)
        np.testing.assert_array_equal(result.delta_r2, corrected)
        for name in MAP_NAMES:
            np.testing.assert_array_equal(
                getattr(result.perfusion_maps, name).values,
                getattr(expected, name).values,
            )

    def test_te_scales_delta_r2(self, dsc_data: dict[str, Any]) -> None:
        base = _run_pipeline(
            dsc_data,
            acquisition_params=DSCAcquisitionParams(te=30.0),
            leakage="none",
        )
        short = _run_pipeline(
            dsc_data,
            acquisition_params=DSCAcquisitionParams(te=15.0),
            leakage="none",
        )
        np.testing.assert_allclose(short.delta_r2, 2.0 * base.delta_r2, rtol=1e-10)

    def test_baseline_frames_changes_delta_r2(self, dsc_data: dict[str, Any]) -> None:
        base = _run_pipeline(dsc_data, leakage="none")
        fewer = _run_pipeline(
            dsc_data,
            acquisition_params=DSCAcquisitionParams(te=30.0, baseline_frames=4),
            leakage="none",
        )
        assert not np.allclose(fewer.delta_r2, base.delta_r2)

    def test_leakage_none_keeps_delta_r2(self, dsc_data: dict[str, Any]) -> None:
        uncorrected = _run_pipeline(dsc_data, leakage="none")
        corrected = _run_pipeline(dsc_data, leakage="bsw")
        expected = signal_to_delta_r2(dsc_data["signal"], 30.0, baseline_frames=10)
        np.testing.assert_array_equal(uncorrected.delta_r2, expected)
        assert not np.allclose(corrected.delta_r2, uncorrected.delta_r2)

    @pytest.mark.parametrize(
        "leakage",
        [
            BSWConfig(use_t1_correction=False),
            BSWConfig(use_t2_correction=False),
            BSWConfig(fitting_range=(12, 40)),
        ],
    )
    def test_leakage_options_change_the_result(
        self, dsc_data: dict[str, Any], leakage: BSWConfig
    ) -> None:
        base = _run_pipeline(dsc_data)
        changed = _run_pipeline(dsc_data, leakage=leakage)
        assert not np.allclose(changed.delta_r2, base.delta_r2)

    @pytest.mark.parametrize("method", ["sSVD", "cSVD", "oSVD", "tikhonov"])
    def test_each_deconvolution_method_runs(
        self, dsc_data: dict[str, Any], method: str
    ) -> None:
        result = _run_pipeline(dsc_data, deconvolution=method)
        mask = dsc_data["mask"]
        assert result.config.deconvolution == DECONVOLUTION_METHODS.to_config(method)
        assert np.all(np.isfinite(_values(result)))
        assert np.any(result.perfusion_maps.cbf.values[mask] > 0)

    @pytest.mark.parametrize(
        ("default", "changed"),
        [
            (SSVDConfig(), SSVDConfig(threshold=0.05)),
            (CSVDConfig(), CSVDConfig(threshold=0.05)),
            (TikhonovConfig(), TikhonovConfig(lambda_=5.0)),
            # A target that no candidate threshold reaches: each voxel then
            # uses the fallback threshold.
            (OSVDConfig(), OSVDConfig(oscillation_index=1e-9)),
            (
                OSVDConfig(oscillation_index=1e-9),
                OSVDConfig(oscillation_index=1e-9, default_threshold=0.05),
            ),
        ],
    )
    def test_deconvolution_options_change_the_result(
        self, dsc_data: dict[str, Any], default: Any, changed: Any
    ) -> None:
        base = _run_pipeline(dsc_data, deconvolution=default)
        other = _run_pipeline(dsc_data, deconvolution=changed)
        assert not np.allclose(
            other.perfusion_maps.cbf.values, base.perfusion_maps.cbf.values
        )

    def test_hematocrit_ratio_scales_cbv(self, dsc_data: dict[str, Any]) -> None:
        base = _run_pipeline(dsc_data)
        changed = _run_pipeline(dsc_data, hematocrit_ratio=0.365)
        np.testing.assert_allclose(
            changed.perfusion_maps.cbv.values,
            0.5 * base.perfusion_maps.cbv.values,
            rtol=1e-10,
        )

    def test_run_analysis_accepts_the_pipeline_fields(
        self, dsc_data: dict[str, Any]
    ) -> None:
        expected = _run_pipeline(
            dsc_data,
            acquisition_params=DSCAcquisitionParams(te=25.0),
            leakage="none",
            deconvolution=SSVDConfig(threshold=0.1),
        )
        result = run_analysis(
            dsc_data["signal"],
            "dsc",
            time=dsc_data["time"],
            mask=dsc_data["mask"],
            acquisition_params=DSCAcquisitionParams(te=25.0),
            leakage="none",
            deconvolution=SSVDConfig(threshold=0.1),
        )
        np.testing.assert_array_equal(
            result.parameter_maps["CBF"].values, expected.perfusion_maps.cbf.values
        )
        with pytest.raises(DataValidationError, match="Unknown deconvolution method"):
            run_analysis(
                dsc_data["signal"],
                "dsc",
                time=dsc_data["time"],
                deconvolution="nope",
            )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def dsc_files(
    tmp_path_factory: pytest.TempPathFactory, dsc_data: dict[str, Any]
) -> dict[str, Any]:
    """Write the DSC series and the mask to disk."""
    root = tmp_path_factory.mktemp("dsc_cli")
    dt = float(dsc_data["time"][1] - dsc_data["time"][0])
    image = nib.Nifti1Image(dsc_data["signal"].astype(np.float32), np.eye(4))
    image.header.set_zooms((1.0, 1.0, 1.0, dt))
    image.header.set_xyzt_units("mm", "sec")
    nib.save(image, str(root / "dsc.nii.gz"))
    nib.save(
        nib.Nifti1Image(dsc_data["mask"].astype(np.uint8), np.eye(4)),
        str(root / "mask.nii.gz"),
    )
    return {"data": root / "dsc.nii.gz"}


def _run_cli(
    tmp_path: Path,
    data_file: Path,
    pipeline: dict[str, Any] | None = None,
    *,
    tag: str = "run",
    base_text: str | None = None,
) -> dict[str, np.ndarray]:
    """Write the YAML, run the runner, and return the output maps."""
    if base_text is None:
        config: dict[str, Any] = {"modality": "dsc", "pipeline": pipeline or {}}
    else:
        config = yaml.safe_load(base_text)
        config["pipeline"].update(pipeline or {})
    config.setdefault("data", {})
    config["data"]["mask"] = "mask.nii.gz"

    config_path = tmp_path / f"{tag}.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    out_dir = tmp_path / tag
    run_pipeline(load_config(config_path), data_file, output_dir=out_dir)
    return {
        path.name.removesuffix(".nii.gz"): np.asarray(nib.load(str(path)).dataobj)
        for path in sorted(out_dir.glob("*.nii.gz"))
    }


def _differs(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> bool:
    return any(
        not np.allclose(a[name].astype(float), b[name].astype(float), rtol=1e-5)
        for name in MAP_NAMES
    )


class TestDSCCLI:
    """The YAML blocks reach the pipeline and the components."""

    def test_template_runs_and_gives_the_default_result(
        self, tmp_path: Path, dsc_files: dict[str, Any]
    ) -> None:
        template = dump_defaults("dsc")
        assert "  leakage:\n    method: bsw  # bsw | none\n" in template
        assert (
            "  deconvolution:\n    method: oSVD  # cSVD | oSVD | sSVD | tikhonov\n"
            in template
        )
        assert "  acquisition:\n    te: 30.0" in template

        from_template = _run_cli(
            tmp_path, dsc_files["data"], tag="template", base_text=template
        )
        from_empty = _run_cli(tmp_path, dsc_files["data"], tag="empty")

        assert set(MAP_NAMES) <= set(from_template)
        for name in MAP_NAMES:
            np.testing.assert_array_equal(from_template[name], from_empty[name])

    def test_cli_matches_the_python_pipeline(
        self, tmp_path: Path, dsc_files: dict[str, Any], dsc_data: dict[str, Any]
    ) -> None:
        pipeline = {
            "acquisition": {"te": 25.0, "baseline_frames": 8},
            "leakage": {"method": "bsw", "use_t2_correction": False},
            "deconvolution": {"method": "sSVD", "threshold": 0.1},
            "hematocrit_ratio": 0.45,
        }
        maps = _run_cli(tmp_path, dsc_files["data"], pipeline)

        # The CLI reads the float32 series from disk.
        signal = np.asarray(nib.load(str(dsc_files["data"])).dataobj)
        result = DSCPipeline(
            DSCPipelineConfig(
                acquisition_params=DSCAcquisitionParams(te=25.0, baseline_frames=8),
                leakage=BSWConfig(use_t2_correction=False),
                deconvolution=SSVDConfig(threshold=0.1),
                hematocrit_ratio=0.45,
            )
        ).run(signal, dsc_data["time"], mask=dsc_data["mask"])
        for name in MAP_NAMES:
            np.testing.assert_allclose(
                maps[name],
                getattr(result.perfusion_maps, name).values,
                rtol=1e-4,
                atol=1e-6,
            )

    def test_every_yaml_key_reaches_the_pipeline_config(
        self,
        tmp_path: Path,
        dsc_files: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The runner passes each key of the YAML to ``DSCPipelineConfig``."""
        seen: list[DSCPipelineConfig] = []
        original = DSCPipeline.run

        def spy(self: DSCPipeline, *args: Any, **kwargs: Any) -> Any:
            seen.append(self.config)
            return original(self, *args, **kwargs)

        monkeypatch.setattr(DSCPipeline, "run", spy)
        _run_cli(
            tmp_path,
            dsc_files["data"],
            {
                "acquisition": {"te": 22.0, "baseline_frames": 7},
                "leakage": {
                    "method": "bsw",
                    "use_t1_correction": False,
                    "use_t2_correction": False,
                    "fitting_range": [12, 40],
                },
                "deconvolution": {
                    "method": "oSVD",
                    "oscillation_index": 0.05,
                    "default_threshold": 0.1,
                },
                "hematocrit_ratio": 0.5,
            },
        )

        assert len(seen) == 1
        config = seen[0]
        assert config.acquisition_params == DSCAcquisitionParams(
            te=22.0, baseline_frames=7
        )
        assert config.leakage == BSWConfig(
            use_t1_correction=False, use_t2_correction=False, fitting_range=(12, 40)
        )
        assert config.deconvolution == OSVDConfig(
            oscillation_index=0.05, default_threshold=0.1
        )
        assert config.hematocrit_ratio == 0.5

    @pytest.mark.parametrize(
        "pipeline",
        [
            {"acquisition": {"baseline_frames": 4}},
            {"leakage": {"method": "none"}},
            {"leakage": {"use_t1_correction": False}},
            {"leakage": {"use_t2_correction": False}},
            {"leakage": {"fitting_range": [12, 40]}},
            {"deconvolution": {"method": "sSVD"}},
            {"deconvolution": {"method": "tikhonov"}},
            {"deconvolution": {"oscillation_index": 1e-9}},
            {"hematocrit_ratio": 0.45},
        ],
        ids=[
            "baseline_frames",
            "leakage-none",
            "leakage-no_t1",
            "leakage-no_t2",
            "leakage-fitting_range",
            "deconvolution-sSVD",
            "deconvolution-tikhonov",
            "deconvolution-oscillation_index",
            "hematocrit_ratio",
        ],
    )
    def test_value_that_is_not_the_default_changes_the_maps(
        self, tmp_path: Path, dsc_files: dict[str, Any], pipeline: dict[str, Any]
    ) -> None:
        base = _run_cli(tmp_path, dsc_files["data"], tag="base")
        changed = _run_cli(tmp_path, dsc_files["data"], pipeline, tag="changed")
        assert _differs(base, changed)

    @pytest.mark.parametrize(
        ("default", "changed"),
        [
            ({"method": "sSVD"}, {"method": "sSVD", "threshold": 0.05}),
            ({"method": "cSVD"}, {"method": "cSVD", "threshold": 0.05}),
            ({"method": "tikhonov"}, {"method": "tikhonov", "lambda_": 5.0}),
            (
                {"method": "oSVD", "oscillation_index": 1e-9},
                {
                    "method": "oSVD",
                    "oscillation_index": 1e-9,
                    "default_threshold": 0.05,
                },
            ),
        ],
        ids=["sSVD-threshold", "cSVD-threshold", "tikhonov-lambda", "oSVD-fallback"],
    )
    def test_deconvolution_option_changes_the_maps(
        self,
        tmp_path: Path,
        dsc_files: dict[str, Any],
        default: dict[str, Any],
        changed: dict[str, Any],
    ) -> None:
        base = _run_cli(
            tmp_path, dsc_files["data"], {"deconvolution": default}, tag="base"
        )
        other = _run_cli(
            tmp_path, dsc_files["data"], {"deconvolution": changed}, tag="changed"
        )
        assert _differs(base, other)

    def test_te_does_not_change_the_maps_of_a_data_driven_aif(
        self, tmp_path: Path, dsc_files: dict[str, Any]
    ) -> None:
        """The echo time scales the tissue curves and the AIF by one factor.

        The CLI takes the AIF from the data, thus the factor cancels in each
        perfusion map. ``test_every_yaml_key_reaches_the_pipeline_config``
        shows that the value reaches the pipeline.
        """
        base = _run_cli(tmp_path, dsc_files["data"], tag="base")
        changed = _run_cli(
            tmp_path, dsc_files["data"], {"acquisition": {"te": 15.0}}, tag="changed"
        )
        assert not _differs(base, changed)

    @pytest.mark.parametrize(
        "pipeline",
        [
            {"deconvolution": {"method": "sSVD", "oscillation_index": 0.05}},
            {"deconvolution": {"method": "lm"}},
            {"leakage": {"method": "none", "fitting_range": [1, 5]}},
            {"leakage": {"fitting_range": [1, 2, 3]}},
            {"normalization": {"method": "mean"}},
        ],
    )
    def test_invalid_config_is_rejected(
        self, tmp_path: Path, pipeline: dict[str, Any]
    ) -> None:
        config_path = tmp_path / "bad.yaml"
        config_path.write_text(
            yaml.safe_dump({"modality": "dsc", "pipeline": pipeline}), encoding="utf-8"
        )
        with pytest.raises(ValidationError):
            load_config(config_path)

    def test_yaml_model_round_trip(self) -> None:
        config = DSCPipelineYAML(
            leakage={"method": "bsw", "fitting_range": [10, 50]},
            deconvolution={"method": "tikhonov", "lambda_": 0.5},
        )
        for mode in ("python", "json"):
            assert DSCPipelineYAML.model_validate(config.model_dump(mode=mode)) == (
                config
            )
        assert config.leakage == LEAKAGE_METHODS.to_config(
            BSWConfig(fitting_range=(10, 50))
        )
