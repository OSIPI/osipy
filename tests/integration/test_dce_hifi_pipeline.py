"""Integration tests for DESPOT1-HIFI in the DCE pipeline and CLI.

The T1 mapping step estimates the flip angle scale ``k_fa`` together with T1,
and the pipeline must apply that scale to the dynamic flip angle when it
converts signal to concentration. The synthetic data have an imposed,
spatially varying ``k_fa`` so that an uncorrected conversion is measurably
wrong.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import nibabel as nib
import numpy as np
import pytest
from pydantic import ValidationError

from osipy.cli.config import PipelineConfig
from osipy.cli.runner import _run_dce_from_dicom, run_pipeline
from osipy.common.aif import ParkerAIF
from osipy.common.dataset import PerfusionDataset
from osipy.common.exceptions import DataValidationError
from osipy.common.parameter_map import ParameterMap
from osipy.common.types import DCEAcquisitionParams, Modality
from osipy.common.validation.comparison import DEFAULT_TOLERANCES
from osipy.dce.config import HIFIConfig
from osipy.dce.t1_mapping.binding import BoundHIFIModel
from osipy.dce.t1_mapping.models import HIFISignalModel
from osipy.pipeline.dce_pipeline import DCEPipeline, DCEPipelineConfig

if TYPE_CHECKING:
    from pathlib import Path

# 2 IR-SPGR volumes followed by 3 SPGR volumes; None marks an SPGR volume.
HIFI_PROTOCOL: dict[str, Any] = {
    "flip_angles": [5.0, 5.0, 2.0, 5.0, 12.0],
    "tr": 5.4,
    "ti": [168.0, 1068.0, None, None, None],
    "n_readout": [160.0, 160.0, None, None, None],
    "recovery_delay": [0.0, 0.0, None, None, None],
    "kspace_center": [0.5, 0.5, None, None, None],
}
DYNAMIC_TR = 4.0  # ms
DYNAMIC_FLIP_ANGLE = 12.0  # degrees
RELAXIVITY = 4.5  # 1/(mM s)
BASELINE_FRAMES = 3


@pytest.fixture(scope="module")
def phantom() -> dict[str, Any]:
    """T1 mapping stack and dynamic series sharing one k_fa field."""
    rng = np.random.default_rng(161)
    shape = (4, 3, 2)
    n_voxels = int(np.prod(shape))
    t1 = rng.uniform(800.0, 1600.0, shape)
    k_fa = np.linspace(0.85, 1.15, n_voxels).reshape(shape)

    model = BoundHIFIModel(
        HIFISignalModel(),
        np.deg2rad(HIFI_PROTOCOL["flip_angles"]),
        HIFI_PROTOCOL["tr"],
        ti=HIFI_PROTOCOL["ti"],
        n_readout=HIFI_PROTOCOL["n_readout"],
        recovery_delay=HIFI_PROTOCOL["recovery_delay"],
        kspace_center=HIFI_PROTOCOL["kspace_center"],
    )
    truth = np.stack([t1.ravel(), np.full(n_voxels, 5000.0), k_fa.ravel()])
    t1_stack = model.predict_array_batch(truth, np).T.reshape(*shape, 5)

    # Tofts concentration curves driven by the Parker AIF.
    time = np.linspace(0.0, 300.0, 51)  # seconds
    aif = ParkerAIF()(time).concentration
    ktrans = rng.uniform(0.05, 0.25, shape)  # 1/min
    ve = rng.uniform(0.2, 0.4, shape)
    conc = np.zeros((*shape, time.size))
    dt = time[1] - time[0]
    for i in range(1, time.size):
        tau = time[i] - time[: i + 1]
        kernel = np.exp(-(ktrans / ve)[..., None] * tau / 60.0)
        conc[..., i] = ktrans / 60.0 * np.sum(aif[: i + 1] * kernel, axis=-1) * dt
    conc[..., :BASELINE_FRAMES] = 0.0

    # Dynamic SPGR signal at the actual flip angle k_fa * nominal.
    r1 = 1000.0 / t1[..., None] + RELAXIVITY * conc
    e1 = np.exp(-DYNAMIC_TR * r1 / 1000.0)
    alpha = np.deg2rad(DYNAMIC_FLIP_ANGLE) * k_fa[..., None]
    dynamic = 100.0 * np.sin(alpha) * (1 - e1) / (1 - e1 * np.cos(alpha))

    return {
        "t1": t1,
        "k_fa": k_fa,
        "t1_stack": t1_stack,
        "time": time,
        "conc": conc,
        "dynamic": dynamic,
    }


def _acquisition() -> DCEAcquisitionParams:
    return DCEAcquisitionParams(
        tr=DYNAMIC_TR,
        flip_angles=[DYNAMIC_FLIP_ANGLE],
        relaxivity=RELAXIVITY,
        baseline_frames=BASELINE_FRAMES,
    )


def _within_tolerance(estimate: np.ndarray, truth: np.ndarray) -> np.ndarray:
    tol = DEFAULT_TOLERANCES["concentration"]
    return np.abs(estimate - truth) <= tol["absolute"] + tol["relative"] * np.abs(truth)


def _t1_parameter_map(values: np.ndarray) -> ParameterMap:
    return ParameterMap(
        name="T1", symbol="T1", units="ms", values=values, affine=np.eye(4)
    )


class TestHIFIPipeline:
    """DCEPipeline with t1_mapping_method = hifi."""

    @pytest.fixture(scope="class")
    def hifi_result(self, phantom: dict[str, Any]) -> Any:
        config = DCEPipelineConfig(
            model="tofts",
            t1_mapping_method=HIFIConfig(**HIFI_PROTOCOL),
            acquisition_params=_acquisition(),
        )
        return DCEPipeline(config).run(
            dce_data=phantom["dynamic"],
            time=phantom["time"],
            t1_data=phantom["t1_stack"],
        )

    def test_config_knobs_reach_the_t1_method(
        self, phantom: dict[str, Any], hifi_result: Any
    ) -> None:
        """T1 and k_fa are recovered, so the acquisition description was used."""
        np.testing.assert_allclose(hifi_result.t1_map.values, phantom["t1"], rtol=1e-3)
        assert hifi_result.b1_map is not None
        assert hifi_result.b1_map.name == "k_fa"
        np.testing.assert_allclose(
            hifi_result.b1_map.values, phantom["k_fa"], rtol=1e-3
        )

    def test_concentration_uses_estimated_flip_angle_scale(
        self, phantom: dict[str, Any], hifi_result: Any
    ) -> None:
        assert _within_tolerance(hifi_result.concentration, phantom["conc"]).all()

    def test_matches_pipeline_given_true_t1_and_scale(
        self, phantom: dict[str, Any], hifi_result: Any
    ) -> None:
        """Same Ktrans as a run that is handed the true T1 and k_fa maps."""
        reference = DCEPipeline(
            DCEPipelineConfig(model="tofts", acquisition_params=_acquisition())
        ).run(
            dce_data=phantom["dynamic"],
            time=phantom["time"],
            t1_map=_t1_parameter_map(phantom["t1"]),
            b1_map=phantom["k_fa"],
        )
        np.testing.assert_allclose(
            hifi_result.fit_result.parameter_maps["Ktrans"].values,
            reference.fit_result.parameter_maps["Ktrans"].values,
            rtol=1e-6,
        )

    def test_corrected_t1_with_nominal_flip_angle_is_biased(
        self, phantom: dict[str, Any], hifi_result: Any
    ) -> None:
        """Why the scale must be propagated: corrected T1 alone is not enough."""
        result = DCEPipeline(
            DCEPipelineConfig(model="tofts", acquisition_params=_acquisition())
        ).run(
            dce_data=phantom["dynamic"],
            time=phantom["time"],
            t1_map=_t1_parameter_map(hifi_result.t1_map.values),
        )
        assert result.b1_map is None
        assert not _within_tolerance(result.concentration, phantom["conc"]).all()

    def test_vfa_on_the_same_data_is_biased(self, phantom: dict[str, Any]) -> None:
        result = DCEPipeline(
            DCEPipelineConfig(
                model="tofts",
                t1_mapping_method="vfa",
                acquisition_params=_acquisition(),
            )
        ).run(
            dce_data=phantom["dynamic"],
            time=phantom["time"],
            t1_data=phantom["t1_stack"][..., 2:],
            flip_angles=np.array([2.0, 5.0, 12.0]),
            tr=5.4,
        )
        assert result.b1_map is None
        assert not _within_tolerance(result.concentration, phantom["conc"]).all()

    def test_supplied_scale_takes_precedence(self, phantom: dict[str, Any]) -> None:
        config = DCEPipelineConfig(
            model="tofts",
            t1_mapping_method=HIFIConfig(**HIFI_PROTOCOL),
            acquisition_params=_acquisition(),
        )
        ones = np.ones_like(phantom["k_fa"])
        result = DCEPipeline(config).run(
            dce_data=phantom["dynamic"],
            time=phantom["time"],
            t1_data=phantom["t1_stack"],
            b1_map=ones,
        )
        np.testing.assert_array_equal(result.b1_map.values, ones)

    def test_flip_angles_and_tr_fall_back_to_run_arguments(
        self, phantom: dict[str, Any]
    ) -> None:
        protocol = {
            key: value
            for key, value in HIFI_PROTOCOL.items()
            if key not in ("flip_angles", "tr")
        }
        config = DCEPipelineConfig(
            model="tofts",
            t1_mapping_method=HIFIConfig(**protocol),
            acquisition_params=_acquisition(),
        )
        result = DCEPipeline(config).run(
            dce_data=phantom["dynamic"],
            time=phantom["time"],
            t1_data=phantom["t1_stack"],
            flip_angles=np.array(HIFI_PROTOCOL["flip_angles"]),
            tr=HIFI_PROTOCOL["tr"],
        )
        np.testing.assert_allclose(result.b1_map.values, phantom["k_fa"], rtol=1e-3)

    def test_run_arguments_fill_in_for_a_dataset(self, phantom: dict[str, Any]) -> None:
        """flip_angles/tr passed to run() are used for dataset input too."""
        protocol = {
            key: value
            for key, value in HIFI_PROTOCOL.items()
            if key not in ("flip_angles", "tr")
        }
        config = DCEPipelineConfig(
            model="tofts",
            t1_mapping_method=HIFIConfig(**protocol),
            acquisition_params=_acquisition(),
        )
        dataset = PerfusionDataset(
            data=phantom["t1_stack"],
            affine=np.eye(4),
            modality=Modality.DCE,
            time_points=np.arange(5, dtype=np.float64),
        )
        result = DCEPipeline(config).run(
            dce_data=phantom["dynamic"],
            time=phantom["time"],
            t1_data=dataset,
            flip_angles=np.array(HIFI_PROTOCOL["flip_angles"]),
            tr=HIFI_PROTOCOL["tr"],
        )
        np.testing.assert_allclose(result.b1_map.values, phantom["k_fa"], rtol=1e-3)

    def test_mask_limits_the_t1_fit(self, phantom: dict[str, Any]) -> None:
        mask = np.zeros(phantom["k_fa"].shape, dtype=bool)
        mask[:2] = True
        config = DCEPipelineConfig(
            model="tofts",
            t1_mapping_method=HIFIConfig(**HIFI_PROTOCOL),
            acquisition_params=_acquisition(),
        )
        result = DCEPipeline(config).run(
            dce_data=phantom["dynamic"],
            time=phantom["time"],
            t1_data=phantom["t1_stack"],
            mask=mask,
        )
        assert np.isnan(result.t1_map.values[~mask]).all()
        np.testing.assert_allclose(
            result.t1_map.values[mask], phantom["t1"][mask], rtol=1e-3
        )

    def test_array_input_is_refused_for_a_method_that_needs_timing(
        self, phantom: dict[str, Any]
    ) -> None:
        """Look-Locker inversion times are never invented for an array."""
        config = DCEPipelineConfig(
            model="tofts",
            t1_mapping_method="look_locker",
            acquisition_params=_acquisition(),
        )
        with pytest.raises(DataValidationError, match="needs a PerfusionDataset"):
            DCEPipeline(config).run(
                dce_data=phantom["dynamic"],
                time=phantom["time"],
                t1_data=phantom["t1_stack"],
            )

    def test_supplied_scale_with_vfa_warns(
        self, phantom: dict[str, Any], caplog: pytest.LogCaptureFixture
    ) -> None:
        """VFA does not use the scale, so T1 and the dynamic are inconsistent."""
        config = DCEPipelineConfig(
            model="tofts", t1_mapping_method="vfa", acquisition_params=_acquisition()
        )
        with caplog.at_level("WARNING", logger="osipy.pipeline.dce_pipeline"):
            DCEPipeline(config).run(
                dce_data=phantom["dynamic"],
                time=phantom["time"],
                t1_data=phantom["t1_stack"][..., 2:],
                flip_angles=np.array([2.0, 5.0, 12.0]),
                tr=5.4,
                b1_map=phantom["k_fa"],
            )
        assert "dynamic flip angle only" in caplog.text


class TestHIFICli:
    """YAML/CLI path: data.t1_data + t1_mapping_method.method = hifi."""

    @staticmethod
    def _write_inputs(tmp_path: Path, phantom: dict[str, Any]) -> Path:
        affine = np.diag([2.0, 2.0, 3.0, 1.0])
        dynamic = nib.Nifti1Image(phantom["dynamic"].astype(np.float32), affine)
        dt = float(phantom["time"][1] - phantom["time"][0])
        dynamic.header.set_zooms((2.0, 2.0, 3.0, dt))
        dynamic.header.set_xyzt_units("mm", "sec")
        nib.save(dynamic, tmp_path / "dce.nii.gz")
        nib.save(
            nib.Nifti1Image(phantom["t1_stack"].astype(np.float32), affine),
            tmp_path / "t1_stack.nii.gz",
        )
        return tmp_path / "dce.nii.gz"

    @staticmethod
    def _config(t1_method: dict[str, Any], **data: Any) -> PipelineConfig:
        return PipelineConfig(
            modality="dce",
            pipeline={
                "model": {"method": "tofts"},
                "t1_mapping_method": t1_method,
                "acquisition": {
                    "tr": DYNAMIC_TR,
                    "flip_angles": [DYNAMIC_FLIP_ANGLE],
                    "relaxivity": RELAXIVITY,
                    "baseline_frames": BASELINE_FRAMES,
                },
            },
            data=data,
            backend={"force_cpu": True},
        )

    def test_run_from_yaml_config(
        self, tmp_path: Path, phantom: dict[str, Any]
    ) -> None:
        data_path = self._write_inputs(tmp_path, phantom)
        out = tmp_path / "out"
        config = self._config(
            {"method": "hifi", **HIFI_PROTOCOL}, t1_data="t1_stack.nii.gz"
        )
        run_pipeline(config, data_path, output_dir=out)

        k_fa_image = nib.load(out / "k_fa.nii.gz")
        t1_image = nib.load(out / "t1.nii.gz")
        np.testing.assert_allclose(k_fa_image.get_fdata(), phantom["k_fa"], rtol=1e-3)
        np.testing.assert_allclose(t1_image.get_fdata(), phantom["t1"], rtol=1e-3)
        # The maps overlay on the input images.
        input_affine = nib.load(data_path).affine
        np.testing.assert_allclose(k_fa_image.affine, input_affine)
        np.testing.assert_allclose(t1_image.affine, input_affine)
        assert (out / "ktrans.nii.gz").exists()

    def test_t1_data_needs_a_method_that_describes_it(
        self, tmp_path: Path, phantom: dict[str, Any]
    ) -> None:
        data_path = self._write_inputs(tmp_path, phantom)
        config = self._config({"method": "vfa"}, t1_data="t1_stack.nii.gz")
        with pytest.raises(DataValidationError, match="describes the T1 volumes"):
            run_pipeline(config, data_path, output_dir=tmp_path / "out")

    def test_t1_map_and_t1_data_are_exclusive(
        self, tmp_path: Path, phantom: dict[str, Any]
    ) -> None:
        data_path = self._write_inputs(tmp_path, phantom)
        nib.save(
            nib.Nifti1Image(phantom["t1"].astype(np.float32), np.eye(4)),
            tmp_path / "t1_map.nii.gz",
        )
        config = self._config(
            {"method": "hifi", **HIFI_PROTOCOL},
            t1_data="t1_stack.nii.gz",
            t1_map="t1_map.nii.gz",
        )
        with pytest.raises(DataValidationError, match="not both"):
            run_pipeline(config, data_path, output_dir=tmp_path / "out")

    def test_missing_t1_data_file(
        self, tmp_path: Path, phantom: dict[str, Any]
    ) -> None:
        data_path = self._write_inputs(tmp_path, phantom)
        config = self._config(
            {"method": "hifi", **HIFI_PROTOCOL}, t1_data="does_not_exist.nii.gz"
        )
        with pytest.raises(DataValidationError, match="not found"):
            run_pipeline(config, data_path, output_dir=tmp_path / "out")

    def test_t1_data_as_a_list_of_files(
        self, tmp_path: Path, phantom: dict[str, Any]
    ) -> None:
        """Separate files are stacked in the listed order (3D and 4D mixed)."""
        data_path = self._write_inputs(tmp_path, phantom)
        affine = nib.load(data_path).affine
        stack = phantom["t1_stack"].astype(np.float32)
        parts = {
            "ir_1.nii.gz": stack[..., 0],
            "ir_2.nii.gz": stack[..., 1],
            "spgr.nii.gz": stack[..., 2:],
        }
        for name, values in parts.items():
            nib.save(nib.Nifti1Image(values, affine), tmp_path / name)
        out = tmp_path / "out"
        config = self._config({"method": "hifi", **HIFI_PROTOCOL}, t1_data=list(parts))
        run_pipeline(config, data_path, output_dir=out)

        k_fa = nib.load(out / "k_fa.nii.gz").get_fdata()
        t1 = nib.load(out / "t1.nii.gz").get_fdata()
        np.testing.assert_allclose(k_fa, phantom["k_fa"], rtol=1e-3)
        np.testing.assert_allclose(t1, phantom["t1"], rtol=1e-3)

    def test_t1_data_list_needs_one_grid(
        self, tmp_path: Path, phantom: dict[str, Any]
    ) -> None:
        data_path = self._write_inputs(tmp_path, phantom)
        stack = phantom["t1_stack"].astype(np.float32)
        nib.save(nib.Nifti1Image(stack[..., 0], np.eye(4)), tmp_path / "ir_1.nii.gz")
        nib.save(
            nib.Nifti1Image(stack[:-1, ..., 1:], np.eye(4)), tmp_path / "rest.nii.gz"
        )
        config = self._config(
            {"method": "hifi", **HIFI_PROTOCOL},
            t1_data=["ir_1.nii.gz", "rest.nii.gz"],
        )
        with pytest.raises(DataValidationError, match="must share a grid"):
            run_pipeline(config, data_path, output_dir=tmp_path / "out")

    def test_t1_data_list_with_a_missing_file(
        self, tmp_path: Path, phantom: dict[str, Any]
    ) -> None:
        data_path = self._write_inputs(tmp_path, phantom)
        config = self._config(
            {"method": "hifi", **HIFI_PROTOCOL},
            t1_data=["t1_stack.nii.gz", "does_not_exist.nii.gz"],
        )
        with pytest.raises(
            DataValidationError, match=r"not found: does_not_exist\.nii\.gz"
        ):
            run_pipeline(config, data_path, output_dir=tmp_path / "out")

    def test_t1_data_list_cannot_be_empty(self) -> None:
        with pytest.raises(ValidationError):
            self._config({"method": "hifi", **HIFI_PROTOCOL}, t1_data=[])

    def test_hifi_without_t1_data_does_not_skip_t1_mapping(
        self, tmp_path: Path, phantom: dict[str, Any]
    ) -> None:
        data_path = self._write_inputs(tmp_path, phantom)
        for t1_method in ({"method": "hifi", **HIFI_PROTOCOL}, {"method": "hifi"}):
            config = self._config(t1_method)
            with pytest.raises(DataValidationError, match=r"needs the T1 volumes"):
                run_pipeline(config, data_path, output_dir=tmp_path / "out")

    def test_hifi_with_t1_data_needs_flip_angles_and_tr(
        self, tmp_path: Path, phantom: dict[str, Any]
    ) -> None:
        data_path = self._write_inputs(tmp_path, phantom)
        protocol = {k: v for k, v in HIFI_PROTOCOL.items() if k != "tr"}
        config = self._config({"method": "hifi", **protocol}, t1_data="t1_stack.nii.gz")
        with pytest.raises(DataValidationError, match="needs tr set"):
            run_pipeline(config, data_path, output_dir=tmp_path / "out")

    def test_t1_data_bypasses_dicom_vfa_discovery(
        self, tmp_path: Path, phantom: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Explicit T1 volumes are not replaced by discovered VFA series."""
        from osipy.cli import runner

        def _fail(*args: Any, **kwargs: Any) -> None:
            msg = "DICOM VFA route taken despite data.t1_data"
            raise AssertionError(msg)

        monkeypatch.setattr(runner, "_discover_dce_dicom", lambda path: ([], None))
        monkeypatch.setattr(runner, "_run_dce_from_dicom", _fail)
        data_path = self._write_inputs(tmp_path, phantom)
        config = self._config(
            {"method": "hifi", **HIFI_PROTOCOL}, t1_data="t1_stack.nii.gz"
        )
        run_pipeline(config, data_path, output_dir=tmp_path / "out")
        assert (tmp_path / "out" / "k_fa.nii.gz").exists()

    def test_dicom_discovery_refuses_non_vfa_method(self, tmp_path: Path) -> None:
        """A hifi selection is not silently replaced by VFA on the DICOM path."""
        config = self._config({"method": "hifi", **HIFI_PROTOCOL})
        with pytest.raises(DataValidationError, match="DICOM discovery"):
            _run_dce_from_dicom(
                config, config.get_modality_config(), ([], None), tmp_path, tmp_path
            )
