"""Cases of the golden-output regression test.

A case is an id and a function that calls the public osipy API on small
synthetic data and returns the result. ``flatten()`` turns the result into
named arrays. The cases for the registered components come from the
registries when ``all_cases()`` runs, thus a new component gets a case
without a change to this file.

The inputs come from the shared generators in ``tests/conftest.py`` with a
fixed seed.
"""

from __future__ import annotations

import dataclasses
import tempfile
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from tests.conftest import (
    generate_asl_multi_pld_signal,
    generate_asl_single_pld_signal,
    generate_synthetic_asl_data,
    generate_synthetic_dce_data,
    generate_synthetic_dsc_data,
    generate_synthetic_ivim_data,
)

if TYPE_CHECKING:
    from collections.abc import Callable

SHAPE = (6, 6, 2)
TR_MS = 5.0
FLIP_ANGLE_DEG = 15.0
VFA_FLIP_ANGLES = (2.0, 5.0, 10.0, 15.0)
RELAXIVITY = 4.5
MULTI_PLDS = (500.0, 1000.0, 1500.0, 2000.0, 2500.0)
MAX_DEPTH = 5


@dataclasses.dataclass(frozen=True)
class Case:
    """One regression case: an id and the function that makes its result."""

    id: str
    run: Callable[[], Any]


# ---------------------------------------------------------------------------
# Result to named arrays
# ---------------------------------------------------------------------------


def _to_numpy(value: Any) -> np.ndarray:
    """Return a numpy array for a numpy or cupy array."""
    if hasattr(value, "get") and hasattr(value, "__cuda_array_interface__"):
        return np.asarray(value.get())
    return np.asarray(value)


def flatten(result: Any) -> dict[str, np.ndarray]:
    """Return the numeric content of a result as named numpy arrays.

    Arrays, numbers, mappings, sequences, dataclasses and pydantic models
    are read. Strings, callables and ``None`` are ignored.
    """
    out: dict[str, np.ndarray] = {}
    _flatten(result, "", out, 0)
    return out


def _flatten(value: Any, key: str, out: dict[str, np.ndarray], depth: int) -> None:
    if value is None or isinstance(value, (str, bytes, Path)) or callable(value):
        return
    if depth > MAX_DEPTH:
        return
    name = key or "value"
    if isinstance(value, np.ndarray) or hasattr(value, "__cuda_array_interface__"):
        array = _to_numpy(value)
        if array.dtype.kind in "biufc":
            out[name] = array
        return
    if isinstance(value, (bool, int, float, complex, np.generic)):
        out[name] = np.asarray(value)
        return
    if isinstance(value, dict):
        for item_key in sorted(value, key=str):
            _flatten(value[item_key], f"{key}.{item_key}".lstrip("."), out, depth + 1)
        return
    if isinstance(value, (list, tuple)):
        if value and all(isinstance(item, (bool, int, float)) for item in value):
            out[name] = np.asarray(value)
            return
        for index, item in enumerate(value):
            _flatten(item, f"{key}.{index}".lstrip("."), out, depth + 1)
        return
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        for field in dataclasses.fields(value):
            child = getattr(value, field.name, None)
            _flatten(child, f"{key}.{field.name}".lstrip("."), out, depth + 1)
        return
    if hasattr(value, "model_dump"):
        _flatten(value.model_dump(), key, out, depth + 1)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


@cache
def dce_inputs() -> dict[str, Any]:
    """DCE concentration curves, the SPGR signal, VFA and Look-Locker data."""
    truth = generate_synthetic_dce_data(shape=SHAPE, n_timepoints=40)
    concentration = truth["signal"].astype(np.float64)
    concentration[..., 0] = 0.0
    t1 = truth["t1_map"].astype(np.float64)
    time = truth["time"].astype(np.float64) * 60.0
    mask = truth["mask"].astype(bool)

    def spgr(flip_deg: float, r1: np.ndarray) -> np.ndarray:
        e1 = np.exp(-(TR_MS / 1000.0) * r1)
        alpha = np.deg2rad(flip_deg)
        return 1000.0 * np.sin(alpha) * (1.0 - e1) / (1.0 - e1 * np.cos(alpha))

    signal = spgr(
        FLIP_ANGLE_DEG, 1000.0 / t1[..., np.newaxis] + RELAXIVITY * concentration
    )
    vfa = np.stack([spgr(angle, 1000.0 / t1) for angle in VFA_FLIP_ANGLES], axis=-1)
    ti_ms = np.array([100.0, 300.0, 600.0, 1000.0, 1600.0, 2500.0, 4000.0])
    look_locker = np.abs(1000.0 * (1.0 - 2.0 * np.exp(-ti_ms / t1[..., np.newaxis])))
    return {
        "concentration": concentration,
        "signal": signal,
        "t1": t1,
        "time": time,
        "aif": truth["aif"].astype(np.float64),
        "mask": mask,
        "vfa": vfa,
        "look_locker": look_locker,
        "ti_ms": ti_ms,
    }


@cache
def artery_inputs() -> dict[str, Any]:
    """DCE concentration data that holds a block of arterial voxels."""
    from osipy.common.aif import ParkerAIF
    from osipy.dce.models.tofts import ToftsModel

    time = np.arange(0.0, 150.0, 1.5)
    artery = ParkerAIF().get_concentration(time)
    tissue = ToftsModel().predict(time, artery, {"Ktrans": 0.2, "ve": 0.3})
    concentration = np.tile(tissue, (*SHAPE, 1))
    concentration[1:3, 1:3, 0, :] = artery
    return {"concentration": concentration, "time": time}


@cache
def dsc_inputs() -> dict[str, Any]:
    """DSC signal, delta-R2* curves and the AIF."""
    data = generate_synthetic_dsc_data(shape=SHAPE, n_timepoints=60)
    out = {key: np.asarray(value, dtype=np.float64) for key, value in data.items()}
    out["mask"] = data["mask"].astype(bool)
    white_matter = out["mask"].copy()
    white_matter[SHAPE[0] // 2 :] = False
    out["white_matter"] = white_matter
    return out


@cache
def asl_inputs() -> dict[str, Any]:
    """Single-PLD and multi-PLD ASL data without noise."""
    truth = generate_synthetic_asl_data(shape=SHAPE)
    mask = truth["mask"].astype(bool)
    cbf = truth["cbf"].astype(np.float64)
    att_ms = truth["att"].astype(np.float64) * 1000.0
    m0 = np.where(mask, truth["m0"].astype(np.float64), 1000.0)

    delta_single = generate_asl_single_pld_signal(cbf, m0)
    # 4 label/control pairs, label first, with a drift of the baseline.
    interleaved = np.empty((*SHAPE, 8))
    for k in range(8):
        interleaved[..., k] = m0 + 0.2 * k**2 - (delta_single if k % 2 == 0 else 0.0)
    delta_multi = generate_asl_multi_pld_signal(MULTI_PLDS, cbf, att_ms, m0)
    return {
        "mask": mask,
        "m0": m0,
        "delta_single": delta_single,
        "delta_multi": delta_multi,
        "interleaved": interleaved,
        "context": ["label", "control"] * 4,
        "label_single": interleaved[..., 0::2],
        "control_single": interleaved[..., 1::2],
        "label_multi": m0[..., np.newaxis] - delta_multi,
        "control_multi": np.repeat(m0[..., np.newaxis], len(MULTI_PLDS), axis=-1),
    }


@cache
def ivim_inputs() -> dict[str, Any]:
    """IVIM signal with noise and the b-values."""
    data = generate_synthetic_ivim_data(shape=SHAPE)
    return {
        "signal": data["signal"].astype(np.float64),
        "b_values": data["b_values"].astype(np.float64),
        "mask": data["mask"].astype(bool),
    }


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------


def _dce_cases() -> list[Case]:
    from osipy.common.aif import POPULATION_AIFS
    from osipy.common.aif.sources import DetectedAIFSourceConfig
    from osipy.common.dataset import PerfusionDataset
    from osipy.common.fitting import FITTERS
    from osipy.common.parameter_map import ParameterMap
    from osipy.common.types import DCEAcquisitionParams, Modality
    from osipy.dce import (
        CONCENTRATION_MODELS,
        DCE_MODELS,
        T1_METHODS,
        compute_t1_map,
        fit_model,
        signal_to_concentration,
    )
    from osipy.pipeline import DCEPipeline, DCEPipelineConfig

    def acquisition() -> DCEAcquisitionParams:
        return DCEAcquisitionParams(
            tr=TR_MS,
            flip_angles=[FLIP_ANGLE_DEG],
            baseline_frames=1,
            relaxivity=RELAXIVITY,
        )

    def t1_map() -> ParameterMap:
        return ParameterMap(
            name="T1",
            symbol="T1",
            units="ms",
            values=dce_inputs()["t1"],
            affine=np.eye(4),
        )

    def fit(model: str, fitter: str, **kwargs: Any) -> Any:
        d = dce_inputs()
        return fit_model(
            model,
            d["concentration"],
            d["aif"],
            d["time"],
            mask=d["mask"],
            fitter=fitter,
            **kwargs,
        )

    def t1(method: str) -> Any:
        d = dce_inputs()
        if T1_METHODS.component_class(method).needs_flip_angles:
            return compute_t1_map(
                signal=d["vfa"],
                flip_angles=list(VFA_FLIP_ANGLES),
                tr=TR_MS,
                method=method,
            )
        dataset = PerfusionDataset(
            data=d["look_locker"],
            affine=np.eye(4),
            modality=Modality.DCE,
            time_points=d["ti_ms"] / 1000.0,
        )
        return compute_t1_map(dataset, method=method)

    def pipeline(**config: Any) -> Any:
        d = dce_inputs()
        return DCEPipeline(DCEPipelineConfig(**config)).run(
            d["concentration"], d["time"], mask=d["mask"]
        )

    def pipeline_signal() -> Any:
        d = dce_inputs()
        config = DCEPipelineConfig(acquisition_params=acquisition())
        return DCEPipeline(config).run(
            d["signal"], d["time"], t1_map=t1_map(), mask=d["mask"]
        )

    def pipeline_detected() -> Any:
        d = artery_inputs()
        config = DCEPipelineConfig(model="tofts", aif=DetectedAIFSourceConfig())
        return DCEPipeline(config).run(d["concentration"], d["time"])

    cases = [
        Case(f"dce.fit.{model}.{fitter}", lambda m=model, f=fitter: fit(m, f))
        for model in DCE_MODELS.names()
        for fitter in FITTERS.names()
    ]
    cases.append(
        Case(
            "dce.fit.extended_tofts.delay",
            lambda: fit("extended_tofts", "lm", fit_delay=True),
        )
    )
    cases += [
        Case(
            f"dce.aif.{name}",
            lambda n=name: POPULATION_AIFS.create(n)(dce_inputs()["time"]),
        )
        for name in POPULATION_AIFS.names()
    ]
    cases += [
        Case(f"dce.t1.{name}", lambda n=name: t1(n)) for name in T1_METHODS.names()
    ]
    cases += [
        Case(
            f"dce.concentration.{name}",
            lambda n=name: signal_to_concentration(
                dce_inputs()["signal"], t1_map(), acquisition(), method=n
            ),
        )
        for name in CONCENTRATION_MODELS.names()
    ]

    def pipeline_provided() -> Any:
        d = dce_inputs()
        config = DCEPipelineConfig(aif="provided")
        return DCEPipeline(config).run(
            d["concentration"], d["time"], aif=d["aif"], mask=d["mask"]
        )

    cases += [
        Case("dce.pipeline.aif_source.population", lambda: pipeline(aif="population")),
        Case("dce.pipeline.aif_source.provided", pipeline_provided),
    ]
    cases += [
        Case("dce.pipeline.signal", pipeline_signal),
        Case("dce.pipeline.fit_delay", lambda: pipeline(fit_delay=True)),
        Case("dce.pipeline.detected_aif", pipeline_detected),
    ]
    return cases


def _dsc_cases() -> list[Case]:
    from osipy.common.types import DSCAcquisitionParams
    from osipy.dsc import (
        DECONVOLUTION_METHODS,
        LEAKAGE_METHODS,
        NORMALIZATION_METHODS,
        compute_perfusion_maps,
        correct_leakage,
        normalize_to_white_matter,
    )
    from osipy.pipeline import DSCPipeline, DSCPipelineConfig

    def maps(method: str) -> Any:
        d = dsc_inputs()
        return compute_perfusion_maps(
            d["delta_r2"], d["aif"], d["time"], mask=d["mask"], deconvolution=method
        )

    def deconvolve(method: str) -> Any:
        d = dsc_inputs()
        return DECONVOLUTION_METHODS.create(method).deconvolve(
            d["delta_r2"], d["aif"], d["time"], mask=d["mask"]
        )

    def leakage(method: str) -> Any:
        d = dsc_inputs()
        return correct_leakage(
            d["delta_r2"], d["aif"], d["time"], mask=d["mask"], method=method
        )

    def normalize(method: str) -> Any:
        d = dsc_inputs()
        return normalize_to_white_matter(
            maps("oSVD").cbv, d["white_matter"], method=method
        )

    def pipeline(**config: Any) -> Any:
        d = dsc_inputs()
        config.setdefault(
            "acquisition_params", DSCAcquisitionParams(te=30.0, baseline_frames=5)
        )
        return DSCPipeline(DSCPipelineConfig(**config)).run(
            d["signal"], d["time"], mask=d["mask"]
        )

    cases: list[Case] = []
    for name in DECONVOLUTION_METHODS.names():
        cases += [
            Case(f"dsc.maps.{name}", lambda n=name: maps(n)),
            Case(f"dsc.deconvolve.{name}", lambda n=name: deconvolve(n)),
            Case(
                f"dsc.pipeline.deconvolution.{name}",
                lambda n=name: pipeline(deconvolution=n),
            ),
        ]
    for name in LEAKAGE_METHODS.names():
        cases += [
            Case(f"dsc.leakage.{name}", lambda n=name: leakage(n)),
            Case(f"dsc.pipeline.leakage.{name}", lambda n=name: pipeline(leakage=n)),
        ]
    cases += [
        Case(f"dsc.normalize.{name}", lambda n=name: normalize(n))
        for name in NORMALIZATION_METHODS.names()
    ]
    return cases


def _asl_cases() -> list[Case]:
    from osipy.asl import (
        DIFFERENCE_METHODS,
        M0_CALIBRATIONS,
        QUANTIFICATION_METHODS,
        apply_m0_calibration,
        compute_control_label_difference,
        quantify_cbf,
    )
    from osipy.common.types import ASLAcquisitionParams
    from osipy.pipeline import ASLPipeline, ASLPipelineConfig

    def quantify(method: str, labeling: Any) -> Any:
        d = asl_inputs()
        if QUANTIFICATION_METHODS.component_class(method).multi_pld:
            acquisition = ASLAcquisitionParams(labeling_type=labeling, pld=MULTI_PLDS)
            return quantify_cbf(
                d["delta_multi"], d["m0"], acquisition, method, mask=d["mask"]
            )
        acquisition = ASLAcquisitionParams(labeling_type=labeling)
        return quantify_cbf(
            d["delta_single"], d["m0"], acquisition, method, mask=d["mask"]
        )

    def pipeline_single(**config: Any) -> Any:
        d = asl_inputs()
        return ASLPipeline(ASLPipelineConfig(**config)).run(
            d["label_single"], d["control_single"], d["m0"], mask=d["mask"]
        )

    def pipeline_multi() -> Any:
        d = asl_inputs()
        config = ASLPipelineConfig(
            acquisition_params=ASLAcquisitionParams(pld=MULTI_PLDS),
            quantification="multi_pld",
        )
        return ASLPipeline(config).run(
            d["label_multi"], d["control_multi"], d["m0"], mask=d["mask"]
        )

    cases: list[Case] = []
    for name in DIFFERENCE_METHODS.names():
        cases += [
            Case(
                f"asl.difference.{name}",
                lambda n=name: compute_control_label_difference(
                    asl_inputs()["interleaved"], asl_inputs()["context"], method=n
                ),
            ),
            Case(
                f"asl.pipeline.difference.{name}",
                lambda n=name: pipeline_single(difference=n),
            ),
        ]
    for name in M0_CALIBRATIONS.names():
        cases += [
            Case(
                f"asl.m0.{name}",
                lambda n=name: apply_m0_calibration(
                    asl_inputs()["delta_single"],
                    asl_inputs()["m0"],
                    method=n,
                    mask=asl_inputs()["mask"],
                ),
            ),
            Case(f"asl.pipeline.m0.{name}", lambda n=name: pipeline_single(m0=n)),
        ]
    for name in QUANTIFICATION_METHODS.names():
        method_cls = QUANTIFICATION_METHODS.component_class(name)
        # A ref from before the labeling type check has neither attribute. A
        # ref from before the removal of ``supported_labeling_types`` reads
        # the labeling types of ``single_pld`` from that method.
        supported_fn = getattr(method_cls, "supported_labeling_types", None)
        supported = (
            supported_fn()
            if supported_fn is not None
            else getattr(method_cls, "labeling_types", None)
        )
        labelings = (
            sorted(member.value for member in supported) if supported else ["pcasl"]
        )
        cases += [
            Case(
                f"asl.cbf.{name}.{labeling}",
                lambda n=name, lt=labeling: quantify(n, lt),
            )
            for labeling in labelings
        ]
    cases.append(Case("asl.pipeline.multi_pld", pipeline_multi))
    return cases


def _ivim_cases() -> list[Case]:
    from osipy.ivim import IVIM_FITTING_METHODS, IVIM_MODELS, fit_ivim
    from osipy.pipeline import IVIMPipeline, IVIMPipelineConfig

    def fit(model: str, fitting: str) -> Any:
        d = ivim_inputs()
        return fit_ivim(
            d["signal"], d["b_values"], mask=d["mask"], model=model, fitting=fitting
        )

    def pipeline(**config: Any) -> Any:
        d = ivim_inputs()
        return IVIMPipeline(IVIMPipelineConfig(**config)).run(
            d["signal"], d["b_values"], mask=d["mask"]
        )

    cases = [
        Case(f"ivim.fit.{model}.{fitting}", lambda m=model, f=fitting: fit(m, f))
        for model in IVIM_MODELS.names()
        for fitting in IVIM_FITTING_METHODS.names()
    ]
    cases += [
        Case(f"ivim.pipeline.fitting.{fitting}", lambda f=fitting: pipeline(fitting=f))
        for fitting in IVIM_FITTING_METHODS.names()
    ]
    return cases


def _cli_cases() -> list[Case]:
    import nibabel as nib
    import yaml

    from osipy.cli.config import load_config
    from osipy.cli.runner import run_pipeline

    def write(path: Path, data: np.ndarray, dt: float | None = None) -> None:
        image = nib.Nifti1Image(np.asarray(data), np.eye(4))
        if dt is not None:
            image.header.set_zooms((1.0, 1.0, 1.0, dt))
            image.header.set_xyzt_units("mm", "sec")
        nib.save(image, str(path))

    def run(
        modality: str,
        files: dict[str, tuple[np.ndarray, float | None]],
        config: dict[str, Any],
        extra: dict[str, str] | None = None,
    ) -> dict[str, np.ndarray]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, (data, dt) in files.items():
                write(root / name, data, dt)
            for name, text in (extra or {}).items():
                (root / name).write_text(text, encoding="utf-8")
            config_path = root / "config.yaml"
            config_path.write_text(
                yaml.safe_dump({"modality": modality, **config}, sort_keys=False),
                encoding="utf-8",
            )
            out_dir = root / "out"
            run_pipeline(
                load_config(config_path), root / "data.nii.gz", output_dir=out_dir
            )
            return {
                path.name.removesuffix(".nii.gz"): np.asarray(
                    nib.load(str(path)).dataobj
                )
                for path in sorted(out_dir.glob("*.nii.gz"))
            }

    def dce() -> Any:
        d = dce_inputs()
        dt = float(d["time"][1] - d["time"][0])
        return run(
            "dce",
            {
                "data.nii.gz": (d["signal"].astype(np.float32), dt),
                "t1_map.nii.gz": (d["t1"].astype(np.float32), None),
                "mask.nii.gz": (d["mask"].astype(np.uint8), None),
            },
            {
                "pipeline": {
                    "acquisition": {
                        "tr": TR_MS,
                        "flip_angles": [FLIP_ANGLE_DEG],
                        "baseline_frames": 1,
                    }
                },
                "data": {"mask": "mask.nii.gz", "t1_map": "t1_map.nii.gz"},
            },
        )

    def dsc() -> Any:
        d = dsc_inputs()
        dt = float(d["time"][1] - d["time"][0])
        return run(
            "dsc",
            {
                "data.nii.gz": (d["signal"].astype(np.float32), dt),
                "mask.nii.gz": (d["mask"].astype(np.uint8), None),
            },
            {
                "pipeline": {"acquisition": {"te": 30.0, "baseline_frames": 5}},
                "data": {"mask": "mask.nii.gz"},
            },
        )

    def asl() -> Any:
        d = asl_inputs()
        return run(
            "asl",
            {
                "data.nii.gz": (d["interleaved"].astype(np.float32), None),
                "m0.nii.gz": (d["m0"].astype(np.float32), None),
                "mask.nii.gz": (d["mask"].astype(np.uint8), None),
            },
            {"pipeline": {}, "data": {"mask": "mask.nii.gz", "m0_data": "m0.nii.gz"}},
        )

    def ivim() -> Any:
        d = ivim_inputs()
        return run(
            "ivim",
            {
                "data.nii.gz": (d["signal"].astype(np.float32), None),
                "mask.nii.gz": (d["mask"].astype(np.uint8), None),
            },
            {
                "pipeline": {},
                "data": {"mask": "mask.nii.gz", "b_values_file": "dwi.bval"},
            },
            extra={"dwi.bval": " ".join(str(float(b)) for b in d["b_values"])},
        )

    return [
        Case("cli.dce.default", dce),
        Case("cli.dsc.default", dsc),
        Case("cli.asl.default", asl),
        Case("cli.ivim.default", ivim),
    ]


def all_cases() -> list[Case]:
    """Return each case, in a stable order."""
    cases = _dce_cases() + _dsc_cases() + _asl_cases() + _ivim_cases() + _cli_cases()
    ids = [case.id for case in cases]
    if len(ids) != len(set(ids)):
        msg = "Regression case ids are not unique"
        raise RuntimeError(msg)
    return cases


def run_case(case: Case) -> tuple[dict[str, np.ndarray], str | None]:
    """Run a case and return ``(arrays, error)``.

    When the call raises, ``arrays`` is empty and ``error`` holds the type
    and the message of the exception. A change of the error is then a
    change of the output.
    """
    import warnings

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            arrays = flatten(case.run())
    except Exception as exc:
        return {}, f"{type(exc).__name__}: {exc}"
    return arrays, None
