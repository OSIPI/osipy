"""Unit tests for osipy.common.fitting module."""

from typing import Any

import numpy as np
import pytest


class TestEmptyMask:
    """A fit with no voxel in the mask returns maps of zeros."""

    @pytest.mark.parametrize("fitter_name", ["lm", "bayesian"])
    def test_fit_image_with_all_false_mask(self, fitter_name: str) -> None:
        from osipy.common.fitting import FITTERS
        from osipy.dce.models.binding import BoundDCEModel
        from osipy.dce.models.tofts import ToftsModel

        time = np.linspace(0, 300, 20)
        aif = np.exp(-time / 60) * 2
        model = BoundDCEModel(ToftsModel(), time, aif)
        data = np.ones((2, 2, 1, 20))
        mask = np.zeros((2, 2, 1), dtype=bool)

        fitter = FITTERS.create(fitter_name)
        maps = fitter.fit_image(model, data, mask=mask)

        assert set(maps) >= {"Ktrans", "ve", "r_squared"}
        for name in ("Ktrans", "ve", "r_squared"):
            assert maps[name].values.shape == (2, 2, 1)
            assert not maps[name].values.any()
            assert not maps[name].quality_mask.any()
        assert maps["Ktrans"].units == "1/min"
        assert maps["Ktrans"].model_name == model.name
        assert maps["Ktrans"].fitting_method == fitter.fitting_method_name


class _ProtocolOnlyLinearModel:
    """Model ``y = a * x + b`` with only the ``FittableModel`` members.

    It has no ``ensure_device`` method.
    """

    def __init__(self, x: np.ndarray) -> None:
        self._x = x

    @property
    def name(self) -> str:
        return "Linear"

    @property
    def parameters(self) -> list[str]:
        return ["a", "b"]

    @property
    def parameter_units(self) -> dict[str, str]:
        return {"a": "", "b": ""}

    @property
    def reference(self) -> str:
        return "Test model"

    def get_bounds(self) -> dict[str, tuple[float, float]]:
        return {"a": (-10.0, 10.0), "b": (-10.0, 10.0)}

    def get_initial_guess_batch(self, observed_batch: Any, xp: Any, /) -> Any:
        return xp.ones((2, observed_batch.shape[1]), dtype=observed_batch.dtype)

    def predict_array_batch(self, params_batch: Any, xp: Any, /) -> Any:
        x = xp.asarray(self._x)[:, None]
        return params_batch[0][None, :] * x + params_batch[1][None, :]

    def compute_jacobian_batch(
        self, params_batch: Any, predicted: Any, xp: Any, /
    ) -> None:
        return None


class TestModelWithoutEnsureDevice:
    """``ensure_device`` is optional for a model."""

    def test_fit_image(self) -> None:
        from osipy.common.fitting import LevenbergMarquardtFitter
        from osipy.common.models.fittable import FittableModel

        x = np.linspace(0.0, 1.0, 10)
        model = _ProtocolOnlyLinearModel(x)
        assert isinstance(model, FittableModel)
        assert not hasattr(model, "ensure_device")
        data = np.broadcast_to(2.0 * x + 0.5, (2, 2, 1, 10)).copy()

        maps = LevenbergMarquardtFitter().fit_image(model, data)

        np.testing.assert_allclose(maps["a"].values, 2.0, rtol=1e-4)
        np.testing.assert_allclose(maps["b"].values, 0.5, rtol=1e-4)
