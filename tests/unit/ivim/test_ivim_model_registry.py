"""Tests for the IVIM signal model registry and the model configs."""

from typing import Literal

import pytest
from pydantic import Field, ValidationError

from osipy.common.config import MethodConfig
from osipy.common.exceptions import DataValidationError
from osipy.ivim import (
    IVIM_MODELS,
    IVIMBiexponentialModel,
    IVIMSimplifiedModel,
    SimplifiedModelConfig,
)


class TestIVIMModelRegistry:
    def test_unknown_raises(self):
        with pytest.raises(DataValidationError, match="Unknown IVIM model"):
            IVIM_MODELS.create("unknown")

    def test_list_contains_builtins(self):
        result = IVIM_MODELS.names()
        assert "biexponential" in result
        assert "simplified" in result

    def test_classes_and_configs(self):
        assert IVIM_MODELS.component_class("biexponential") is IVIMBiexponentialModel
        assert IVIM_MODELS.component_class("simplified") is IVIMSimplifiedModel
        assert IVIM_MODELS.config_class("biexponential") is IVIM_MODELS.config_class(
            "biexponential"
        )
        assert IVIM_MODELS.config_class("simplified") is SimplifiedModelConfig

    def test_list_models_is_not_an_ivim_function(self):
        """``DCE_MODELS`` is the DCE function. IVIM has ``IVIM_MODELS``."""
        import osipy.ivim
        import osipy.ivim.models

        assert not hasattr(osipy.ivim, "DCE_MODELS")
        assert not hasattr(osipy.ivim.models, "DCE_MODELS")

    def test_register_a_model_with_a_config(self):
        class ScaledConfig(MethodConfig):
            """Configuration of the throwaway model (``"test_scaled"``)."""

            method: Literal["test_scaled"] = "test_scaled"
            upper_f: float = Field(default=0.7, gt=0.0)

        try:

            @IVIM_MODELS.register("test_scaled", config=ScaledConfig)
            class ScaledModel(IVIMBiexponentialModel):
                def __init__(self, upper_f: float = 0.7) -> None:
                    self.upper_f = upper_f

            assert "test_scaled" in IVIM_MODELS.names()
            built = IVIM_MODELS.create(ScaledConfig(upper_f=0.4))
            assert isinstance(built, ScaledModel)
            assert built.upper_f == 0.4
        finally:
            IVIM_MODELS._classes.pop("test_scaled", None)
            IVIM_MODELS._configs.pop("test_scaled", None)

    def test_register_rejects_a_class_that_is_not_a_model(self):
        with pytest.raises(TypeError, match="not a subclass"):

            @IVIM_MODELS.register("test_wrong")
            class NotAModel:
                pass


class TestIVIMModelConfigs:
    """Config models of the signal models."""

    def test_discriminator_is_method(self):
        assert IVIM_MODELS.to_config("biexponential").method == "biexponential"
        assert SimplifiedModelConfig().method == "simplified"
        assert "model" not in IVIM_MODELS.config_class("biexponential").model_fields
        assert "model" not in SimplifiedModelConfig.model_fields

    def test_simplified_has_b_threshold(self):
        assert SimplifiedModelConfig().b_threshold == 200.0
        assert (
            "b_threshold" not in IVIM_MODELS.config_class("biexponential").model_fields
        )
        with pytest.raises(ValidationError):
            IVIM_MODELS.config_class("biexponential")(b_threshold=180.0)
        with pytest.raises(ValidationError):
            SimplifiedModelConfig(b_threshold=0.0)

    def test_simplified_config_builds_the_model_with_its_option(self):
        model = IVIM_MODELS.create(SimplifiedModelConfig(b_threshold=175.0))
        assert isinstance(model, IVIMSimplifiedModel)
        assert model.parameters == ["S0", "D", "f"]
        assert model.b_threshold == 175.0
        assert IVIM_MODELS.create("simplified").b_threshold == 200.0

    def test_biexponential_config_builds_the_model(self):
        model = IVIM_MODELS.create(IVIM_MODELS.to_config("biexponential"))
        assert isinstance(model, IVIMBiexponentialModel)
        assert model.parameters == ["S0", "D", "D*", "f"]

    def test_wrong_config_type_raises(self):
        from osipy.ivim import SegmentedFittingConfig

        with pytest.raises(DataValidationError):
            IVIM_MODELS.create(SegmentedFittingConfig())

    @pytest.mark.parametrize(
        "value", [0.0, -1.0, float("nan"), float("inf"), "200", None, True]
    )
    def test_simplified_constructor_rejects_a_bad_b_threshold(self, value):
        with pytest.raises(DataValidationError, match="b_threshold"):
            IVIMSimplifiedModel(b_threshold=value)

    def test_simplified_constructor_accepts_a_positive_b_threshold(self):
        assert IVIMSimplifiedModel(b_threshold=150).b_threshold == 150
        assert IVIMSimplifiedModel().b_threshold == 200.0
