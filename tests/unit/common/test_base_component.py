"""Tests for BaseComponent and the unified inheritance hierarchy."""

import pytest

from osipy.common.models.base import BaseComponent, BaseSignalModel


class TestBaseComponent:
    """Tests for BaseComponent ABC enforcement."""

    def test_cannot_instantiate_directly(self):
        """BaseComponent cannot be instantiated."""
        with pytest.raises(TypeError):
            BaseComponent()  # type: ignore[abstract]

    def test_subclass_must_implement_name(self):
        """Subclass without name raises TypeError."""

        class BadComponent(BaseComponent):
            @property
            def reference(self) -> str:
                return "ref"

        with pytest.raises(TypeError):
            BadComponent()  # type: ignore[abstract]

    def test_subclass_must_implement_reference(self):
        """Subclass without reference raises TypeError."""

        class BadComponent(BaseComponent):
            @property
            def name(self) -> str:
                return "test"

        with pytest.raises(TypeError):
            BadComponent()  # type: ignore[abstract]

    def test_concrete_subclass_works(self):
        """Concrete subclass with both properties can be instantiated."""

        class GoodComponent(BaseComponent):
            @property
            def name(self) -> str:
                return "test"

            @property
            def reference(self) -> str:
                return "Test et al. 2024"

        comp = GoodComponent()
        assert comp.name == "test"
        assert comp.reference == "Test et al. 2024"


class TestBaseSignalModelInheritance:
    """Tests that BaseSignalModel inherits from BaseComponent."""

    def test_base_signal_model_is_component(self):
        assert issubclass(BaseSignalModel, BaseComponent)

    def test_cannot_instantiate_directly(self):
        with pytest.raises(TypeError):
            BaseSignalModel()  # type: ignore[abstract]


class TestFittersAreComponents:
    """Fitters inherit from BaseComponent via BaseFitter."""

    def test_fitter_must_implement_name_and_reference(self):
        from osipy.common.fitting.base import BaseFitter

        class NoProperties(BaseFitter):
            def fit_batch(self, model, observed_batch, bounds_override=None):
                raise NotImplementedError

        with pytest.raises(TypeError):
            NoProperties()  # type: ignore[abstract]


class TestDCEModelsAreComponents:
    """DCE models inherit from BaseComponent via BaseSignalModel."""

    def test_tofts_is_component(self):
        from osipy.dce.models.registry import DCE_MODELS

        model = DCE_MODELS.create("tofts")
        assert isinstance(model, BaseComponent)
        assert isinstance(model, BaseSignalModel)
        assert model.reference  # not empty


class TestASLQuantificationMethodsAreComponents:
    """The ASL signal model is a BaseSignalModel."""

    def test_buxton_signal_model_is_signal_model(self):
        from osipy.asl.quantification import BuxtonMultiPLDModel

        model = BuxtonMultiPLDModel(plds=[500.0, 1500.0])
        assert isinstance(model, BaseSignalModel)
        assert model.parameters == ["CBF", "ATT"]


class TestDSCComponentsAreComponents:
    """The DSC signal model is a BaseSignalModel."""

    def test_dsc_convolution_model_is_signal_model(self):
        from osipy.dsc.deconvolution.signal_model import DSCConvolutionModel

        model = DSCConvolutionModel()
        assert isinstance(model, BaseComponent)
        assert isinstance(model, BaseSignalModel)
        assert model.parameters == ["CBF", "MTT", "delay"]
        assert model.reference
