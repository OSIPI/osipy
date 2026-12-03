"""Unit tests for arterial input function module.

Tests for population AIFs and automatic AIF detection.
"""

import numpy as np
import pytest

from osipy.common.aif import (
    ArterialInputFunction,
    FritzHansenAIF,
    GeorgiouAIF,
    ParkerAIF,
    PopulationAIFType,
    get_population_aif,
    list_aifs,
)
from osipy.common.aif.population import McGrathAIF, McGrathAIFParams
from osipy.common.exceptions import AIFError
from osipy.common.types import AIFType


class TestParkerAIF:
    """Tests for Parker population AIF."""

    def test_model_info(self) -> None:
        """Test model information properties."""
        aif = ParkerAIF()
        assert "Parker" in aif.name
        assert "2006" in aif.reference

    def test_get_parameters(self) -> None:
        """Test get_parameters method."""
        aif = ParkerAIF()
        params = aif.get_parameters()

        assert "a1" in params
        assert "sigma1" in params
        assert "alpha" in params
        assert "beta" in params


class TestGeorgiouAIF:
    """Tests for Georgiou population AIF."""

    def test_get_parameters(self) -> None:
        """Test get_parameters method."""
        aif = GeorgiouAIF()
        params = aif.get_parameters()

        assert "a1" in params
        assert "m1" in params
        assert "alpha" in params


class TestFritzHansenAIF:
    """Tests for Fritz-Hansen population AIF."""

    def test_get_parameters(self) -> None:
        """Test get_parameters method."""
        aif = FritzHansenAIF()
        params = aif.get_parameters()

        assert "a1" in params
        assert "m1" in params
        assert "a2" in params
        assert "m2" in params


class TestGetPopulationAIF:
    """Tests for population AIF factory function."""

    def test_get_parker(self) -> None:
        """Test getting Parker AIF by name."""
        aif = get_population_aif("parker")
        assert isinstance(aif, ParkerAIF)

    def test_get_georgiou(self) -> None:
        """Test getting Georgiou AIF by name."""
        aif = get_population_aif("georgiou")
        assert isinstance(aif, GeorgiouAIF)

    def test_get_fritz_hansen(self) -> None:
        """Test getting Fritz-Hansen AIF by name."""
        aif = get_population_aif("fritz_hansen")
        assert isinstance(aif, FritzHansenAIF)

        # Also test hyphenated version
        aif2 = get_population_aif("fritz-hansen")
        assert isinstance(aif2, FritzHansenAIF)

    def test_get_by_enum(self) -> None:
        """Test getting AIF by enum."""
        aif = get_population_aif(PopulationAIFType.PARKER)
        assert isinstance(aif, ParkerAIF)

    def test_invalid_type_raises(self) -> None:
        """Test that invalid type raises error."""
        with pytest.raises(AIFError, match="Unknown AIF type"):
            get_population_aif("invalid")


class TestArterialInputFunction:
    """Tests for ArterialInputFunction dataclass."""

    def test_creation(self) -> None:
        """Test AIF dataclass creation."""
        t = np.linspace(0, 300, 60)
        conc = np.exp(-t / 100)

        aif = ArterialInputFunction(
            time=t,
            concentration=conc,
            aif_type=AIFType.MEASURED,
        )

        assert aif.time.shape == t.shape
        assert aif.concentration.shape == conc.shape
        assert aif.aif_type == AIFType.MEASURED

    def test_population_aif(self) -> None:
        """Test population AIF field handling."""
        t = np.arange(30, dtype=float)
        conc = np.ones(30)

        aif = ArterialInputFunction(
            time=t,
            concentration=conc,
            aif_type=AIFType.POPULATION,
            population_model="Parker",
        )

        assert aif.aif_type == AIFType.POPULATION
        assert aif.population_model == "Parker"

    def test_n_timepoints_property(self) -> None:
        """Test n_timepoints property."""
        t = np.linspace(0, 100, 50)
        conc = np.ones(50)

        aif = ArterialInputFunction(
            time=t,
            concentration=conc,
            aif_type=AIFType.MEASURED,
        )

        assert aif.n_timepoints == 50

    def test_peak_concentration_property(self) -> None:
        """Test peak_concentration property."""
        t = np.linspace(0, 100, 50)
        conc = np.sin(t / 10) + 2  # Peak around 15

        aif = ArterialInputFunction(
            time=t,
            concentration=conc,
            aif_type=AIFType.MEASURED,
        )

        assert aif.peak_concentration == np.max(conc)

    def test_peak_time_property(self) -> None:
        """Test peak_time property."""
        t = np.linspace(0, 100, 50)
        conc = np.exp(-((t - 30) ** 2) / 100)  # Peak at t=30

        aif = ArterialInputFunction(
            time=t,
            concentration=conc,
            aif_type=AIFType.MEASURED,
        )

        # Peak time should be close to 30
        assert 25 < aif.peak_time < 35

    def test_validation_length_mismatch(self) -> None:
        """Test validation catches length mismatch."""
        t = np.arange(30)
        conc = np.ones(20)  # Wrong length

        with pytest.raises(AIFError, match="time length"):
            ArterialInputFunction(
                time=t,
                concentration=conc,
                aif_type=AIFType.MEASURED,
            )

    def test_validation_empty_raises(self) -> None:
        """Test validation catches empty arrays."""
        with pytest.raises(AIFError, match="at least one"):
            ArterialInputFunction(
                time=np.array([]),
                concentration=np.array([]),
                aif_type=AIFType.MEASURED,
            )


class TestMcGrathAIF:
    """Tests for McGrath preclinical population AIF."""

    def test_custom_params(self) -> None:
        """Test McGrath AIF with custom parameters."""
        custom_params = McGrathAIFParams(
            a_gv=6.0,
            alpha=3.0,
            tau=0.2,
            a_exp=0.8,
            beta=0.15,
        )
        aif = McGrathAIF(params=custom_params)

        params_dict = aif.get_parameters()
        assert params_dict["a_gv"] == 6.0
        assert params_dict["alpha"] == 3.0
        assert params_dict["tau"] == 0.2
        assert params_dict["a_exp"] == 0.8
        assert params_dict["beta"] == 0.15

    def test_get_parameters(self) -> None:
        """Test get_parameters returns expected keys."""
        aif = McGrathAIF()
        params = aif.get_parameters()

        assert "a_gv" in params
        assert "alpha" in params
        assert "tau" in params
        assert "a_exp" in params
        assert "beta" in params

    def test_model_info(self) -> None:
        """Test model information properties."""
        aif = McGrathAIF()
        assert "McGrath" in aif.name
        assert "2009" in aif.reference

    def test_get_mcgrath(self) -> None:
        """Test getting McGrath AIF via factory function."""
        aif = get_population_aif("mcgrath")
        assert isinstance(aif, McGrathAIF)

    def test_list_aifs_includes_mcgrath(self) -> None:
        """Test that list_aifs includes mcgrath."""
        names = list_aifs()
        assert "mcgrath" in names

    def test_mcgrath_enum(self) -> None:
        """Test getting McGrath AIF via enum."""
        aif = get_population_aif(PopulationAIFType.MCGRATH)
        assert isinstance(aif, McGrathAIF)
