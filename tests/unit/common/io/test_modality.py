"""Tests for ``osipy.common.io.modality.resolve_modality``."""

import pytest

from osipy.common.exceptions import IOError as OsipyIOError
from osipy.common.io.modality import resolve_modality
from osipy.common.types import Modality


class TestResolveModality:
    """Names, values and the -MRI suffix resolve to a Modality."""

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("DCE", Modality.DCE),
            ("dce", Modality.DCE),
            ("DCE-MRI", Modality.DCE),
            ("dsc-mri", Modality.DSC),
            ("ASL", Modality.ASL),
            ("ivim", Modality.IVIM),
        ],
    )
    def test_name_resolves(self, name: str, expected: Modality) -> None:
        assert resolve_modality(name) is expected

    def test_modality_and_none_pass_through(self) -> None:
        assert resolve_modality(Modality.ASL) is Modality.ASL
        assert resolve_modality(None) is None

    def test_unknown_name_raises(self) -> None:
        with pytest.raises(OsipyIOError, match="Unknown modality"):
            resolve_modality("PET")
