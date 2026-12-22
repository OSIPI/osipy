"""Unit tests for osipy CLI interactive configuration wizard."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import yaml

if TYPE_CHECKING:
    from pathlib import Path

from pydantic import ValidationError

from osipy.cli.config import (
    _MODALITY_PIPELINE_MODELS,
    ASLPipelineYAML,
    DCEPipelineYAML,
    DSCPipelineYAML,
    IVIMPipelineYAML,
    _yaml_scalar,
    dump_defaults,
)
from osipy.cli.wizard import (
    _check_tty,
    _collect_data_config,
    _collect_fields,
    _collect_method_config,
    _generate_yaml,
    _prompt_choice,
    _prompt_path,
    _prompt_value,
    run_wizard,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_input_fn(responses: list[str]):
    """Return a side_effect function that yields *responses* in order."""
    it = iter(responses)

    def _input(_prompt: str = "") -> str:
        return next(it)

    return _input


def _run_wizard_with(answers: list[str]) -> None:
    """Run the wizard on an interactive terminal that gives *answers*.

    Every answer must be used. An unused answer means that the wizard asked
    fewer questions than the test expects, so later answers went to the wrong
    prompts.
    """
    remaining = iter(answers)
    with (
        patch("builtins.input", side_effect=lambda _prompt="": next(remaining)),
        patch("sys.stdin") as mock_stdin,
    ):
        mock_stdin.isatty.return_value = True
        run_wizard()
    unused = list(remaining)
    assert not unused, f"the wizard did not ask for these answers: {unused}"


# ---------------------------------------------------------------------------
# TTY detection
# ---------------------------------------------------------------------------


class TestCheckTTY:
    """Tests for _check_tty()."""

    def test_exits_when_not_tty(self) -> None:
        """Non-interactive stdin triggers SystemExit."""
        with patch("sys.stdin") as mock_stdin:
            mock_stdin.isatty.return_value = False
            with pytest.raises(SystemExit, match="1"):
                _check_tty()


# ---------------------------------------------------------------------------
# Prompt utilities
# ---------------------------------------------------------------------------


class TestPromptChoice:
    """Tests for _prompt_choice()."""

    @pytest.mark.parametrize(
        ("answers", "options", "default", "expected"),
        [
            (["2"], ["a", "b", "c"], None, "b"),
            (["oSVD"], ["sSVD", "cSVD", "oSVD"], None, "oSVD"),
            (["OSVD"], ["sSVD", "cSVD", "oSVD"], None, "oSVD"),
            ([""], ["a", "b"], "b", "b"),
            (["99", "1"], ["x", "y"], None, "x"),
        ],
        ids=["by_number", "by_name", "case_insensitive", "default_on_enter", "retry"],
    )
    def test_selection(self, answers, options, default, expected) -> None:
        """A number, a name or Enter selects an option. Invalid input retries."""
        with patch("builtins.input", side_effect=_make_input_fn(answers)):
            result = _prompt_choice("Pick:", options, default=default)
        assert result == expected

    @pytest.mark.parametrize("error", [EOFError, KeyboardInterrupt])
    def test_interrupt_raises_system_exit(self, error) -> None:
        """EOFError or KeyboardInterrupt during input triggers SystemExit."""
        with (
            patch("builtins.input", side_effect=error),
            pytest.raises(SystemExit),
        ):
            _prompt_choice("Pick:", ["a"])


class TestPromptValue:
    """Tests for _prompt_value()."""

    @pytest.mark.parametrize(
        ("answers", "kwargs", "expected"),
        [
            (["hello"], {}, "hello"),
            (["3.14"], {"expected_type": float}, pytest.approx(3.14)),
            (["42"], {"expected_type": int}, 42),
            ([""], {"default": 99, "expected_type": int}, 99),
            (["abc", "10"], {"expected_type": int}, 10),
        ],
        ids=["string", "float", "int", "default_on_enter", "retry_on_bad_type"],
    )
    def test_returns_value(self, answers, kwargs, expected) -> None:
        """The answer has the expected type. Enter gives the default."""
        with patch("builtins.input", side_effect=_make_input_fn(answers)):
            result = _prompt_value("Val", **kwargs)
        assert result == expected

    @pytest.mark.parametrize(
        ("answer", "expected_type", "expected"),
        [("", str, None), ("yes", bool, True), ("no", bool, False)],
        ids=["none_on_optional_skip", "bool_yes", "bool_no"],
    )
    def test_returns_none_or_bool(self, answer, expected_type, expected) -> None:
        """Enter on an optional field gives None. 'yes' and 'no' give a bool."""
        with patch("builtins.input", side_effect=_make_input_fn([answer])):
            result = _prompt_value("Val", expected_type=expected_type)
        assert result is expected


class TestPromptPath:
    """Tests for _prompt_path()."""

    def test_returns_path(self) -> None:
        """Entered path is returned as a string."""
        with patch("builtins.input", side_effect=_make_input_fn(["/tmp/file.nii"])):
            result = _prompt_path("Path")
        assert result == "/tmp/file.nii"

    def test_skip_returns_none(self) -> None:
        """Pressing Enter with no default returns None."""
        with patch("builtins.input", side_effect=_make_input_fn([""])):
            result = _prompt_path("Path")
        assert result is None

    def test_default_on_enter(self) -> None:
        """Pressing Enter returns the default path."""
        with patch("builtins.input", side_effect=_make_input_fn([""])):
            result = _prompt_path("Path", default="/default.yaml")
        assert result == "/default.yaml"


# ---------------------------------------------------------------------------
# YAML generation
# ---------------------------------------------------------------------------


class TestYamlScalar:
    """Tests for _yaml_scalar(), the value format of the generated YAML."""

    @pytest.mark.parametrize(
        ("value", "text"),
        [
            pytest.param(True, "true", id="bool_true"),
            pytest.param(False, "false", id="bool_false"),
            pytest.param([1, 2, 3], "[1, 2, 3]", id="list"),
            pytest.param("oSVD", "oSVD", id="string"),
            # YAML-reserved strings are quoted.
            pytest.param("true", '"true"', id="reserved_true"),
            pytest.param("null", '"null"', id="reserved_null"),
            pytest.param("", '""', id="reserved_empty"),
            pytest.param(30.0, "30.0", id="float"),
            pytest.param(10, "10", id="int"),
        ],
    )
    def test_format(self, value, text) -> None:
        """Each value type has its YAML text."""
        assert _yaml_scalar(value) == text

    @pytest.mark.parametrize("value", [0.001, 1234567.0, 1.2345678])
    def test_float_round_trips(self, value: float) -> None:
        """A float keeps its value through the YAML text."""
        assert yaml.safe_load(f"a: {_yaml_scalar(value)}")["a"] == value


class TestGenerateYaml:
    """Tests for _generate_yaml()."""

    def test_generates_valid_yaml(self) -> None:
        """Generated string parses as valid YAML."""
        yaml_str = _generate_yaml("dce", {"model": "tofts"}, {"format": "auto"})
        parsed = yaml.safe_load(yaml_str)
        assert parsed["modality"] == "dce"
        assert parsed["pipeline"]["model"]["method"] == "tofts"
        assert parsed["data"]["format"] == "auto"

    def test_includes_output_backend_logging(self) -> None:
        """Generated YAML includes default output, backend, logging sections."""
        yaml_str = _generate_yaml("dsc", {"acquisition": {"te": 30.0}}, {})
        parsed = yaml.safe_load(yaml_str)
        assert parsed["output"]["format"] == "nifti"
        assert parsed["backend"]["force_cpu"] is False
        assert parsed["logging"]["level"] == "INFO"

    def test_inline_comments_present(self) -> None:
        """Known keys get inline comments."""
        yaml_str = _generate_yaml("dce", {"model": "tofts"}, {})
        assert "# mM^-1 s^-1, contrast agent r1 relaxivity" in yaml_str

    def test_nested_dict_renders_as_subsection(self) -> None:
        """Nested dicts (e.g. acquisition) render as YAML sub-sections."""
        pipeline = {
            "model": "tofts",
            "acquisition": {"baseline_frames": 5, "relaxivity": 4.5},
        }
        yaml_str = _generate_yaml("dce", pipeline, {"format": "auto"})
        parsed = yaml.safe_load(yaml_str)
        assert parsed["pipeline"]["acquisition"]["baseline_frames"] == 5
        assert parsed["pipeline"]["acquisition"]["relaxivity"] == 4.5

    def test_nested_t1_assumed(self) -> None:
        """Nested t1_assumed in acquisition is valid YAML."""
        pipeline = {
            "model": {"method": "extended_tofts"},
            "aif": {"method": "population", "model": {"method": "parker"}},
            "acquisition": {
                "t1_assumed": 1400.0,
                "baseline_frames": 5,
                "relaxivity": 4.5,
            },
        }
        yaml_str = _generate_yaml("dce", pipeline, {"format": "auto"})
        parsed = yaml.safe_load(yaml_str)
        assert parsed["pipeline"]["acquisition"]["t1_assumed"] == 1400.0

    def test_invalid_raises(self) -> None:
        """Invalid model name causes validation failure."""
        with pytest.raises(ValidationError):
            _generate_yaml(
                "dce",
                {"model": {"method": "nonexistent_model"}},
                {"format": "auto"},
            )


# ---------------------------------------------------------------------------
# Per-modality collectors
# ---------------------------------------------------------------------------


class TestCollectDataConfig:
    """Tests for _collect_data_config()."""

    def test_auto_format_no_mask(self) -> None:
        """Minimal data config with auto format and no optional fields."""
        inputs = _make_input_fn(
            [
                "",  # format: default auto
                "",  # mask: skip
            ]
        )
        with patch("builtins.input", side_effect=inputs):
            cfg = _collect_data_config("dsc", {})
        assert cfg["format"] == "auto"
        assert "mask" not in cfg

    def test_bids_format_collects_subject(self) -> None:
        """BIDS format prompts for subject ID."""
        inputs = _make_input_fn(
            [
                "4",  # format: bids (4th option)
                "",  # mask: skip
                "01",  # subject
                "",  # session: skip
            ]
        )
        with patch("builtins.input", side_effect=inputs):
            cfg = _collect_data_config("dsc", {})
        assert cfg["format"] == "bids"
        assert cfg["subject"] == "01"

    def test_dce_data_with_t1_data(self) -> None:
        """DCE data config prompts for T1 map when user has T1 data."""
        pipeline = {"aif": {"method": "population"}, "acquisition": {}}
        inputs = _make_input_fn(
            [
                "",  # format: auto
                "",  # mask: skip
                "t1.nii.gz",  # T1 map (shown because no t1_assumed)
            ]
        )
        with patch("builtins.input", side_effect=inputs):
            cfg = _collect_data_config("dce", pipeline)
        assert cfg["t1_map"] == "t1.nii.gz"
        assert "aif_file" not in cfg  # not prompted (AIF source is not provided)

    def test_dce_data_without_t1_data(self) -> None:
        """DCE data config skips T1 map when t1_assumed is set."""
        pipeline = {
            "aif": {"method": "population"},
            "acquisition": {"t1_assumed": 1400.0},
        }
        inputs = _make_input_fn(
            [
                "",  # format: auto
                "",  # mask: skip
                # no T1 map prompt (t1_assumed present)
                # no AIF file prompt (AIF source is not provided)
            ]
        )
        with patch("builtins.input", side_effect=inputs):
            cfg = _collect_data_config("dce", pipeline)
        assert "t1_map" not in cfg

    def test_dce_data_provided_aif(self) -> None:
        """DCE data config prompts for AIF file when the AIF source is provided."""
        pipeline = {
            "aif": {"method": "provided"},
            "acquisition": {"t1_assumed": 1400.0},
        }
        inputs = _make_input_fn(
            [
                "",  # format: auto
                "",  # mask: skip
                "my_aif.txt",  # AIF file (shown because the source is provided)
            ]
        )
        with patch("builtins.input", side_effect=inputs):
            cfg = _collect_data_config("dce", pipeline)
        assert cfg["aif_file"] == "my_aif.txt"

    def test_asl_no_m0_shows_note(self, capsys) -> None:
        """ASL data config prints a note when M0 image is skipped."""
        inputs = _make_input_fn(
            [
                "",  # format: auto
                "",  # mask: skip
                "",  # M0 image: skip
            ]
        )
        with patch("builtins.input", side_effect=inputs):
            _collect_data_config("asl", {})
        captured = capsys.readouterr()
        assert "relative units" in captured.out

    def test_ivim_inline_bvalues(self) -> None:
        """IVIM data config collects inline b-values."""
        inputs = _make_input_fn(
            [
                "",  # format: auto
                "",  # mask: skip
                "inline",  # b-values source
                "0,10,50,200,400,800",  # b-values
            ]
        )
        with patch("builtins.input", side_effect=inputs):
            cfg = _collect_data_config("ivim", {})
        assert cfg["b_values"] == [0.0, 10.0, 50.0, 200.0, 400.0, 800.0]


# Answers for one fitter block with the LM defaults: fitter, max_iterations,
# tolerance, r2_threshold.
_LM_DEFAULTS = ["", "", "", ""]
_LM_FITTER = {
    "method": "lm",
    "max_iterations": 100,
    "tolerance": 1e-6,
    "r2_threshold": 0.5,
}
# Answers for the DCE acquisition block: baseline_frames, relaxivity, tr and
# t1_assumed (no assumed T1).
_DCE_ACQUISITION = ["", "", "", ""]


class TestCollectDCEConfig:
    """Tests for _collect_dce_config()."""

    def test_defaults_with_t1_data(self) -> None:
        """Defaults with T1 data. Each block is a nested registry config."""
        inputs = _make_input_fn(
            [
                *_DCE_ACQUISITION,  # no assumed T1: T1 data
                "",  # T1 method: vfa
                "",  # VFA fit_method: linear
                *_LM_DEFAULTS,  # nested fitter of the T1 method
                "",  # concentration model: spgr
                "",  # AIF source: population
                "",  # population AIF model: parker
                "",  # model: extended_tofts
                *_LM_DEFAULTS,  # fitter of the pharmacokinetic model
                "",  # fit_delay: no
            ]
        )
        with patch("builtins.input", side_effect=inputs):
            cfg = _collect_fields(DCEPipelineYAML())
        assert cfg["model"] == {"method": "extended_tofts"}
        assert cfg["t1_mapping"] == {
            "method": "vfa",
            "fit_method": "linear",
            "fitter": _LM_FITTER,
        }
        assert cfg["concentration"] == {"method": "spgr"}
        assert cfg["aif"] == {"method": "population", "model": {"method": "parker"}}
        assert cfg["acquisition"]["baseline_frames"] == 5
        assert cfg["acquisition"]["relaxivity"] == 4.5
        assert "t1_assumed" not in cfg["acquisition"]
        assert cfg["fitting"] == {"fitter": _LM_FITTER, "fit_delay": False}
        assert set(cfg) == {
            "model",
            "t1_mapping",
            "concentration",
            "aif",
            "acquisition",
            "fitting",
        }

    def test_no_t1_data_uses_assumed(self) -> None:
        """No T1 data: prompts for t1_assumed, skips T1 method."""
        inputs = _make_input_fn(
            [
                "",  # baseline frames: 5
                "",  # relaxivity: 4.5
                "",  # tr: skip
                "1400",  # t1_assumed
                "",  # concentration model: spgr
                "",  # AIF source: population
                "",  # population AIF model: parker
                "",  # model: extended_tofts
                *_LM_DEFAULTS,  # fitter of the pharmacokinetic model
                "",  # fit_delay: no
            ]
        )
        with patch("builtins.input", side_effect=inputs):
            cfg = _collect_fields(DCEPipelineYAML())
        assert cfg["acquisition"]["t1_assumed"] == 1400.0
        assert "t1_mapping" not in cfg

    def test_detected_aif_collects_the_detector(self) -> None:
        """The detected AIF source prompts for the detector and its options."""
        inputs = _make_input_fn(
            [
                *_DCE_ACQUISITION,
                "",  # T1 method
                "",  # VFA fit_method: linear
                *_LM_DEFAULTS,  # nested fitter of the T1 method
                "",  # concentration model: spgr
                "detected",  # AIF source
                "",  # detector: multi_criteria
                "5.0",  # min_peak_enhancement
                "",  # max_fwhm
                "",  # n_candidates
                "4",  # cluster_size
                "",  # smoothing_sigma
                "",  # model
                *_LM_DEFAULTS,  # fitter of the pharmacokinetic model
                "",  # fit_delay: no
            ]
        )
        with patch("builtins.input", side_effect=inputs):
            cfg = _collect_fields(DCEPipelineYAML())
        assert cfg["aif"]["method"] == "detected"
        assert cfg["aif"]["detector"]["method"] == "multi_criteria"
        assert cfg["aif"]["detector"]["min_peak_enhancement"] == 5.0
        assert cfg["aif"]["detector"]["cluster_size"] == 4
        assert "model" not in cfg["aif"]
        _generate_yaml("dce", cfg, {"format": "auto"})

    def test_provided_aif_has_no_nested_prompt(self) -> None:
        """The provided AIF source has no options."""
        inputs = _make_input_fn(
            [
                "",  # baseline frames
                "",  # relaxivity
                "",  # tr: skip
                "1400",  # t1_assumed
                "",  # concentration model
                "provided",  # AIF source
                "",  # model
                *_LM_DEFAULTS,  # fitter of the pharmacokinetic model
                "",  # fit_delay: no
            ]
        )
        with patch("builtins.input", side_effect=inputs):
            cfg = _collect_fields(DCEPipelineYAML())
        assert cfg["aif"] == {"method": "provided"}

    def test_nondefault_values_are_collected(self) -> None:
        """Non-default selections and options, nested blocks included."""
        inputs = _make_input_fn(
            [
                *_DCE_ACQUISITION,
                "vfa",  # T1 method
                "nonlinear",  # VFA fit_method
                "lm",  # nested fitter of the T1 method
                "30",  # max_iterations
                "",  # tolerance
                "",  # r2_threshold
                "linear",  # concentration model
                "",  # AIF source: population
                "georgiou",  # population AIF model
                "patlak",  # model
                "bayesian",  # fitter of the pharmacokinetic model
                "50",  # n_samples
                "",  # noise_std: skip
                "",  # compute_uncertainty
                "1e-4",  # tolerance
                "",  # r2_threshold
                "y",  # fit_delay
            ]
        )
        with patch("builtins.input", side_effect=inputs):
            cfg = _collect_fields(DCEPipelineYAML())
        assert cfg["model"] == {"method": "patlak"}
        assert cfg["t1_mapping"]["fit_method"] == "nonlinear"
        assert cfg["t1_mapping"]["fitter"]["max_iterations"] == 30
        assert cfg["concentration"] == {"method": "linear"}
        assert cfg["aif"] == {"method": "population", "model": {"method": "georgiou"}}
        assert cfg["fitting"]["fitter"]["method"] == "bayesian"
        assert cfg["fitting"]["fitter"]["n_samples"] == 50
        assert cfg["fitting"]["fitter"]["tolerance"] == 1e-4
        assert "noise_std" not in cfg["fitting"]["fitter"]
        assert cfg["fitting"]["fit_delay"] is True

        yaml_str = _generate_yaml("dce", cfg, {"format": "auto"})
        mc = DCEPipelineYAML(**yaml.safe_load(yaml_str)["pipeline"])
        assert mc.t1_mapping.fitter.max_iterations == 30
        assert mc.fitting.fitter.n_samples == 50
        assert mc.fitting.fitter.tolerance == 1e-4
        assert mc.fitting.fit_delay is True


class TestCollectDSCConfig:
    """Tests for _collect_dsc_config()."""

    def test_defaults(self) -> None:
        """Pressing Enter for all prompts returns defaults."""
        # Prompts: te, baseline_frames, the leakage method and the two flags
        # of bsw, the deconvolution method and the two params of oSVD
        # (oscillation_index, default_threshold), hematocrit_ratio.
        inputs = _make_input_fn([""] * 9)
        with patch("builtins.input", side_effect=inputs):
            cfg = _collect_fields(DSCPipelineYAML())
        assert cfg == {
            "acquisition": {"te": 30.0, "baseline_frames": 10},
            "leakage": {
                "method": "bsw",
                "use_t1_correction": True,
                "use_t2_correction": True,
            },
            "deconvolution": {
                "method": "oSVD",
                "oscillation_index": 0.035,
                "default_threshold": 0.2,
            },
            "hematocrit_ratio": 0.73,
        }

    def test_selected_methods_bring_their_options(self) -> None:
        """The prompts come from the registries, and the YAML validates."""
        import yaml

        from osipy.dsc import DECONVOLUTION_METHODS, LEAKAGE_METHODS

        leakage_choice = str(LEAKAGE_METHODS.names().index("none") + 1)
        deconvolution_choice = str(DECONVOLUTION_METHODS.names().index("tikhonov") + 1)
        inputs = _make_input_fn(
            [
                "25",  # te
                "8",  # baseline_frames
                leakage_choice,  # leakage method: none (no options)
                deconvolution_choice,  # deconvolution method: tikhonov
                "0.5",  # lambda_
                "0.45",  # hematocrit_ratio
            ]
        )
        with patch("builtins.input", side_effect=inputs):
            cfg = _collect_fields(DSCPipelineYAML())
        assert cfg == {
            "acquisition": {"te": 25.0, "baseline_frames": 8},
            "leakage": {"method": "none"},
            "deconvolution": {"method": "tikhonov", "lambda_": 0.5},
            "hematocrit_ratio": 0.45,
        }

        yaml_str = _generate_yaml("dsc", cfg, {"format": "auto"})
        mc = DSCPipelineYAML(**yaml.safe_load(yaml_str)["pipeline"])
        assert mc.acquisition.te == 25.0
        assert mc.leakage.method == "none"
        assert mc.deconvolution.lambda_ == 0.5
        assert mc.hematocrit_ratio == 0.45


class TestCollectASLConfig:
    """Tests for _collect_asl_config()."""

    def test_defaults(self) -> None:
        """Pressing Enter for all prompts returns defaults (nested configs)."""
        # Prompts: acquisition (labeling_type, pld, labeling_duration,
        # bolus_duration, label/control order) = 5, m0 method + t1_tissue,
        # tr_m0 = 3, difference method = 1,
        # quantification method + t1_blood, partition_coefficient,
        # labeling_efficiency = 4. Total 13.
        inputs = _make_input_fn([""] * 13)
        with patch("builtins.input", side_effect=inputs):
            cfg = _collect_fields(ASLPipelineYAML())
        assert cfg["acquisition"] == {
            "labeling_type": "pcasl",
            "pld": 1800.0,
            "labeling_duration": 1800.0,
            "label_control_order": "label_first",
        }
        assert cfg["m0"] == {
            "method": "single",
            "t1_tissue": 1330.0,
            "tr_m0": 6000.0,
        }
        assert cfg["difference"] == {"method": "pairwise"}
        assert cfg["quantification"] == {
            "method": "single_pld",
            "t1_blood": 1650.0,
            "partition_coefficient": 0.9,
            "labeling_efficiency": 0.85,
        }
        assert set(cfg) == {"acquisition", "m0", "difference", "quantification"}

    def test_optional_values_are_collected(self) -> None:
        """An optional value (bolus_duration) is kept when given."""
        inputs = _make_input_fn(
            [
                "pasl",  # labeling scheme
                "1500",  # pld
                "",  # labeling_duration
                "800",  # bolus_duration
                "control_first",  # label/control order
                "reference_region",  # m0 method
                "",  # t1_tissue
                "4000",  # tr_m0
                "white_matter",  # reference_region
                "surround",  # difference method
                "",  # quantification method: single_pld
                "",  # t1_blood
                "",  # partition_coefficient
                "0.98",  # labeling_efficiency
            ]
        )
        with patch("builtins.input", side_effect=inputs):
            cfg = _collect_fields(ASLPipelineYAML())
        assert cfg["acquisition"] == {
            "labeling_type": "pasl",
            "pld": 1500.0,
            "labeling_duration": 1800.0,
            "bolus_duration": 800.0,
            "label_control_order": "control_first",
        }
        assert cfg["m0"]["reference_region"] == "white_matter"
        assert cfg["m0"]["tr_m0"] == 4000.0
        assert cfg["difference"]["method"] == "surround"
        assert cfg["quantification"]["method"] == "single_pld"
        assert cfg["quantification"]["labeling_efficiency"] == 0.98

    def test_pld_list_selects_multi_pld_and_collects_fitter(self) -> None:
        """A PLD list makes multi_pld the default method, with the nested fitter."""
        inputs = _make_input_fn(
            [
                "",  # labeling scheme
                "500, 1000, 1500",  # pld list
                "",  # labeling_duration
                "",  # bolus_duration: skip
                "",  # label/control order
                "single",  # m0 method
                "",  # m0 t1_tissue
                "",  # m0 tr_m0
                "pairwise",  # difference method
                "",  # quantification method: default multi_pld
                "",  # t1_blood
                "",  # t1_tissue
                "",  # partition_coefficient
                "",  # labeling_efficiency
                "lm",  # fitter
                "250",  # fitter max_iterations
                "",  # fitter tolerance
                "",  # fitter r2_threshold
            ]
        )
        with patch("builtins.input", side_effect=inputs):
            cfg = _collect_fields(ASLPipelineYAML())
        assert cfg["acquisition"]["pld"] == [500.0, 1000.0, 1500.0]
        assert cfg["quantification"] == {
            "method": "multi_pld",
            "t1_blood": 1650.0,
            "t1_tissue": 1330.0,
            "partition_coefficient": 0.9,
            "labeling_efficiency": 0.85,
            "fitter": {
                "method": "lm",
                "max_iterations": 250,
                "tolerance": 1e-6,
                "r2_threshold": 0.5,
            },
        }

    def test_invalid_pld_prompts_again(self) -> None:
        inputs = _make_input_fn(["", "abc", "2000"] + [""] * 11)
        with patch("builtins.input", side_effect=inputs):
            cfg = _collect_fields(ASLPipelineYAML())
        assert cfg["acquisition"]["pld"] == 2000.0

    def test_collected_config_validates_and_reaches_the_schema(self) -> None:
        """A collected multi-PLD config validates with every collected value."""
        inputs = _make_input_fn(
            ["casl", "400, 800, 1600", "1500", "", "control_first"]
            + [""] * 2  # m0 method, t1_tissue
            + ["4000"]  # m0 tr_m0
            + ["mean", "multi_pld"]
            + ["", "1200", "", ""]  # t1_blood, t1_tissue, lambda, alpha
            + ["lm", "", "1e-9", ""]
        )
        with patch("builtins.input", side_effect=inputs):
            cfg = _collect_fields(ASLPipelineYAML())
        yaml_str = _generate_yaml("asl", cfg, {"format": "auto"})
        validated = ASLPipelineYAML(**yaml.safe_load(yaml_str)["pipeline"])
        assert validated.acquisition.labeling_type == "casl"
        assert validated.acquisition.pld == [400.0, 800.0, 1600.0]
        assert validated.acquisition.labeling_duration == 1500.0
        assert validated.acquisition.label_control_order == "control_first"
        assert validated.m0.tr_m0 == 4000.0
        assert validated.difference.method == "mean"
        assert validated.quantification.t1_tissue == 1200.0
        assert validated.quantification.fitter.tolerance == 1e-9


class TestCollectIVIMConfig:
    """Tests for _collect_ivim_config()."""

    def test_defaults(self) -> None:
        """Pressing Enter for all prompts returns defaults (segmented + biexp)."""
        inputs = _make_input_fn(
            [
                "",  # signal model: biexponential
                "",  # fitting method: segmented
                "",  # b_threshold
                *_LM_DEFAULTS,  # fitter: lm, max_iterations, tolerance, r2_threshold
                "",  # normalize: yes
            ]
        )
        with patch("builtins.input", side_effect=inputs):
            cfg = _collect_fields(IVIMPipelineYAML())
        assert cfg["model"] == {"method": "biexponential"}
        assert cfg["fitting"]["method"] == "segmented"
        assert cfg["fitting"]["b_threshold"] == 200.0
        # The nested fitter keeps the default of the fitting method (500
        # iterations), which is not the default of the LM fitter (100).
        assert cfg["fitting"]["fitter"] == {
            "method": "lm",
            "max_iterations": 500,
            "tolerance": 1e-6,
            "r2_threshold": 0.5,
        }
        assert cfg["normalize_signal"] is True

    def test_nested_fitter_option(self) -> None:
        """A value for a nested fitter option is in the collected dict."""
        inputs = _make_input_fn(
            [
                "",  # signal model: biexponential
                "full",  # fitting method (no b_threshold)
                "",  # fitter: lm
                "50",  # max_iterations
                "",  # tolerance
                "",  # r2_threshold
                "",  # normalize: yes
            ]
        )
        with patch("builtins.input", side_effect=inputs):
            cfg = _collect_fields(IVIMPipelineYAML())
        assert cfg["fitting"]["method"] == "full"
        assert "b_threshold" not in cfg["fitting"]
        assert cfg["fitting"]["fitter"]["max_iterations"] == 50
        yaml_str = _generate_yaml("ivim", cfg, {"format": "auto"})
        parsed = yaml.safe_load(yaml_str)["pipeline"]
        assert parsed["fitting"]["fitter"]["max_iterations"] == 50

    def test_bayesian_surfaces_prior_scale(self) -> None:
        """Selecting bayesian surfaces its prior_scale option in the collected dict."""
        # bayesian fields: b_threshold, bounds (no prompt), initial_guess (no
        # prompt), prior_scale, noise_std (optional), compute_uncertainty,
        # fitter (stage 1) with its options
        inputs = _make_input_fn(
            [
                "",  # signal model: biexponential
                "bayesian",  # fitting method
                "",  # b_threshold
                "",  # prior_scale
                "",  # noise_std: skip
                "",  # compute_uncertainty
                *_LM_DEFAULTS,  # fitter: lm, max_iterations, tolerance, r2_threshold
                "",  # normalize
            ]
        )
        with patch("builtins.input", side_effect=inputs):
            cfg = _collect_fields(IVIMPipelineYAML())
        assert cfg["fitting"]["method"] == "bayesian"
        assert cfg["fitting"]["prior_scale"] == 1.5
        assert "noise_std" not in cfg["fitting"]
        # The stage 1 fitter keeps the plain LM defaults.
        assert cfg["fitting"]["fitter"]["max_iterations"] == 100

    def test_simplified_model_selectable(self) -> None:
        """Selecting the simplified model surfaces its b_threshold option."""
        inputs = _make_input_fn(
            [
                "simplified",  # signal model
                "150",  # model b_threshold
                "",  # fitting method: segmented
                "",  # b_threshold (fitting)
                *_LM_DEFAULTS,  # fitter: lm, max_iterations, tolerance, r2_threshold
                "",  # normalize
            ]
        )
        with patch("builtins.input", side_effect=inputs):
            cfg = _collect_fields(IVIMPipelineYAML())
        assert cfg["model"]["method"] == "simplified"
        assert cfg["model"]["b_threshold"] == 150.0
        assert cfg["fitting"]["b_threshold"] == 200.0


# ---------------------------------------------------------------------------
# All-modalities round-trip validation
# ---------------------------------------------------------------------------


class TestAllModalitiesValidation:
    """Verify that default wizard values for each modality produce valid configs."""

    @pytest.mark.parametrize(
        ("modality", "n_prompts"), [("dce", 19), ("dsc", 9), ("asl", 15), ("ivim", 8)]
    )
    def test_default_answers_give_the_default_template(self, modality, n_prompts):
        """Enter on each prompt gives the --dump-defaults template."""
        inputs = _make_input_fn([""] * (n_prompts + 3))  # pipeline, then data
        with patch("builtins.input", side_effect=inputs):
            cfg = _collect_fields(_MODALITY_PIPELINE_MODELS[modality]())
            data = _collect_data_config(modality, cfg)
        assert _generate_yaml(modality, cfg, data) == dump_defaults(modality)


# ---------------------------------------------------------------------------
# CLI parser integration
# ---------------------------------------------------------------------------


class TestCLIHelpMeFlag:
    """Tests for the --help-me-pls CLI flag."""

    def test_parser_recognizes_help_me_pls(self) -> None:
        """Parser recognizes --help-me-pls without positional args."""
        from osipy.cli.main import create_parser

        parser = create_parser()
        args = parser.parse_args(["--help-me-pls"])
        assert args.help_me_pls is True
        assert args.config is None
        assert args.data_path is None

    def test_help_me_pls_false_by_default(self) -> None:
        """--help-me-pls is False when not provided."""
        from osipy.cli.main import create_parser

        parser = create_parser()
        args = parser.parse_args(["--dump-defaults", "dce"])
        assert args.help_me_pls is False


# ---------------------------------------------------------------------------
# run_wizard end-to-end
# ---------------------------------------------------------------------------


class TestRunWizard:
    """End-to-end tests for run_wizard()."""

    def test_full_dce_wizard(self, tmp_path: Path) -> None:
        """Walk through full DCE wizard and verify output file."""
        out_file = tmp_path / "test_config.yaml"
        _run_wizard_with(
            [
                "1",  # modality: dce
                # -- pipeline (first): the 19 defaults of TestCollectDCEConfig --
                *[""] * 19,
                # -- data (collected second) --
                "",  # format: auto
                "",  # mask: skip
                "",  # T1 map: skip (shown because has T1 data)
                # -- output --
                str(out_file),  # output path
            ]
        )

        assert out_file.exists()
        parsed = yaml.safe_load(out_file.read_text())
        assert parsed["modality"] == "dce"
        assert parsed["pipeline"]["model"]["method"] == "extended_tofts"
        assert parsed["pipeline"]["acquisition"]["baseline_frames"] == 5
        assert parsed["pipeline"]["aif"]["model"]["method"] == "parker"
        assert parsed["pipeline"]["fitting"]["fitter"]["max_iterations"] == 100
        assert parsed["pipeline"]["fitting"]["fit_delay"] is False

    def test_full_ivim_wizard(self, tmp_path: Path) -> None:
        """Walk through full IVIM wizard and verify output file."""
        out_file = tmp_path / "ivim_config.yaml"
        _run_wizard_with(
            [
                "4",  # modality: ivim
                # -- pipeline (first) --
                "",  # signal model: biexponential
                "",  # fitting method: segmented
                "",  # b_threshold (fitting)
                *_LM_DEFAULTS,  # fitter: lm, max_iterations, tolerance, r2_threshold
                "",  # normalize: yes
                # -- data (second) --
                "",  # format: auto
                "",  # mask: skip
                "",  # b-values source: auto
                # -- output --
                str(out_file),  # output path
            ]
        )

        assert out_file.exists()
        parsed = yaml.safe_load(out_file.read_text())
        assert parsed["modality"] == "ivim"
        assert parsed["pipeline"]["model"]["method"] == "biexponential"
        assert parsed["pipeline"]["fitting"]["method"] == "segmented"
        assert parsed["pipeline"]["fitting"]["fitter"]["max_iterations"] == 500

    def test_overwrite_declined(self, tmp_path: Path, monkeypatch) -> None:
        """User declining overwrite does not modify existing file."""
        # A wrong answer count then cannot write config.yaml into the repo.
        monkeypatch.chdir(tmp_path)
        out_file = tmp_path / "existing.yaml"
        out_file.write_text("original content")
        _run_wizard_with(
            [
                "3",  # modality: asl
                # -- pipeline (first): the 13 defaults of TestCollectASLConfig --
                *[""] * 13,
                # -- data (second) --
                "",  # data format: auto
                "",  # mask: skip
                "",  # m0 calibration image: skip
                # -- output --
                str(out_file),  # output path (exists)
                "n",  # decline overwrite
            ]
        )

        assert out_file.read_text() == "original content"

    def test_invalid_answers_are_written_with_a_warning(
        self, capsys, tmp_path, monkeypatch
    ) -> None:
        """Answers that the config rejects are written as given, with a warning."""
        monkeypatch.chdir(tmp_path)
        # asl, a PLD list with the single_pld method, then the data defaults
        # The last answer accepts the default output path, config.yaml.
        answers = ["3", "", "500, 1000", *[""] * 7, "single_pld", *[""] * 7]
        _run_wizard_with(answers)
        assert "needs one PLD" in capsys.readouterr().err
        written = yaml.safe_load((tmp_path / "config.yaml").read_text())
        assert written["pipeline"]["acquisition"]["pld"] == [500.0, 1000.0]
        assert written["pipeline"]["quantification"]["method"] == "single_pld"

    def test_non_tty_exits(self) -> None:
        """Non-interactive terminal exits immediately."""
        with patch("sys.stdin") as mock_stdin:
            mock_stdin.isatty.return_value = False
            with pytest.raises(SystemExit):
                run_wizard()


# ---------------------------------------------------------------------------
# Generic method collector
# ---------------------------------------------------------------------------


class TestCollectMethodConfig:
    """Tests for _collect_method_config() with list, nested and optional fields."""

    @staticmethod
    def _configs() -> dict:
        from typing import Literal

        from pydantic import Field

        from osipy.common.config import MethodConfig
        from osipy.common.models.base import BaseComponent
        from osipy.common.registry import Registry

        class Inner(BaseComponent):
            """Inner component."""

            def __init__(self, steps: int = 10) -> None:
                self.steps = steps

            @property
            def name(self) -> str:
                return "inner"

            @property
            def reference(self) -> str:
                return "No literature reference"

        class InnerAConfig(MethodConfig):
            """Inner component A."""

            method: Literal["a"] = "a"
            steps: int = Field(10, description="number of steps")

        class InnerBConfig(MethodConfig):
            """Inner component B."""

            method: Literal["b"] = "b"

        # The kind starts with "test ": the conformance test skips it.
        inners: Registry[Inner] = Registry("test wizard inner", Inner)
        inners.register("a", config=InnerAConfig)(Inner)
        inners.register("b", config=InnerBConfig)(type("InnerB", (Inner,), {}))

        class OuterConfig(MethodConfig):
            """Outer component with each kind of field."""

            method: Literal["outer"] = "outer"
            scale: float = Field(2.0, description="scale factor")
            delays: tuple[float, ...] = Field((1.0, 2.0), description="delays")
            counts: list[int] = Field(
                default_factory=lambda: [3, 4], description="counts"
            )
            limit: float | None = Field(None, description="optional limit")
            bounds: dict[str, float] | None = Field(None, description="bounds")
            inner: MethodConfig = inners.choice(
                default="a",
                description="inner component",
            )

        return {"outer": OuterConfig}

    def _collect(self, answers: list[str]) -> dict:
        with patch("builtins.input", side_effect=_make_input_fn(answers)):
            return _collect_method_config("Component:", self._configs(), "outer")

    def test_defaults(self) -> None:
        # method, scale, delays, counts, limit, inner method, inner steps
        cfg = self._collect([""] * 7)
        assert cfg == {
            "method": "outer",
            "scale": 2.0,
            "delays": [1.0, 2.0],
            "counts": [3, 4],
            "inner": {"method": "a", "steps": 10},
        }

    def test_list_fields_are_parsed(self) -> None:
        cfg = self._collect(["", "", "0.5, 1.5,2.5", "7,8", "", "", ""])
        assert cfg["delays"] == [0.5, 1.5, 2.5]
        assert cfg["counts"] == [7, 8]

    def test_invalid_list_prompts_again(self) -> None:
        cfg = self._collect(["", "", "1.0, x", "1.0, 3.0", "", "", "", ""])
        assert cfg["delays"] == [1.0, 3.0]

    def test_nested_component_is_collected(self) -> None:
        cfg = self._collect(["", "", "", "", "", "b"])
        assert cfg["inner"] == {"method": "b"}
        cfg = self._collect(["", "", "", "", "", "a", "25"])
        assert cfg["inner"] == {"method": "a", "steps": 25}

    def test_optional_field(self) -> None:
        cfg = self._collect(["", "", "", "", "4.5", "", ""])
        assert cfg["limit"] == 4.5
        assert "bounds" not in cfg
        cfg = self._collect([""] * 7)
        assert "limit" not in cfg

    def test_collected_config_validates(self) -> None:
        cfg = self._collect(["", "3.0", "0.5, 1.5", "", "9", "a", "5"])
        validated = self._configs()["outer"](**cfg)
        assert validated.scale == 3.0
        assert validated.delays == (0.5, 1.5)
        assert validated.limit == 9.0
        assert validated.inner.steps == 5


class TestNestedDefaultsFromParent:
    """Nested prompts take their defaults from the default of the parent."""

    @staticmethod
    def _collect_t1(answers: list[str]) -> dict:
        from osipy.dce import T1_METHODS

        with patch("builtins.input", side_effect=_make_input_fn(answers)):
            return _collect_method_config(
                "T1 mapping method:",
                T1_METHODS.configs,
                default="vfa",
            )

    def test_look_locker_defaults_keep_tolerance(self) -> None:
        """Enter on each prompt keeps the Look-Locker fitter tolerance (1e-8)."""
        from osipy.dce import LookLockerConfig

        cfg = self._collect_t1(["look_locker", *_LM_DEFAULTS])
        assert cfg["fitter"] == {**_LM_FITTER, "tolerance": 1e-8}

        yaml_str = _generate_yaml("dce", {"t1_mapping": cfg}, {"format": "auto"})
        mc = DCEPipelineYAML(**yaml.safe_load(yaml_str)["pipeline"])
        assert mc.t1_mapping == LookLockerConfig()
        assert mc.t1_mapping.fitter.tolerance == 1e-8

    def test_explicit_answer_wins(self) -> None:
        cfg = self._collect_t1(["look_locker", "", "", "1e-4", ""])
        assert cfg["fitter"]["tolerance"] == 1e-4

    def test_other_nested_component_has_its_own_defaults(self) -> None:
        # look_locker, bayesian, n_samples, noise_std, compute_uncertainty,
        # tolerance, r2_threshold
        cfg = self._collect_t1(["look_locker", "bayesian", *[""] * 5])
        assert cfg["fitter"]["method"] == "bayesian"
        assert cfg["fitter"]["tolerance"] == 1e-6

    def test_vfa_defaults_are_unchanged(self) -> None:
        cfg = self._collect_t1(["", "", *_LM_DEFAULTS])
        assert cfg == {"method": "vfa", "fit_method": "linear", "fitter": _LM_FITTER}

    def test_default_config_instance(self) -> None:
        """A config instance as the default gives the defaults of the prompts."""
        from osipy.common.fitting import FITTERS, LMFitterConfig

        default = LMFitterConfig(max_iterations=7)
        with patch("builtins.input", side_effect=_make_input_fn(_LM_DEFAULTS)):
            cfg = _collect_method_config("Fitter:", FITTERS.configs, default=default)
        assert cfg == {**_LM_FITTER, "max_iterations": 7}

    def test_nested_choices_are_live(self) -> None:
        """A fitter registered after import is a choice of the nested prompt."""
        from osipy.common.fitting import FITTERS

        late = type("LateWizardFitter", (FITTERS.component_class("lm"),), {})
        FITTERS.register("late_wizard_fitter")(late)
        try:
            cfg = self._collect_t1(["look_locker", "late_wizard_fitter"])
        finally:
            del FITTERS._classes["late_wizard_fitter"]
            del FITTERS._configs["late_wizard_fitter"]
        assert cfg["fitter"] == {"method": "late_wizard_fitter"}
