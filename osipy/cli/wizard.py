"""Interactive configuration wizard for osipy.

Walks the user through an interactive Q&A to produce a validated YAML
config file.  Invoked via ``osipy --help-me-pls``.
"""

from __future__ import annotations

import sys
import types
import typing
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

from osipy.cli.config import (
    _MODALITY_PIPELINE_MODELS,
    DataConfig,
    PipelineConfig,
    _config_yaml,
    _literal_choices,
)
from osipy.common.config import METHOD_KEY
from osipy.common.registry_choice import registry_choice_of

# ---------------------------------------------------------------------------
# Prompt utilities
# ---------------------------------------------------------------------------


def _check_tty() -> None:
    """Exit with a helpful message if stdin is not a terminal."""
    if not sys.stdin.isatty():
        print(
            "Error: --help-me-pls requires an interactive terminal.\n"
            "Use --dump-defaults MODALITY to generate a config non-interactively.",
            file=sys.stderr,
        )
        raise SystemExit(1)


def _read(prompt: str) -> str:
    """Return the answer to ``prompt`` without surrounding white space.

    End of input and Ctrl-C stop the wizard with exit code 130.
    """
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        raise SystemExit(130) from None


def _prompt_choice(
    prompt: str,
    options: list[str],
    descriptions: list[str] | None = None,
    default: str | None = None,
) -> str:
    """Show a numbered menu and return the selected option string.

    Accepts a number (1-based) or the option name. Enter selects the
    default when one is provided.
    """
    print(f"\n{prompt}")
    for i, opt in enumerate(options, 1):
        marker = " (default)" if opt == default else ""
        desc = f" - {descriptions[i - 1]}" if descriptions else ""
        print(f"  [{i}] {opt}{desc}{marker}")

    hint = f" [{default}]" if default else ""
    while True:
        raw = _read(f"  Choice{hint}: ")

        if raw == "" and default is not None:
            return default

        # Accept by number
        if raw.isdigit():
            idx = int(raw) - 1
            if 0 <= idx < len(options):
                return options[idx]

        # Accept by name (case-insensitive)
        lower = raw.lower()
        for opt in options:
            if opt.lower() == lower:
                return opt

        print(f"  Invalid choice. Enter 1-{len(options)} or a name from the list.")


def _prompt_value(
    prompt: str,
    default: Any = None,
    expected_type: type = str,
    required: bool = False,
) -> Any:
    """Prompt for a single value with type coercion.

    Returns *None* when the user presses Enter on an optional field.
    """
    hint = f" [{default}]" if default is not None else ""
    while True:
        raw = _read(f"  {prompt}{hint}: ")

        if raw == "":
            if default is not None:
                return default
            if not required:
                return None
            print("  A value is required.")
            continue

        try:
            if expected_type is bool:
                if raw.lower() in ("true", "yes", "y", "1"):
                    return True
                if raw.lower() in ("false", "no", "n", "0"):
                    return False
                print("  Enter yes or no.")
                continue
            return expected_type(raw)
        except (ValueError, TypeError):
            print(f"  Could not parse as {expected_type.__name__}. Try again.")


def _prompt_path(prompt: str, default: str | None = None) -> str | None:
    """Prompt for a file path.  Returns *None* when skipped."""
    hint = f" [{default}]" if default else " (Enter to skip)"
    return _read(f"  {prompt}{hint}: ") or default


# ---------------------------------------------------------------------------
# Per-modality collectors
# ---------------------------------------------------------------------------


def _collect_data_config(
    modality: str, pipeline_config: dict[str, Any]
) -> dict[str, Any]:
    """Collect the ``data:`` section (shared, with modality-aware fields).

    ``pipeline_config`` holds the already-collected pipeline settings. It
    decides which optional data prompts to show (e.g. T1 map only when the
    user has T1 data, AIF file only when the AIF source is ``"provided"``).
    """
    print("\n--- Data Configuration ---")
    cfg: dict[str, Any] = {}

    cfg["format"] = _prompt_choice(
        "Data format:",
        _literal_choices(DataConfig.model_fields["format"]) or [],
        default="auto",
    )

    mask = _prompt_path("Tissue mask path")
    if mask:
        cfg["mask"] = mask

    if cfg["format"] == "bids":
        cfg["subject"] = _prompt_value("BIDS subject ID", required=True)
        session = _prompt_value("BIDS session ID")
        if session:
            cfg["session"] = session

    # --- Modality-specific data fields ---
    if modality == "dce":
        # Only ask for T1 map when the user has T1 data (no t1_assumed)
        acq = pipeline_config.get("acquisition", {})
        if "t1_assumed" not in acq:
            t1_map = _prompt_path(
                "Pre-computed T1 map path (skip if raw T1 data is in the data dir)"
            )
            if t1_map:
                cfg["t1_map"] = t1_map

        # Only ask for the AIF file when the AIF source takes a provided AIF
        from osipy.common.aif import AIF_SOURCES

        aif_name = pipeline_config.get("aif", {}).get(METHOD_KEY)
        if (
            aif_name in AIF_SOURCES
            and AIF_SOURCES.component_class(aif_name).needs_provided_aif
        ):
            aif_file = _prompt_path("Custom AIF file path")
            if aif_file:
                cfg["aif_file"] = aif_file

    elif modality == "asl":
        m0 = _prompt_path("M0 calibration image path")
        if m0:
            cfg["m0_data"] = m0
        else:
            print("  Note: Without M0 data, CBF will be in relative units (M0=1).")

    elif modality == "ivim":
        b_source = _prompt_choice(
            "B-values source:",
            ["auto", "inline", "file"],
            default="auto",
        )
        if b_source == "file":
            bfile = _prompt_path("B-values file path")
            if bfile:
                cfg["b_values_file"] = bfile
        elif b_source == "inline":
            raw = _prompt_value(
                "B-values (comma-separated, s/mm^2)",
                required=True,
            )
            cfg["b_values"] = [float(x) for x in str(raw).split(",")]

    return cfg


def _prompt_list(prompt: str, default: Any) -> list[Any]:
    """Prompt for a comma-separated list of one or more values.

    The type of the first default element sets the element type. Enter
    selects the default.
    """
    element_type = type(default[0]) if default else float
    hint = ", ".join(str(v) for v in default)
    while True:
        raw = _prompt_value(
            f"{prompt} (comma-separated)", default=hint, expected_type=str
        )
        try:
            values = [element_type(x) for x in str(raw).split(",") if x.strip()]
        except (ValueError, TypeError):
            values = []
        if values:
            return values
        print(f"  Could not parse as a list of {element_type.__name__}.")


def _optional_scalar_type(annotation: Any) -> type | None:
    """Return the scalar type of an ``X | None`` annotation, else None."""
    origin = typing.get_origin(annotation)
    if origin is not typing.Union and not isinstance(annotation, types.UnionType):
        return None
    args = [a for a in typing.get_args(annotation) if a is not type(None)]
    if len(args) == 1 and args[0] in (float, int, str, bool):
        scalar: type = args[0]
        return scalar
    return None


def _collect_method_config(
    label: str, configs: dict[str, Any], default: str | BaseModel
) -> dict[str, Any]:
    """Prompt for a registry-derived selection plus its config model's params.

    *configs* maps each selectable name to its config model. Pass the live
    mapping of a registry (``registry.configs``). *default* is the default
    selection: a name, or a config instance. With a config instance, the
    prompts of the component that the instance selects take their defaults
    from the instance. The prompts of each other component take their
    defaults from its config model.
    """
    default_name = default if isinstance(default, str) else getattr(default, METHOD_KEY)
    chosen = _prompt_choice(label, sorted(configs), default=str(default_name))
    # The default instance applies only to the component that it selects.
    if not isinstance(default, configs[chosen]):
        default = configs[chosen]()
    return {METHOD_KEY: chosen, **_collect_fields(default)}


def _collect_fields(defaults: BaseModel) -> dict[str, Any]:
    """Prompt for each field of a config model, in the order of the model.

    *defaults* is an instance of the model that gives the default of each
    prompt. A selected component brings exactly its own options:

    * A scalar field prompts for one value.
    * A ``Literal`` or enum field shows its values as a menu.
    * A list-valued field (for example ``plds``) prompts for
      comma-separated values.
    * A field that selects a nested component (for example ``fitter``)
      prompts for the selection and for the options of the selected component.
      The names come from the registry of the field at the time of the
      prompt. The default of the field in the parent gives the defaults of
      the nested prompts.
    * A field that holds a model (for example ``acquisition``) prompts for
      each of its fields.
    * An optional scalar field (default ``None``) prompts too. Enter leaves
      the field out.
    * A mapping field (for example ``bounds``) has no inline prompt. It
      keeps the config default, and the user can edit the YAML.

    Two branches depend on earlier answers: an assumed T1 (DCE
    ``t1_assumed``) skips ``t1_mapping``, and the ASL ``pld`` takes one
    value or a list for multi-PLD data, which makes ``multi_pld`` the
    default ``quantification``.
    """
    cfg: dict[str, Any] = {}
    for name, field in type(defaults).model_fields.items():
        default = getattr(defaults, name)
        label = f"{name} - {field.description}" if field.description else name
        field_choice = registry_choice_of(field)
        choices = _literal_choices(field)
        # The two branches read the answers of ``acquisition``, thus the YAML
        # models declare ``acquisition`` before ``t1_mapping`` and
        # ``quantification``.
        acquisition = cfg.get("acquisition", {})
        if name == METHOD_KEY or (name == "t1_mapping" and "t1_assumed" in acquisition):
            continue
        if name == "quantification" and isinstance(acquisition.get("pld"), list):
            default = "multi_pld"
        if name == "pld":
            plds = _prompt_list(f"{label}, one value per PLD", [default])
            cfg[name] = plds[0] if len(plds) == 1 else plds
        elif field_choice is not None:
            cfg[name] = _collect_method_config(
                f"{label}:", field_choice.registry.configs, default
            )
        elif isinstance(default, BaseModel):
            print(f"\n--- {name} ---")
            cfg[name] = _collect_fields(default)
        elif choices:
            cfg[name] = _prompt_choice(f"{label}:", choices, default=str(default))
        elif isinstance(default, (list, tuple)):
            cfg[name] = _prompt_list(label, default)
        elif default is None:
            scalar = _optional_scalar_type(field.annotation)
            if scalar is not None:
                hint = f", for example {field.examples[0]}" if field.examples else ""
                value = _prompt_value(
                    f"{label} (Enter to skip{hint})", expected_type=scalar
                )
                if value is not None:
                    cfg[name] = value
        elif not isinstance(default, dict):
            cfg[name] = _prompt_value(
                label, default=default, expected_type=type(default)
            )
    return cfg


# ---------------------------------------------------------------------------
# YAML generation
# ---------------------------------------------------------------------------


def _generate_yaml(
    modality: str,
    pipeline_config: dict[str, Any],
    data_config: dict[str, Any],
) -> str:
    """Validate the answers, then build a YAML string with inline comments."""
    config = PipelineConfig(
        modality=modality, pipeline=pipeline_config, data=data_config
    )
    return _config_yaml(config)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run_wizard() -> None:
    """Run the interactive configuration wizard.

    Walks the user through modality selection, data configuration, and
    modality-specific pipeline settings, then writes a validated YAML
    config file.
    """
    _check_tty()

    print("osipy Configuration Wizard")
    print("=" * 40)

    # Step 1: Select modality
    modality = _prompt_choice(
        "Select a modality:",
        list(_MODALITY_PIPELINE_MODELS),
        descriptions=[m.description for m in _MODALITY_PIPELINE_MODELS.values()],
    )

    # Step 2: Modality-specific pipeline settings (collected first so
    # data prompts can adapt — e.g. T1 map vs assumed T1, AIF file)
    print(f"\n--- {modality.upper()} Pipeline Settings ---")
    pipeline_config = _collect_fields(_MODALITY_PIPELINE_MODELS[modality]())

    # Step 3: Data configuration (informed by pipeline choices)
    data_config = _collect_data_config(modality, pipeline_config)

    # Step 4: Validate, generate, write
    try:
        yaml_str = _generate_yaml(modality, pipeline_config, data_config)
    except ValueError as exc:
        # Keep the answers: write them as they are, so the user can correct
        # the file by hand.
        print(f"Warning: generated config did not validate: {exc}", file=sys.stderr)
        answers = {"modality": modality, "pipeline": pipeline_config}
        yaml_str = yaml.safe_dump({**answers, "data": data_config}, sort_keys=False)

    print("\n--- Generated Configuration ---")
    print(yaml_str)

    # Prompt for output path
    output_path = _prompt_path("Output file path", default="config.yaml")
    if output_path is None:
        output_path = "config.yaml"

    out = Path(output_path)
    if out.exists() and not _prompt_value(
        f"{out} already exists. Overwrite?", default=False, expected_type=bool
    ):
        print("Aborted.")
        return

    out.write_text(yaml_str, encoding="utf-8")
    print(f"\nConfig written to {out}")
    print(f"Next step: osipy {out} /path/to/data")
