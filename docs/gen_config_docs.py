"""Generate YAML configuration reference docs automatically.

This script is run by mkdocs-gen-files during the build process.
It introspects the Pydantic config models from ``osipy.cli.config``
and calls runtime registries to produce an always-accurate reference
page at ``reference/cli-config.md``.

A ``Registry.choice()`` field gives its config models from
the registry at the time this script runs (see ``_selection_members``).
"""

from __future__ import annotations

import inspect
import re
import types
import typing
from enum import Enum
from typing import Any, get_args, get_origin

import mkdocs_gen_files
from pydantic import BaseModel

from osipy.cli.config import (
    _MODALITY_PIPELINE_MODELS,
    BackendConfig,
    DataConfig,
    DCEPipelineYAML,
    LoggingConfig,
    OutputConfig,
    PipelineConfig,
    dump_defaults,
)
from osipy.common.config import METHOD_KEY, MethodConfig
from osipy.common.registry_choice import registry_choice_of

# ---------------------------------------------------------------------------
# Valid values
# ---------------------------------------------------------------------------


def _valid_values(model: type[BaseModel], name: str, field_info: Any) -> list[Any]:
    """Return the values of the Valid values column of a field.

    The values come from the ``Literal`` or ``Enum`` annotation of the field.
    The ``modality`` field is a string with a validator, so its values come
    from the modality table of ``osipy.cli.config``. The ``method`` field of
    a selectable component has no values in this column: the heading of its
    table gives the selection.
    """
    if model is PipelineConfig and name == "modality":
        return list(_MODALITY_PIPELINE_MODELS)
    if issubclass(model, MethodConfig) and name == METHOD_KEY:
        return []
    annotation = field_info.annotation
    if get_origin(annotation) is typing.Literal:
        return list(get_args(annotation))
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return [member.value for member in annotation]
    return []


# ---------------------------------------------------------------------------
# Descriptions
# ---------------------------------------------------------------------------

# Descriptions of the fields that have no ``Field(description=...)`` and that
# are not a nested block.
_FALLBACK_DESCRIPTIONS: dict[tuple[type[BaseModel], str], str] = {
    (PipelineConfig, "modality"): "modality of the data, selects the pipeline",
    (PipelineConfig, "pipeline"): (
        "settings of the pipeline of the modality (see the section of the modality)"
    ),
}


def _description(model: type[BaseModel], name: str, field_info: Any) -> str:
    """Return the text of the Description column of a field.

    The text is the ``description`` of the field. A nested block without a
    description gives the first line of the docstring of its model.
    """
    if field_info.description:
        return field_info.description.strip()
    if (model, name) in _FALLBACK_DESCRIPTIONS:
        return _FALLBACK_DESCRIPTIONS[(model, name)]
    if issubclass(model, MethodConfig) and name == METHOD_KEY:
        return "registry name of the component, selects this table"
    annotation = field_info.annotation
    if (
        isinstance(annotation, type)
        and issubclass(annotation, BaseModel)
        and annotation.__doc__
    ):
        return annotation.__doc__.strip().split("\n")[0]
    return ""


def _escape_text(text: str) -> str:
    """Escape plain text for a table cell (``|``, ``*``, ``_``, ``<``)."""
    return re.sub(r"([\\|*_<`])", r"\\\1", " ".join(text.split()))


def _row(cells: list[str]) -> str:
    """Join cells into a table row.

    A ``|`` in a cell is escaped, so that the cell does not split. A ``|``
    in a code span stays as it is: the table parser does not split there.
    """
    escaped = []
    for cell in cells:
        parts = re.split(r"(`[^`]*`)", cell)
        escaped.append(
            "".join(
                part if part.startswith("`") else re.sub(r"(?<!\\)\|", r"\\|", part)
                for part in parts
            )
        )
    return "| " + " | ".join(escaped) + " |"


# ---------------------------------------------------------------------------
# Anchor / heading helpers
# ---------------------------------------------------------------------------

# Maps model class name -> markdown anchor used in the generated page.
# Populated by _render_table as headings are emitted.
_MODEL_ANCHORS: dict[str, str] = {}


def _heading_to_anchor(heading: str) -> str:
    """Convert a markdown heading to the anchor slug MkDocs generates."""
    slug = heading.lower()
    slug = re.sub(r"[^\w\s-]", "", slug)
    slug = re.sub(r"\s+", "-", slug.strip())
    return slug


# ---------------------------------------------------------------------------
# Type formatting helpers
# ---------------------------------------------------------------------------

_TYPE_NAMES: dict[type, str] = {
    str: "string",
    float: "number",
    int: "integer",
    bool: "boolean",
}


def _format_type(annotation: Any, anchor_of: Any = None) -> str:
    """Render a Python type annotation as a readable string.

    ``anchor_of`` is a function that gives the anchor of the table of a
    config model. If None, the anchor comes from ``_MODEL_ANCHORS``.
    """
    if annotation is inspect.Parameter.empty or annotation is None:
        return ""
    if anchor_of is None:
        anchor_of = _default_anchor

    origin = get_origin(annotation)

    # Union (e.g. str | None) — handles both typing.Union and PEP 604 X | Y
    if origin is typing.Union or isinstance(annotation, types.UnionType):
        args = [a for a in get_args(annotation) if a is not type(None)]
        has_none = len(args) < len(get_args(annotation))
        if len(args) == 1 and has_none:
            return f"{_format_type(args[0], anchor_of)} or null"
        parts = " | ".join(_format_type(a, anchor_of) for a in args)
        return f"{parts} or null" if has_none else parts

    # list[X] and tuple[X, ...]
    if origin in (list, tuple):
        inner = get_args(annotation)
        if inner:
            return f"list of {_format_type(inner[0], anchor_of)}s"
        return "list"

    # dict[K, V]
    if origin is dict:
        return "mapping"

    # Pydantic sub-model — link to its section anchor
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return f"[{annotation.__name__}](#{anchor_of(annotation)})"

    # Literal and Enum: the type of the values. The Valid values column
    # lists the values.
    if origin is typing.Literal:
        return _value_types(get_args(annotation))
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return _value_types([member.value for member in annotation])

    return _TYPE_NAMES.get(annotation, getattr(annotation, "__name__", str(annotation)))


def _value_types(values: Any) -> str:
    """Return the type names of a list of values, for example ``string``."""
    names = dict.fromkeys(
        _TYPE_NAMES.get(type(value), type(value).__name__) for value in values
    )
    return " | ".join(names)


def _default_anchor(model: type[BaseModel]) -> str:
    """Return the anchor of the table of ``model`` from ``_MODEL_ANCHORS``."""
    return _MODEL_ANCHORS.get(model.__name__, model.__name__.lower())


def _format_default(default: Any, anchor_of: Any = None) -> str:
    """Render a default value for display."""
    from pydantic_core import PydanticUndefined

    if anchor_of is None:
        anchor_of = _default_anchor
    if default is ... or default is PydanticUndefined:
        return "**required**"
    if isinstance(default, BaseModel):
        cls_name = type(default).__name__
        return f"*(see [{cls_name}](#{anchor_of(type(default))}))*"
    if default is None:
        return "null"
    if isinstance(default, Enum):
        # The YAML value of an Enum member is its value.
        default = default.value
    if isinstance(default, bool):
        return str(default).lower()
    if isinstance(default, str):
        return f'`"{default}"`'
    if isinstance(default, tuple):
        return f"`{list(default)}`"
    return f"`{default}`"


# ---------------------------------------------------------------------------
# Table rendering
# ---------------------------------------------------------------------------

# Links of one table: (field name, config model) -> anchor of the table that
# documents that config model as a selection of that field.
_Links = dict[tuple[str, type[BaseModel]], str]


def _render_table(
    model: type[BaseModel],
    *,
    heading: str,
    heading_level: int = 3,
    yaml_prefix: str = "",
    anchor: str | None = None,
    defaults: BaseModel | None = None,
    links: _Links | None = None,
) -> list[str]:
    """Render a markdown table for *model*'s fields.

    Parameters
    ----------
    model : type[BaseModel]
        Config model to document.
    heading : str
        Heading text of the table.
    heading_level : int
        Markdown heading level.
    yaml_prefix : str
        Prefix of each key in the first column.
    anchor : str | None
        Explicit anchor of the heading. If None, the anchor is the slug that
        MkDocs makes from the heading, and the table becomes the link target
        of ``model`` in ``_MODEL_ANCHORS``.
    defaults : BaseModel | None
        Instance of ``model`` that gives the value of the Default column. If
        None, the column shows the field defaults of ``model``.
    links : dict | None
        Anchors of the tables of the selection fields of this table.

    Returns
    -------
    list[str]
        Markdown lines.
    """
    links = links or {}
    prefix = "#" * heading_level
    if anchor is None:
        # Register the anchor so cross-references resolve correctly
        _MODEL_ANCHORS[model.__name__] = _heading_to_anchor(heading)
        lines: list[str] = [f"{prefix} {heading}", ""]
    else:
        lines = [f"{prefix} {heading} {{ #{anchor} }}", ""]
    if model.__doc__:
        lines.append(model.__doc__.strip().split("\n")[0])
        lines.append("")

    lines.append("| Field | Type | Default | Valid values | Description |")
    lines.append("|-------|------|---------|--------------|-------------|")

    for name, field_info in model.model_fields.items():

        def anchor_of(target: type[BaseModel], field_name: str = name) -> str:
            return links.get((field_name, target)) or _default_anchor(target)

        type_str = _format_field_type(field_info, anchor_of)
        if defaults is not None:
            default = getattr(defaults, name)
        else:
            default = field_info.get_default(call_default_factory=True)
        if registry_choice_of(field_info) is not None and isinstance(
            default, MethodConfig
        ):
            # A selection: the registry name of the default component, with
            # a link to its table.
            default_str = f"[`{default.method}`](#{anchor_of(type(default))})"
        else:
            default_str = _format_default(default, anchor_of)
        yaml_key = f"`{yaml_prefix}{name}`" if yaml_prefix else f"`{name}`"

        vals = _valid_values(model, name, field_info)
        valid_str = ", ".join(f"`{v}`" for v in vals)
        description = _escape_text(_description(model, name, field_info))

        lines.append(_row([yaml_key, type_str, default_str, valid_str, description]))

    lines.append("")
    return lines


def _format_field_type(field_info: Any, anchor_of: Any = None) -> str:
    """Render the type of a model field as a readable string.

    A ``Registry.choice()`` field gives one link for each
    config model in its registry, in the order of the registry names.
    """
    field_choice = registry_choice_of(field_info)
    if field_choice is not None:
        configs = field_choice.registry.configs
        return " | ".join(
            _format_type(configs[name], anchor_of) for name in sorted(configs)
        )
    return _format_type(field_info.annotation, anchor_of)


def _selection_members(field_info: Any) -> list[tuple[str, type[BaseModel]]]:
    """Return the components that a component-selection field accepts.

    A ``Registry.choice()`` field gives the registry names
    and the config models that its registry holds at the time of the call.
    Any other field gives an empty list. The order is stable (sorted by the
    class name of the config model).
    """
    field_choice = registry_choice_of(field_info)
    if field_choice is None:
        return []
    return sorted(
        field_choice.registry.configs.items(), key=lambda item: item[1].__name__
    )


class _Context:
    """One place where a selection field occurs.

    Parameters
    ----------
    choice : str | None
        Discriminator value of the parent table (for example ``"segmented"``
        for the ``fitter`` field of the segmented method). None for a field
        of a table that is not a selection.
    default : BaseModel | None
        Default value of the field in this place.
    links : dict
        Links of the parent table. The tables of the field are added to it.
    """

    def __init__(
        self, choice: str | None, default: BaseModel | None, links: _Links
    ) -> None:
        self.choice = choice
        self.default = default
        self.links = links


class _ComponentTable:
    """One table of a selectable component.

    Parameters
    ----------
    model : type[BaseModel]
        Config model of the component.
    heading : str
        Heading text of the table.
    anchor : str
        Anchor of the heading.
    defaults : BaseModel
        Instance of ``model`` that gives the Default column.
    """

    def __init__(
        self, model: type[BaseModel], heading: str, anchor: str, defaults: BaseModel
    ) -> None:
        self.model = model
        self.heading = heading
        self.anchor = anchor
        self.defaults = defaults
        self.links: _Links = {}


def _anchor_slug(*parts: str) -> str:
    """Join text parts into an anchor: lower case, words joined by ``-``."""
    return "-".join(
        slug
        for part in parts
        if (slug := re.sub(r"[^\w]+", "-", part.lower()).strip("-"))
    )


def _component_tables(
    field_info: Any,
    *,
    path: str,
    modality: str,
    contexts: list[_Context],
) -> list[_ComponentTable]:
    """List the tables of a component-selection field.

    Each member of the field is a :class:`MethodConfig` of the registry of
    the field. Its registry name is the selectable option. The Default column
    of a table shows the values that apply in the place of the field: the
    default instance of the field when it selects the member, and the field
    defaults of the member otherwise.

    A field can occur in more than one place (``contexts``), for example the
    ``fitter`` field of each fitting method. If the defaults of a member are
    equal in all places, the member gets one table. If not, the member gets
    one table for each set of defaults, and the heading names the parent
    methods to which the table applies.

    A member field that selects a nested component (for example ``fitter``)
    adds the tables of that component after the table of the last member
    that has the field.
    """
    parent_path = path.rsplit(".", 1)[0]
    tables: list[_ComponentTable] = []
    # Nested selection fields: name -> (field, contexts, index after which
    # the nested tables are inserted).
    nested: dict[str, tuple[Any, list[_Context], int]] = {}

    for choice, member in _selection_members(field_info):
        title = f"`{path}` with `{METHOD_KEY}: {choice}`"

        # Group the places by the defaults that the member has there.
        groups: list[tuple[BaseModel, list[_Context]]] = []
        for context in contexts:
            defaults = context.default if type(context.default) is member else member()
            for group_defaults, group_contexts in groups:
                if group_defaults == defaults:
                    group_contexts.append(context)
                    break
            else:
                groups.append((defaults, [context]))

        for defaults, group_contexts in groups:
            heading = title
            anchor = _anchor_slug(modality, path, choice)
            if len(groups) > 1:
                parents = [str(c.choice) for c in group_contexts]
                listed = " and ".join(f"`{name}`" for name in parents)
                noun = "method" if len(parents) == 1 else "methods"
                heading = f"{title}, for the `{parent_path}` {noun} {listed}"
                anchor = _anchor_slug(anchor, "for", *parents)
            table = _ComponentTable(member, heading, anchor, defaults)
            tables.append(table)
            for context in group_contexts:
                context.links[(path.rsplit(".", 1)[-1], member)] = anchor
            for sub_name, sub_field in member.model_fields.items():
                if registry_choice_of(sub_field) is None:
                    continue
                sub_default = getattr(defaults, sub_name)
                sub_context = _Context(
                    choice,
                    sub_default if isinstance(sub_default, BaseModel) else None,
                    table.links,
                )
                _, sub_contexts, _ = nested.get(sub_name, (None, [], 0))
                nested[sub_name] = (
                    sub_field,
                    [*sub_contexts, sub_context],
                    len(tables),
                )

    # Insert the nested tables, last position first so that the earlier
    # positions stay valid.
    for sub_name, (sub_field, sub_contexts, position) in sorted(
        nested.items(), key=lambda item: item[1][2], reverse=True
    ):
        tables[position:position] = _component_tables(
            sub_field,
            path=f"{path}.{sub_name}",
            modality=modality,
            contexts=sub_contexts,
        )
    return tables


def _field_default(field_info: Any) -> BaseModel | None:
    """Return the default config instance of a selection field, or None."""
    field_choice = registry_choice_of(field_info)
    if field_choice is not None and field_choice.default is not None:
        return field_choice.default
    default = field_info.get_default(call_default_factory=True)
    return default if isinstance(default, BaseModel) else None


def _modality_component_tables(
    parent: type[BaseModel], modality: str
) -> tuple[list[_ComponentTable], dict[type[BaseModel], _Links]]:
    """List the tables of every component block of a modality.

    Returns
    -------
    tables : list[_ComponentTable]
        Tables in the order of the page.
    owner_links : dict[type[BaseModel], dict]
        For each model that owns a selection field (the pipeline model, or
        the model of a nested block such as ``fitting``), the links of its
        table.
    """
    tables: list[_ComponentTable] = []
    owner_links: dict[type[BaseModel], _Links] = {}
    for field_name in _component_fields(parent):
        # A dotted name selects a field of a nested block, for example
        # ``fitting.fitter``.
        owner: Any = parent
        *blocks, leaf = field_name.split(".")
        for block in blocks:
            owner = owner.model_fields[block].annotation
        field_info = owner.model_fields[leaf]
        context = _Context(
            None, _field_default(field_info), owner_links.setdefault(owner, {})
        )
        tables.extend(
            _component_tables(
                field_info,
                path=f"pipeline.{field_name}",
                modality=modality,
                contexts=[context],
            )
        )
    return tables, owner_links


def _render_component_tables(tables: list[_ComponentTable]) -> list[str]:
    """Render the tables of the selectable components of a modality.

    Each table has a heading of level 3, so that the table of contents of
    the page lists it (``toc_depth`` is 3 in ``mkdocs.yml``).
    """
    lines: list[str] = []
    for table in tables:
        lines.extend(
            _render_table(
                table.model,
                heading=table.heading,
                heading_level=3,
                anchor=table.anchor,
                defaults=table.defaults,
                links=table.links,
            )
        )
    return lines


# ---------------------------------------------------------------------------
# Main document assembly
# ---------------------------------------------------------------------------

# Heading constants — used by _render_table to register anchors, and
# referenced by sub-model links in _format_type / _format_default.
# Shared-section models are rendered BEFORE pipeline models so that
# cross-references from PipelineConfig fields resolve correctly.

_SHARED_HEADINGS: list[tuple[type[BaseModel], str]] = [
    (DataConfig, "`data:` (DataConfig)"),
    (OutputConfig, "`output:` (OutputConfig)"),
    (BackendConfig, "`backend:` (BackendConfig)"),
    (LoggingConfig, "`logging:` (LoggingConfig)"),
]

# Component-selection fields of a pipeline model whose order on the page is
# not the order of the model fields. A dotted name selects a field of a
# nested block. Each component of a field gets a sub-table, so that the
# selection of a method shows exactly its parameters.
_COMPONENT_FIELD_ORDER: dict[type[BaseModel], list[str]] = {
    DCEPipelineYAML: ["model", "fitting.fitter", "t1_mapping", "concentration", "aif"],
}


def _blocks(parent: type[BaseModel]) -> list[tuple[str, type[BaseModel]]]:
    """Return the nested blocks of a pipeline model: (key, model) pairs."""
    return [
        (name, field.annotation)
        for name, field in parent.model_fields.items()
        if registry_choice_of(field) is None
        and isinstance(field.annotation, type)
        and issubclass(field.annotation, BaseModel)
    ]


def _component_fields(parent: type[BaseModel]) -> list[str]:
    """Return the names of the component-selection fields of a pipeline model."""
    if parent in _COMPONENT_FIELD_ORDER:
        return _COMPONENT_FIELD_ORDER[parent]
    return [
        name
        for name, field in parent.model_fields.items()
        if registry_choice_of(field) is not None
    ]


def _headings(
    modality_model: type[BaseModel],
) -> list[tuple[type[BaseModel], str, int]]:
    """Return (model, heading, level) of a pipeline model and of its blocks."""
    return [
        (modality_model, f"`pipeline:` ({modality_model.__name__})", 3),
        *(
            (block, f"`pipeline.{key}:` ({block.__name__})", 3)
            for key, block in _blocks(modality_model)
        ),
    ]


def _default_config_block(modality: str) -> list[str]:
    """Return the collapsed block with the default config of a modality.

    The text is that of ``osipy --dump-defaults <modality>``.
    """
    lines = [f'??? example "Default {modality.upper()} config"', "", "    ```yaml"]
    lines.extend(
        f"    {line}".rstrip() for line in dump_defaults(modality).splitlines()
    )
    lines.extend(["    ```", ""])
    return lines


def generate() -> str:
    """Build the full reference page as a markdown string."""
    _MODEL_ANCHORS.clear()

    # Pre-register anchors for all models so forward-references work.
    # These will be overwritten with the same values by _render_table.
    _pre_register = [
        (PipelineConfig, "PipelineConfig"),
        *_SHARED_HEADINGS,
        *(
            (model, heading)
            for parent in _MODALITY_PIPELINE_MODELS.values()
            for model, heading, _level in _headings(parent)
        ),
    ]
    for model_cls, heading in _pre_register:
        _MODEL_ANCHORS[model_cls.__name__] = _heading_to_anchor(heading)

    # Tables of the selectable components of each modality, and the links
    # from the selection fields of the parent tables to these tables.
    components = {
        parent: _modality_component_tables(parent, modality)
        for modality, parent in _MODALITY_PIPELINE_MODELS.items()
    }

    doc: list[str] = []

    doc.append("# YAML Configuration Reference")
    doc.append("")
    doc.append(
        "Each table is one mapping of the YAML file. "
        "`osipy --dump-defaults <modality>` writes a complete file with the "
        "defaults (`dce`, `dsc`, `asl` or `ivim`), and "
        "`osipy --validate <file>` checks a file. "
        "The section of each modality starts with its default file. "
        "The page is generated from the config models and the registries."
    )
    doc.append("")

    # -- Top-level --------------------------------------------------------
    doc.append("## Top-level fields")
    doc.append("")
    doc.append("Every configuration file has these top-level keys:")
    doc.append("")
    doc.extend(_render_table(PipelineConfig, heading="PipelineConfig", heading_level=3))

    # -- Shared sections --------------------------------------------------
    doc.append("## Shared sections")
    doc.append("")
    doc.append("These sections are common to all modalities.")
    doc.append("")

    for model, heading in _SHARED_HEADINGS:
        doc.extend(_render_table(model, heading=heading, heading_level=3))

    # -- Modalities ----------------------------------------------------------
    for modality, parent in _MODALITY_PIPELINE_MODELS.items():
        tables, owner_links = components[parent]
        doc.append(f"## {modality.upper()} Pipeline")
        doc.append("")
        doc.append(f"Set `modality: {modality}` and configure these under `pipeline:`.")
        doc.append("")
        doc.extend(_default_config_block(modality))
        for model, heading, level in _headings(parent):
            doc.extend(
                _render_table(
                    model,
                    heading=heading,
                    heading_level=level,
                    links=owner_links.get(model),
                )
            )
        doc.extend(_render_component_tables(tables))

    return "\n".join(doc)


# ---------------------------------------------------------------------------
# Entry point — called by mkdocs-gen-files
# ---------------------------------------------------------------------------

# mkdocs-gen-files runs this script with ``runpy.run_path``, which sets
# ``__name__`` to ``"<run_path>"``. An import (for example from a test) does
# not write the page.
if __name__ in ("<run_path>", "__main__"):
    content = generate()
    with mkdocs_gen_files.open("reference/cli-config.md", "w") as f:
        f.write(content)
