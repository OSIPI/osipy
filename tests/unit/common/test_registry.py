"""Tests for the generic component registry."""

from __future__ import annotations

import logging
from typing import Literal

import pytest
from pydantic import BaseModel, ValidationError

from osipy.common import Registry as ExportedRegistry
from osipy.common import all_registries as exported_all_registries
from osipy.common.config import MethodConfig
from osipy.common.exceptions import DataValidationError
from osipy.common.models.base import BaseComponent
from osipy.common.registry import Registry, all_registries
from osipy.common.registry_choice import RegistryChoice, registry_choice_of

# Registries made here have a kind that starts with "test ". The conformance
# test skips them.


class Widget(BaseComponent):
    """Dummy component base."""

    @property
    def name(self) -> str:
        return type(self).__name__

    @property
    def reference(self) -> str:
        return "No literature reference"


class Inner(BaseModel):
    """Nested config object."""

    depth: int = 1


class PlainWidget(Widget):
    """Component without options."""


class OptionWidget(Widget):
    """Component with options and one constructor-only parameter."""

    def __init__(
        self,
        size: int = 3,
        label: str = "a",
        inner: Inner | None = None,
        scratch: list[int] | None = None,
    ) -> None:
        self.size = size
        self.label = label
        self.inner = inner
        self.scratch = scratch


class OptionConfig(MethodConfig):
    method: Literal["option"] = "option"
    size: int = 3
    label: str = "a"
    inner: Inner | None = None


class RequiredWidget(Widget):
    """Component with a constructor parameter that has no default."""

    def __init__(self, size: int) -> None:
        self.size = size


def make_registry(suffix: str = "widget") -> Registry[Widget]:
    return Registry(f"test {suffix}", Widget)


@pytest.fixture
def registry() -> Registry[Widget]:
    reg = make_registry()
    reg.register("plain")(PlainWidget)
    reg.register("option", config=OptionConfig)(OptionWidget)
    return reg


class TestConstruction:
    def test_exported_from_common(self):
        assert ExportedRegistry is Registry
        assert exported_all_registries is all_registries

    def test_base_must_be_component(self):
        with pytest.raises(TypeError, match="BaseComponent"):
            Registry("test bad", dict)  # type: ignore[type-var]

    def test_base_must_be_class(self):
        with pytest.raises(TypeError, match="BaseComponent"):
            Registry("test bad", Widget())  # type: ignore[arg-type]

    def test_all_registries_contains_new_registry(self):
        before = all_registries()
        reg = make_registry("tracked")
        after = all_registries()
        assert reg not in before
        assert after[-1] is reg
        assert after[: len(before)] == before


class TestRegister:
    def test_decorator_returns_class(self):
        reg = make_registry()

        @reg.register("plain")
        class Local(Widget):
            pass

        assert reg.component_class("plain") is Local
        assert isinstance(Local(), Widget)

    def test_class_must_subclass_base(self):
        reg = make_registry()
        with pytest.raises(TypeError, match="not a subclass of Widget"):
            reg.register("x")(dict)

    def test_config_must_be_method_config(self):
        class NotMethodConfig(BaseModel):
            method: Literal["x"] = "x"

        reg = make_registry()
        with pytest.raises(TypeError, match="MethodConfig subclass"):
            reg.register("x", config=NotMethodConfig)(PlainWidget)  # type: ignore[arg-type]

    def test_config_must_set_the_method_field(self):
        class NoMethod(MethodConfig):
            size: int = 3

        reg = make_registry()
        with pytest.raises(TypeError, match=r"Literal\['x'\]"):
            reg.register("x", config=NoMethod)(OptionWidget)

    def test_discriminator_must_be_literal(self):
        class StrDiscriminator(MethodConfig):
            method: str = "x"

        reg = make_registry()
        with pytest.raises(TypeError, match=r"Literal\['x'\]"):
            reg.register("x", config=StrDiscriminator)(PlainWidget)

    def test_discriminator_literal_must_equal_name(self):
        class OtherName(MethodConfig):
            method: Literal["y"] = "y"

        reg = make_registry()
        with pytest.raises(TypeError, match=r"Literal\['x'\]"):
            reg.register("x", config=OtherName)(PlainWidget)

    def test_discriminator_literal_must_have_one_value(self):
        class TwoNames(MethodConfig):
            method: Literal["x", "y"] = "x"

        reg = make_registry()
        with pytest.raises(TypeError, match=r"Literal\['x'\]"):
            reg.register("x", config=TwoNames)(PlainWidget)

    def test_discriminator_must_have_default(self):
        class NoDefault(MethodConfig):
            method: Literal["x"]

        reg = make_registry()
        with pytest.raises(TypeError, match="with default 'x'"):
            reg.register("x", config=NoDefault)(PlainWidget)

    def test_field_must_be_init_parameter(self):
        class ExtraField(MethodConfig):
            method: Literal["x"] = "x"
            size: int = 3
            colour: str = "red"

        reg = make_registry()
        with pytest.raises(TypeError, match="'colour' is not a keyword parameter"):
            reg.register("x", config=ExtraField)(OptionWidget)

    def test_field_rejected_when_class_has_no_init(self):
        class SizeOnly(MethodConfig):
            method: Literal["x"] = "x"
            size: int = 3

        reg = make_registry()
        with pytest.raises(TypeError, match="'size' is not a keyword parameter"):
            reg.register("x", config=SizeOnly)(PlainWidget)

    def test_field_rejected_for_var_keyword(self):
        class Kwargs(Widget):
            def __init__(self, **size: int) -> None:
                self.size = size

        class SizeOnly(MethodConfig):
            method: Literal["x"] = "x"
            size: int = 3

        reg = make_registry()
        with pytest.raises(TypeError, match="'size' is not a keyword parameter"):
            reg.register("x", config=SizeOnly)(Kwargs)

    def test_default_must_equal_init_default(self):
        class OtherDefault(MethodConfig):
            method: Literal["x"] = "x"
            size: int = 4

        reg = make_registry()
        with pytest.raises(TypeError, match="default of config field 'size'"):
            reg.register("x", config=OtherDefault)(OptionWidget)

    def test_required_field_with_init_default_is_rejected(self):
        class RequiredField(MethodConfig):
            method: Literal["x"] = "x"
            size: int

        reg = make_registry()
        with pytest.raises(TypeError, match="'size' has no default"):
            reg.register("x", config=RequiredField)(OptionWidget)

    def test_default_not_compared_when_init_has_none(self):
        class SizeConfig(MethodConfig):
            method: Literal["x"] = "x"
            size: int = 9

        reg = make_registry("required")
        reg.register("x", config=SizeConfig)(RequiredWidget)
        assert reg.create("x").size == 9  # type: ignore[attr-defined]

    def test_keyword_only_parameter_is_accepted(self):
        class KeywordOnly(Widget):
            def __init__(self, *, size: int = 3) -> None:
                self.size = size

        class SizeConfig(MethodConfig):
            method: Literal["x"] = "x"
            size: int = 3

        reg = make_registry()
        reg.register("x", config=SizeConfig)(KeywordOnly)
        assert reg.create(SizeConfig(size=8)).size == 8  # type: ignore[attr-defined]

    def test_init_parameter_without_field_is_allowed(self, registry):
        assert "scratch" not in OptionConfig.model_fields
        assert registry.component_class("option")(scratch=[1]).scratch == [1]

    def test_failed_registration_adds_nothing(self):
        reg = make_registry()
        with pytest.raises(TypeError):
            reg.register("x")(dict)
        assert len(reg) == 0

    def test_generated_config(self, registry):
        config = registry.config_class("plain")
        assert issubclass(config, MethodConfig)
        assert config.__name__ == "PlainWidgetConfig"
        assert list(config.model_fields) == ["method"]
        assert config().method == "plain"  # type: ignore[attr-defined]
        assert config.__doc__
        assert "plain" in config.__doc__
        with pytest.raises(ValidationError):
            config(method="other")
        with pytest.raises(ValidationError):
            config(extra=1)

    def test_overwrite_logs_warning(self, registry, caplog):
        class Replacement(Widget):
            pass

        with caplog.at_level(logging.WARNING, logger="osipy.common.registry"):
            registry.register("plain")(Replacement)

        assert registry.component_class("plain") is Replacement
        assert registry.config_class("plain").__name__ == "ReplacementConfig"
        messages = [r.getMessage() for r in caplog.records]
        assert len(messages) == 1
        assert "PlainWidget" in messages[0]
        assert "Replacement" in messages[0]
        assert "'plain'" in messages[0]

    def test_first_registration_logs_nothing(self, caplog):
        reg = make_registry()
        with caplog.at_level(logging.WARNING, logger="osipy.common.registry"):
            reg.register("plain")(PlainWidget)
        assert caplog.records == []


class TestLookup:
    def test_get_returns_new_instance(self, registry):
        first = registry.create("option")
        second = registry.create("option")
        assert isinstance(first, OptionWidget)
        assert first is not second

    def test_list_is_sorted(self):
        reg = make_registry()
        for name in ["b", "C", "a"]:
            reg.register(name)(PlainWidget)
        assert reg.names() == sorted(["b", "C", "a"])

    def test_container_protocol(self, registry):
        assert "option" in registry
        assert "nope" not in registry
        assert 3 not in registry
        assert len(registry) == 2
        assert list(registry) == ["option", "plain"]

    @pytest.mark.parametrize(
        "method", ["component_class", "config_class", "to_config", "create"]
    )
    def test_unknown_name(self, registry, method):
        with pytest.raises(DataValidationError) as excinfo:
            getattr(registry, method)("nope")
        assert str(excinfo.value) == "Unknown test widget 'nope'. Valid: option, plain"

    def test_configs_is_live_copy(self, registry):
        configs = registry.configs
        assert configs == {
            "option": OptionConfig,
            "plain": registry.config_class("plain"),
        }
        configs.pop("option")
        assert "option" in registry.configs

        registry.register("late")(PlainWidget)
        assert "late" in registry.configs
        assert "late" not in configs
        assert "late" in registry.names()


class TestResolve:
    def test_name_gives_default_config(self, registry):
        cfg = registry.to_config("option")
        assert cfg == OptionConfig()

    def test_right_config_is_returned(self, registry):
        cfg = OptionConfig(size=5)
        assert registry.to_config(cfg) is cfg

    def test_wrong_config_class(self, registry):
        class Impostor(MethodConfig):
            method: Literal["option"] = "option"

        with pytest.raises(DataValidationError, match="Expected OptionConfig"):
            registry.to_config(Impostor())

    def test_config_with_unknown_name(self, registry):
        class Stranger(MethodConfig):
            method: Literal["nope"] = "nope"

        with pytest.raises(DataValidationError, match="Unknown test widget 'nope'"):
            registry.to_config(Stranger())

    def test_other_type(self, registry):
        with pytest.raises(TypeError, match="name or a MethodConfig"):
            registry.to_config({"method": "option"})  # type: ignore[arg-type]


class TestBuild:
    def test_from_name(self, registry):
        widget = registry.create("option")
        assert isinstance(widget, OptionWidget)
        assert (widget.size, widget.label, widget.inner) == (3, "a", None)

    def test_from_config_passes_options(self, registry):
        widget = registry.create(OptionConfig(size=11, label="z"))
        assert isinstance(widget, OptionWidget)
        assert (widget.size, widget.label) == (11, "z")

    def test_nested_config_is_passed_intact(self, registry):
        inner = Inner(depth=4)
        widget = registry.create(OptionConfig(inner=inner))
        assert isinstance(widget, OptionWidget)
        assert isinstance(widget.inner, Inner)
        assert widget.inner.depth == 4

    def test_component_without_options(self, registry):
        assert isinstance(registry.create("plain"), PlainWidget)

    def test_wrong_config(self, registry):
        class Impostor(MethodConfig):
            method: Literal["option"] = "option"

        with pytest.raises(DataValidationError):
            registry.create(Impostor())


class TestResolveDefault:
    """``resolve`` and ``build`` with the default of a component type."""

    def test_default_name_gives_default_instance(self, registry):
        default = OptionConfig(size=9)
        assert registry.to_config("option", default=default) is default
        assert registry.create("option", default=default).size == 9

    def test_other_name_gives_class_defaults(self, registry):
        default = OptionConfig(size=9)
        resolved = registry.to_config("plain", default=default)
        assert resolved == registry.config_class("plain")()

    def test_config_instance_wins(self, registry):
        cfg = OptionConfig(size=5)
        assert registry.to_config(cfg, default=OptionConfig(size=9)) is cfg

    def test_unknown_name_with_default(self, registry):
        with pytest.raises(DataValidationError, match="Valid: option, plain"):
            registry.to_config("nope", default=OptionConfig(size=9))

    def test_mapping_is_not_accepted(self, registry):
        with pytest.raises(TypeError, match="name or a MethodConfig"):
            registry.to_config({"method": "option"}, default=OptionConfig())  # type: ignore[arg-type]

    def test_stale_default_is_ignored(self, registry, caplog):
        """A default of a replaced config model does not apply."""
        default = OptionConfig(size=9)

        class NewOptionConfig(MethodConfig):
            method: Literal["option"] = "option"
            size: int = 3

        with caplog.at_level(logging.WARNING, logger="osipy.common.registry"):
            registry.register("option", config=NewOptionConfig)(OptionWidget)
        assert registry.to_config("option", default=default) == NewOptionConfig()


def make_holders(registry: Registry[Widget]) -> tuple[type[BaseModel], type[BaseModel]]:
    """Return a model without a field default and a model with one."""
    default = OptionConfig(size=9)

    class Plain(BaseModel):
        widget: MethodConfig = registry.choice()

    class WithDefault(BaseModel):
        widget: MethodConfig = registry.choice(default=default)

    return Plain, WithDefault


class TestChoice:
    def test_config_instance(self, registry):
        plain, _ = make_holders(registry)
        cfg = OptionConfig(size=6)
        holder = plain(widget=cfg)
        assert holder.widget is cfg
        assert registry.create(holder.widget).size == 6

    def test_generated_config_instance(self, registry):
        plain, _ = make_holders(registry)
        holder = plain(widget=registry.to_config("plain"))
        assert isinstance(registry.create(holder.widget), PlainWidget)

    def test_name(self, registry):
        plain, with_default = make_holders(registry)
        assert plain(widget="option").widget == OptionConfig()
        assert plain.model_validate({"widget": "plain"}).widget.method == "plain"
        # The name of the default gives the default instance.
        assert with_default(widget="option").widget == OptionConfig(size=9)
        assert with_default(widget="plain").widget.method == "plain"

    def test_mapping(self, registry):
        plain, _ = make_holders(registry)
        option = plain.model_validate({"widget": {"method": "option", "size": 6}})
        assert option.widget == OptionConfig(size=6)
        other = plain.model_validate({"widget": {"method": "plain"}})
        assert isinstance(registry.create(other.widget), PlainWidget)

    def test_partial_mapping_is_completed_from_default(self, registry):
        plain, with_default = make_holders(registry)
        data = {"widget": {"method": "option", "label": "z"}}
        completed = with_default.model_validate(data).widget
        assert completed == OptionConfig(size=9, label="z")
        assert plain.model_validate(data).widget == OptionConfig(size=3, label="z")

    def test_explicit_value_wins_over_default(self, registry):
        _, with_default = make_holders(registry)
        holder = with_default.model_validate(
            {"widget": {"method": "option", "size": 1}}
        )
        assert holder.widget == OptionConfig(size=1)

    def test_mapping_of_other_method_ignores_default(self, registry):
        _, with_default = make_holders(registry)
        holder = with_default.model_validate({"widget": {"method": "plain"}})
        assert type(holder.widget) is registry.config_class("plain")

    def test_mapping_without_discriminator_uses_default(self, registry):
        _, with_default = make_holders(registry)
        assert with_default.model_validate({"widget": {}}).widget == OptionConfig(
            size=9
        )
        holder = with_default.model_validate({"widget": {"label": "z"}})
        assert holder.widget == OptionConfig(size=9, label="z")

    def test_mapping_without_discriminator_needs_default(self, registry):
        plain, _ = make_holders(registry)
        with pytest.raises(ValidationError) as excinfo:
            plain.model_validate({"widget": {"size": 6}})
        message = str(excinfo.value)
        assert "needs the 'method' key" in message
        assert "Valid: option, plain" in message

    @pytest.mark.parametrize("value", ["nope", {"method": "nope"}, {"method": 3}])
    def test_unknown_name(self, registry, value):
        for holder in make_holders(registry):
            with pytest.raises(ValidationError) as excinfo:
                holder.model_validate({"widget": value})
            assert "Unknown test widget" in str(excinfo.value)
            assert "Valid: option, plain" in str(excinfo.value)
            assert excinfo.value.errors()[0]["loc"] == ("widget",)

    def test_wrong_config_class(self, registry):
        class Impostor(MethodConfig):
            method: Literal["option"] = "option"

        plain, _ = make_holders(registry)
        with pytest.raises(ValidationError, match="Expected OptionConfig"):
            plain(widget=Impostor())

    @pytest.mark.parametrize("value", [3, None, ["option"]])
    def test_other_type(self, registry, value):
        plain, _ = make_holders(registry)
        with pytest.raises(ValidationError, match="name or a MethodConfig"):
            plain.model_validate({"widget": value})

    def test_rejects_cross_method_keys(self, registry):
        for holder in make_holders(registry):
            with pytest.raises(ValidationError) as excinfo:
                holder.model_validate({"widget": {"method": "plain", "size": 6}})
            error = excinfo.value.errors()[0]
            assert error["type"] == "extra_forbidden"
            assert error["loc"] == ("widget", "size")

    @pytest.mark.parametrize(
        "value", [{"method": "option", "colour": 1}, {"colour": 1}]
    )
    def test_rejects_unknown_keys(self, registry, value):
        _, with_default = make_holders(registry)
        with pytest.raises(ValidationError) as excinfo:
            with_default.model_validate({"widget": value})
        assert excinfo.value.errors()[0]["type"] == "extra_forbidden"

    def test_field_error_has_full_location(self, registry):
        plain, _ = make_holders(registry)
        with pytest.raises(ValidationError) as excinfo:
            plain.model_validate({"widget": {"method": "option", "size": "big"}})
        assert excinfo.value.errors()[0]["loc"] == ("widget", "size")

    def test_follows_later_registration(self, registry):
        plain, _ = make_holders(registry)
        with pytest.raises(ValidationError):
            plain.model_validate({"widget": {"method": "late"}})

        registry.register("late")(PlainWidget)

        late = plain.model_validate({"widget": {"method": "late"}})
        assert late.widget.method == "late"
        assert plain(widget="late").widget == late.widget

    def test_empty_registry(self):
        reg = make_registry()

        class Holder(BaseModel):
            widget: MethodConfig = reg.choice()

        with pytest.raises(ValidationError, match="Unknown test widget 'option'"):
            Holder(widget="option")

    def test_default_must_be_registered(self, registry):
        with pytest.raises(DataValidationError, match="Unknown test widget 'nope'"):
            registry.choice(default="nope")

    def test_default_by_name(self, registry):
        class Holder(BaseModel):
            widget: MethodConfig = registry.choice(default="option")

        holder = Holder.model_validate({"widget": {"size": 2}})
        assert holder.widget == OptionConfig(size=2)


class TestChoiceSerialization:
    """A model with a top-level and a nested selection."""

    @staticmethod
    def _models() -> tuple[type[BaseModel], Registry[Widget]]:
        inner = make_registry("inner")
        inner.register("plain")(PlainWidget)
        inner.register("option", config=OptionConfig)(OptionWidget)
        inner_default = OptionConfig(size=9)

        class OuterWidget(Widget):
            def __init__(
                self, gain: float = 1.0, part: MethodConfig = inner_default
            ) -> None:
                self.gain = gain
                self.part = part

        class OuterConfig(MethodConfig):
            method: Literal["outer"] = "outer"
            gain: float = 1.0
            part: MethodConfig = inner.choice(default=inner_default)

        outer = make_registry("outer")
        outer.register("outer", config=OuterConfig)(OuterWidget)
        outer.register("plain")(PlainWidget)

        class Pipeline(BaseModel):
            model_config = {"extra": "forbid"}

            step: MethodConfig = outer.choice(default="outer")

        return Pipeline, outer

    @pytest.mark.parametrize("mode", ["python", "json"])
    def test_round_trip(self, mode):
        pipeline, _ = self._models()
        original = pipeline.model_validate(
            {"step": {"method": "outer", "gain": 2.0, "part": {"label": "z"}}}
        )
        dumped = original.model_dump(mode=mode)
        assert dumped == {
            "step": {
                "method": "outer",
                "gain": 2.0,
                "part": {"method": "option", "size": 9, "label": "z", "inner": None},
            }
        }
        again = pipeline.model_validate(dumped)
        assert again == original
        assert type(again.step) is type(original.step)
        assert type(again.step.part) is OptionConfig

    def test_json_text_round_trip(self):
        pipeline, _ = self._models()
        original = pipeline.model_validate({"step": {"part": "plain"}})
        again = pipeline.model_validate_json(original.model_dump_json())
        assert again == original
        assert again.step.part.method == "plain"

    def test_default_round_trip(self):
        pipeline, _ = self._models()
        original = pipeline()
        assert original.model_dump()["step"]["part"]["size"] == 9
        assert pipeline.model_validate(original.model_dump()) == original

    def test_nested_default_is_built(self):
        pipeline, outer = self._models()
        widget = outer.create(pipeline().step)
        assert widget.part == OptionConfig(size=9)  # type: ignore[attr-defined]

    def test_frozen(self):
        pipeline, _ = self._models()
        holder = pipeline()
        with pytest.raises(ValidationError, match="frozen"):
            holder.step.gain = 3.0
        with pytest.raises(ValidationError, match="frozen"):
            holder.step.part = OptionConfig()
        with pytest.raises(ValidationError, match="frozen"):
            holder.step.part.size = 1

    def test_model_copy(self):
        pipeline, _ = self._models()
        holder = pipeline()
        copy = holder.step.model_copy(update={"part": OptionConfig(size=1)})
        assert copy.part.size == 1
        assert holder.step.part.size == 9
        assert copy != holder.step
        assert holder.step.model_copy() == holder.step

    def test_equality(self):
        pipeline, _ = self._models()
        first = pipeline.model_validate({"step": {"part": {"size": 9}}})
        assert first == pipeline()
        assert first != pipeline.model_validate({"step": {"part": {"size": 8}}})
        assert first != pipeline.model_validate({"step": "plain"})


class TestRegistryChoiceOf:
    def test_field_info(self, registry):
        plain, with_default = make_holders(registry)
        field_choice = registry_choice_of(plain.model_fields["widget"])
        assert isinstance(field_choice, RegistryChoice)
        assert field_choice.registry is registry
        assert field_choice.default is None
        with_default_choice = registry_choice_of(with_default.model_fields["widget"])
        assert with_default_choice is not None
        assert with_default_choice.default == OptionConfig(size=9)

    def test_names_are_live(self, registry):
        plain, _ = make_holders(registry)
        field_choice = registry_choice_of(plain.model_fields["widget"])
        assert field_choice is not None
        assert field_choice.registry.names() == ["option", "plain"]
        registry.register("late")(PlainWidget)
        assert field_choice.registry.names() == ["late", "option", "plain"]
        assert set(field_choice.registry.configs) == {"option", "late", "plain"}

    def test_other_fields(self, registry):
        class Holder(BaseModel):
            size: int = 3
            config: OptionConfig = OptionConfig()

        assert registry_choice_of(Holder.model_fields["size"]) is None
        assert registry_choice_of(Holder.model_fields["config"]) is None
        assert registry_choice_of(int) is None
        assert registry_choice_of(None) is None

    def test_validate(self, registry):
        field_choice = registry_choice_of(registry.choice(default=OptionConfig(size=9)))
        assert field_choice is not None
        assert field_choice.validate("option") == OptionConfig(size=9)
        assert field_choice.validate({"label": "z"}) == OptionConfig(size=9, label="z")
        with pytest.raises(ValueError, match="Valid: option, plain"):
            field_choice.validate("nope")

    def test_default_for(self, registry):
        default = OptionConfig(size=5)
        field_choice = registry_choice_of(registry.choice(default=default))
        assert field_choice is not None
        assert field_choice.default_for("option") is default
        assert field_choice.default_for("plain") is None
        assert field_choice.default_for("nope") is None
        assert field_choice.default_for(3) is None
        no_default = registry_choice_of(registry.choice())
        assert no_default is not None
        assert no_default.default_for("option") is None

    def test_required_option_of_late_component(self, registry):
        # A component registered after the field was made, whose config has
        # a required option, is selectable with a mapping that gives it.
        class RequiredConfig(MethodConfig):
            method: Literal["required"] = "required"
            size: int

        class Holder(BaseModel):
            widget: MethodConfig = registry.choice(default=OptionConfig(size=5))

        registry.register("required", config=RequiredConfig)(RequiredWidget)
        held = Holder(widget={"method": "required", "size": 4})
        assert held.widget == RequiredConfig(size=4)
        field_choice = registry_choice_of(Holder.model_fields["widget"])
        assert field_choice is not None
        assert field_choice.default_for("required") is None
        assert registry.component_class("required") is RequiredWidget

    def test_repr(self, registry):
        field_choice = registry_choice_of(registry.choice())
        assert repr(field_choice) == "RegistryChoice('test widget', default=None)"

    def test_exported_from_common(self):
        from osipy.common import RegistryChoice as ExportedField
        from osipy.common import registry_choice_of as exported_registry_of

        assert ExportedField is RegistryChoice
        assert exported_registry_of is registry_choice_of


class TestConfigIsImmutable:
    """A ``MethodConfig`` instance is frozen."""

    def test_model_copy_gives_a_new_instance(self) -> None:
        config = OptionConfig()
        field = next(name for name in OptionConfig.model_fields if name != "method")
        copy = config.model_copy(update={field: getattr(config, field)})
        assert copy is not config
        assert copy == config

    def test_builtin_configs_are_frozen(self) -> None:
        from osipy.asl import MultiPLDConfig
        from osipy.common.fitting import LMFitterConfig

        fitter = LMFitterConfig()
        with pytest.raises(ValidationError, match="frozen"):
            fitter.max_iterations = 1
        multi = MultiPLDConfig()
        with pytest.raises(ValidationError, match="frozen"):
            multi.fitter = LMFitterConfig(max_iterations=1)
        with pytest.raises(ValidationError, match="frozen"):
            multi.fitter.max_iterations = 1

    def test_default_fitter_config_is_not_shared_state(self) -> None:
        """Two methods with the default fitter keep the default options."""
        from osipy.asl.quantification import MultiPLDQuantification
        from osipy.common.fitting import LMFitterConfig

        first = MultiPLDQuantification()
        second = MultiPLDQuantification()
        assert first.fitter == LMFitterConfig()
        assert second.fitter == LMFitterConfig()


class TestSelectionHelpers:
    """``component_class``, ``option_values`` and the default of ``choice``."""

    def test_component_class(self, registry) -> None:
        assert registry.component_class("plain") is PlainWidget
        assert registry.component_class(OptionConfig()) is OptionWidget
        with pytest.raises(DataValidationError, match="Unknown test widget"):
            registry.component_class("missing")

    def test_option_values_leave_out_the_method_field(self) -> None:
        from osipy.common.config import option_values

        inner = Inner(depth=2)
        options = option_values(OptionConfig(size=5, inner=inner))
        assert options == {"size": 5, "label": "a", "inner": inner}
        assert options["inner"] is inner

    def test_choice_takes_field_arguments(self, registry) -> None:
        default = OptionConfig(size=5)

        class Settings(BaseModel):
            widget: MethodConfig = registry.choice(
                default=default, description="a widget"
            )

        assert Settings().widget == default
        assert Settings.model_fields["widget"].description == "a widget"
        assert Settings(widget="plain").widget.method == "plain"
        assert Settings(widget={"label": "b"}).widget == OptionConfig(size=5, label="b")

    def test_choice_default_is_live(self) -> None:
        """A component that replaces the default gives the default of the field."""
        reg = make_registry("live default")
        reg.register("option", config=OptionConfig)(OptionWidget)

        class Settings(BaseModel):
            widget: MethodConfig = reg.choice(default="option")

        assert isinstance(Settings().widget, OptionConfig)
        reg.register("option")(PlainWidget)
        replaced = Settings().widget
        assert not isinstance(replaced, OptionConfig)
        assert replaced.method == "option"

    def test_choice_without_a_default_is_required(self, registry) -> None:
        class Settings(BaseModel):
            widget: MethodConfig = registry.choice()

        with pytest.raises(ValidationError, match="Field required"):
            Settings()
