"""A value of the wrong type in a Python spec is refused, whichever field holds it."""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest
import rlmesh.adapters as adapt

GRIPS = adapt.Action(adapt.Actuator(adapt.ACTION_GRIPPER, dim=1))


def _env(leaf: Any) -> dict[str, Any]:
    return adapt.EnvTags(observation={"k": leaf}, action=GRIPS).to_dict()


def _model(leaf: Any) -> dict[str, Any]:
    return adapt.ModelSpec(input={"k": leaf}, output=GRIPS).to_dict()


def _turned(turn: Any) -> dict[str, Any]:
    return _model(adapt.State(adapt.EEF_ROT, encoding="rot6d", post_rotate=turn))


def _acts(action: Any) -> dict[str, Any]:
    return adapt.ModelSpec(input={}, output=action).to_dict()


# What each class needs beside the field under test, and the way it is written.
SPECS: dict[type, tuple[dict[str, Any], Callable[[Any], dict[str, Any]]]] = {
    adapt.ImageTag: ({"role": adapt.IMAGE_PRIMARY}, _env),
    adapt.StateTag: ({"role": adapt.EEF_POS}, _env),
    adapt.TextTag: ({"role": adapt.INSTRUCTION}, _env),
    adapt.Field: (
        {"role": adapt.EEF_POS, "dim": 3},
        lambda field: _env(adapt.Split(field)),
    ),
    adapt.Image: ({"role": adapt.IMAGE_PRIMARY, "optional": True}, _model),
    adapt.State: ({"role": adapt.EEF_POS, "optional": True}, _model),
    adapt.Constant: ({"dim": 1}, lambda part: _model(adapt.Concat("x/s", part))),
    adapt.Text: ({"role": adapt.INSTRUCTION}, _model),
    adapt.Rotation: ({"encoding": "axis_angle", "value": (0.0, 0.0, 1.0)}, _turned),
    adapt.Actuator: (
        {"role": "action/x", "dim": 1, "range": (0.0, 1.0)},
        lambda actuator: _acts(adapt.Action(actuator)),
    ),
    adapt.Timing: (
        {},
        lambda timing: adapt.ModelSpec(input={}, output=GRIPS, timing=timing).to_dict(),
    ),
}
# These take their parts by position, and are tested through them.
MADE_OF_OTHERS = {
    adapt.Action,
    adapt.Concat,
    adapt.Custom,
    adapt.CustomEncoding,
    adapt.EnvTags,
    adapt.ModelSpec,
    adapt.Split,
}


def _fields(*types: str) -> Iterator[Any]:
    for spec in SPECS:
        for field in dataclasses.fields(spec):
            if set(re.findall(r"\w+", str(field.type))) & set(types) and field.init:
                yield pytest.param(spec, field.name, id=f"{spec.__name__}.{field.name}")


def _write(spec: type, name: str, value: Any) -> dict[str, Any]:
    beside, write = SPECS[spec]
    return write(spec(**{**beside, name: value}))


def test_every_spec_class_is_held_to_its_types() -> None:
    specs = {
        item
        for item in map(adapt.__dict__.get, adapt.__all__)
        if isinstance(item, type)
        and dataclasses.is_dataclass(item)
        and item.__module__.startswith("rlmesh.adapters.specs")
    }
    assert specs - MADE_OF_OTHERS - {adapt.ObservationRoles} == set(SPECS)


@pytest.mark.parametrize("value", ["false", "true", "", 0, 1, 2.0, None, (True,), {}])
@pytest.mark.parametrize(("spec", "name"), _fields("bool"))
def test_a_flag_is_true_or_false(spec: type, name: str, value: Any) -> None:
    with pytest.raises(ValueError, match=name) as refused:
        _write(spec, name, value)
    assert re.search("expected a boolean|must be a bool", str(refused.value))


@pytest.mark.parametrize(
    ("spec", "name"), [f for f in _fields("bool") if f.values[1] != "normalize"]
)
def test_a_flag_may_be_numpy_s(spec: type, name: str) -> None:
    for value in (True, False):
        given, meant = np.bool_(value), _write(spec, name, value)
        assert _write(spec, name, given) == meant


@pytest.mark.parametrize("value", ["nope", {"a": 1}, object()])
@pytest.mark.parametrize(("spec", "name"), _fields("int", "float"))
def test_a_number_is_a_number(spec: type, name: str, value: Any) -> None:
    with pytest.raises((ValueError, TypeError)):
        _write(spec, name, value)


@pytest.mark.parametrize("value", [None, 3, b"hwc", {}, ("a", "b", "c")])
@pytest.mark.parametrize(
    ("spec", "name"),
    [
        (adapt.ImageTag, "layout"),
        (adapt.Image, "layout"),
        (adapt.Image, "dtype"),
        (adapt.Image, "resample"),
        (adapt.Image, "crop_mode"),
        (adapt.State, "dtype"),
        (adapt.State, "container"),
        (adapt.Text, "container"),
    ],
)
def test_a_word_is_a_word_and_none_is_no_default(
    spec: type, name: str, value: Any
) -> None:
    with pytest.raises((ValueError, TypeError)):
        _write(spec, name, value)


@pytest.mark.parametrize(
    ("spec", "name", "value", "refusal"),
    [
        (
            adapt.ImageTag,
            "upside_down",
            "false",
            'observation.k.upside_down: invalid type: string "false", expected a boolean',
        ),
        (
            adapt.Actuator,
            "invert",
            "false",
            'output.components[0].invert: invalid type: string "false", expected a boolean',
        ),
        (
            adapt.Image,
            "height",
            "3",
            'input.k.height: invalid type: string "3", expected a non-negative integer',
        ),
        (
            adapt.Image,
            "layout",
            None,
            "input.k.layout: invalid type: null, expected string or map",
        ),
    ],
)
def test_a_wrong_type_is_named_where_it_is(
    spec: type, name: str, value: Any, refusal: str
) -> None:
    with pytest.raises(ValueError, match=re.escape(refusal)):
        _write(spec, name, value)


def test_a_tag_of_an_author_s_own_class_is_written_as_what_it_extends() -> None:
    class Wrist(adapt.ImageTag):
        pass

    assert _env(Wrist(adapt.IMAGE_WRIST)) == _env(adapt.ImageTag(adapt.IMAGE_WRIST))
