from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import cast

import gymnasium as gym
import pytest
import rlmesh
from rlmesh import Param, ParamSpec, Vector
from rlmesh._bootstrap.loaders import construct_authored_env, load_env_from_spec
from rlmesh.params import (
    PARAM_METADATA_KEY,
    MissingParamError,
    ParamError,
    UnknownParamError,
)
from rlmesh.params._resolve import describe, resolve, to_metadata


def _make(
    *, suite: str, task_id: int = 0, cam_width: int = 256, **kwargs: object
) -> None:
    """A stand-in target with one required, two optional, and a **kwargs tail."""


def _spec(extra: str = "forbid") -> ParamSpec:
    return ParamSpec(
        Param("suite", str, choices=("a", "b"), group="task"),
        Param("task_id", "int"),
        Param("cam_width", "int"),
        extra=extra,  # type: ignore[arg-type]
    )


def _task_target(*, task: str = "reach") -> None: ...


@pytest.mark.parametrize(
    ("spec", "target", "supplied", "expected"),
    [
        pytest.param(_spec(), _make, {"suite": "a"}, {"suite": "a"}, id="supplied"),
        pytest.param(
            ParamSpec(Param("task")), _task_target, {}, {}, id="optional-defers"
        ),
    ],
)
def test_resolve_keeps_supplied_and_defers_defaults_to_signature(
    spec: ParamSpec,
    target: Callable[..., object],
    supplied: dict[str, object],
    expected: object,
) -> None:
    assert resolve(spec, target, supplied) == expected


def test_resolve_coerces_integral_float_to_int() -> None:
    assert resolve(_spec(), _make, {"suite": "a", "task_id": 3.0})["task_id"] == 3


def _lr_target(*, lr: float = 0.1) -> None: ...


def _level_target(*, level: object = 0) -> None: ...


@pytest.mark.parametrize(
    ("spec", "target", "supplied", "match"),
    [
        pytest.param(
            _spec(),
            _make,
            {"suite": "a", "task_id": True},
            "expected int, got bool",
            id="bool-for-int",
        ),
        pytest.param(
            ParamSpec(Param("lr", "float")),
            _lr_target,
            {"lr": float("nan")},
            "finite float",
            id="nan-float",
        ),
        pytest.param(
            ParamSpec(Param("lr", "float")),
            _lr_target,
            {"lr": float("inf")},
            "finite float",
            id="inf-float",
        ),
        pytest.param(
            ParamSpec(Param("level", "enum", choices=(0, 1, 2))),
            _level_target,
            {"level": True},
            "choices",
            id="bool-for-int-enum-choice",
        ),
    ],
)
def test_resolve_rejects_an_invalid_scalar(
    spec: ParamSpec,
    target: Callable[..., object],
    supplied: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(ParamError, match=match):
        resolve(spec, target, supplied)


def test_resolve_missing_required_raises_before_construction() -> None:
    with pytest.raises(MissingParamError, match="suite"):
        resolve(_spec(), _make, {})


def test_resolve_choices_are_enforced() -> None:
    with pytest.raises(ParamError, match="not in choices"):
        resolve(_spec(), _make, {"suite": "z"})


def test_resolve_unknown_key_forbidden_by_default() -> None:
    with pytest.raises(UnknownParamError, match="robtos"):
        resolve(_spec(), _make, {"suite": "a", "robtos": 1})


def test_resolve_passthrough_forwards_rest_through_kwargs() -> None:
    out = resolve(_spec("passthrough"), _make, {"suite": "a", "horizon": 500})
    assert out["horizon"] == 500


def test_resolve_passthrough_without_kwargs_target_raises() -> None:
    def no_tail(*, suite: str) -> None: ...

    with pytest.raises(UnknownParamError, match=r"no .*kwargs"):
        resolve(
            ParamSpec(Param("suite", str), extra="passthrough"),
            no_tail,
            {"suite": "a", "extra": 1},
        )


class _Keyed(rlmesh.Model):
    def load(self, checkpoint: object) -> None:
        raise AssertionError("an invalid config reached load")

    def predict(self, observation: object) -> object:
        return 0


def test_model_from_config_names_the_missing_key_and_the_unforwardable_ones() -> None:
    with pytest.raises(MissingParamError) as missing:
        _Keyed.from_config()
    assert str(missing.value) == "missing required parameter: 'checkpoint'"
    with pytest.raises(UnknownParamError) as unknown:
        _Keyed.from_config(checkpoint=1, scripted=2)
    assert str(unknown.value) == (
        "extra='passthrough' but _Keyed.load has no **kwargs to forward: scripted"
    )


def test_resolve_derived_signature_arg_is_type_checked() -> None:
    def target(*, gain: int = 1) -> None: ...

    assert resolve(ParamSpec(), target, {"gain": 5}) == {"gain": 5}
    with pytest.raises(ParamError, match="gain"):
        resolve(ParamSpec(), target, {"gain": "nope"})


def test_resolve_none_spec_is_blind_passthrough() -> None:
    assert resolve(None, _make, {"anything": 1, "suite": "x"}) == {
        "anything": 1,
        "suite": "x",
    }


def test_resolve_warns_on_misnamed_param_without_a_value() -> None:
    def target(*, suite: str) -> None: ...

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(MissingParamError, match="typo"):
            resolve(ParamSpec(Param("typo", str)), target, {"suite": "a"})
    assert any("typo" in str(w.message) for w in caught)


def test_resolve_rejects_supplied_value_for_unreachable_param() -> None:
    def target(*, suite: str) -> None: ...

    with pytest.raises(ParamError, match=r"typo.*accepted keyword args: suite"):
        resolve(ParamSpec(Param("typo", str)), target, {"suite": "a", "typo": "x"})


def test_describe_separates_declared_from_signature_tier() -> None:
    def target(*, suite: str, gain: int = 1) -> None: ...

    schema = describe(ParamSpec(Param("suite", str, choices=("a",))), target)
    assert schema["param_spec"] == {
        "params": [
            {"name": "suite", "type": "str", "required": True, "choices": ["a"]}
        ],
        "extra": "forbid",
    }
    assert schema["signature_tier"] == [
        {"name": "gain", "type": "int", "default": 1, "required": False}
    ]


def test_describe_fills_declared_default_from_signature() -> None:
    def target(*, robot: str = "panda") -> None: ...

    schema = describe(
        ParamSpec(Param("robot", str, choices=("panda", "sawyer"))), target
    )
    assert schema["param_spec"] == {
        "params": [
            {
                "name": "robot",
                "type": "str",
                "required": False,
                "default": "panda",
                "choices": ["panda", "sawyer"],
            }
        ],
        "extra": "forbid",
    }


def test_to_metadata_marks_passthrough_tail_unvalidated() -> None:
    resolved = resolve(_spec("passthrough"), _make, {"suite": "a", "horizon": 5})
    meta = cast(
        "dict[str, dict[str, object]]",
        to_metadata(_spec("passthrough"), _make, resolved)[PARAM_METADATA_KEY],
    )
    assert meta["binding"]["horizon"] == 5
    assert meta["validated"]["suite"] is True
    assert meta["validated"]["horizon"] is False


class _Env(rlmesh.EnvFactory):
    tags = None
    params = ParamSpec(
        Param("suite", str, choices=("a", "b")),
        Param("task_id", "int"),
        extra="forbid",
    )

    def make(self, *, suite: str, task_id: int = 0) -> object:
        env = _StubEnv()
        env.suite = suite
        env.task_id = task_id
        return env


class _StubEnv:
    suite: str
    task_id: int


def test_construct_authored_env_validates_and_publishes_binding() -> None:
    env = construct_authored_env(_Env, suite="a", task_id=2)
    assert (env.suite, env.task_id) == ("a", 2)
    binding = env.metadata[PARAM_METADATA_KEY]["binding"]
    assert binding == {"suite": "a", "task_id": 2}


def test_construct_authored_env_rejects_bad_binding_before_make() -> None:
    with pytest.raises(UnknownParamError):
        construct_authored_env(_Env, suite="a", typo=1)


def test_load_env_from_spec_factory_kind_builds_a_binding() -> None:
    spec = {
        "kind": "factory",
        "entrypoint": f"{__name__}:_Env",
        "kwargs": {"suite": "b", "task_id": 1},
    }
    env = cast("_StubEnv", load_env_from_spec(spec))
    assert (env.suite, env.task_id) == ("b", 1)


def test_to_metadata_preserves_structured_binding() -> None:
    spec = ParamSpec(Param("cfg", "enum"))

    def target(*, cfg: object = None) -> None: ...

    resolved = {"cfg": {"reward_scale": 2.0}}
    meta = cast(
        "dict[str, dict[str, object]]",
        to_metadata(spec, target, resolved)[PARAM_METADATA_KEY],
    )
    assert meta["binding"]["cfg"] == {"reward_scale": 2.0}


def test_construct_authored_env_makes_lanes_or_a_gym_vector_env() -> None:
    class _GymEnv(gym.Env):
        observation_space = gym.spaces.Box(low=0.0, high=1.0, shape=(2,))
        action_space = gym.spaces.Discrete(2)

        def reset(self, *, seed: object = None, options: object = None) -> object:
            return self.observation_space.sample(), {}

        def step(self, action: object) -> object:
            return self.observation_space.sample(), 0.0, False, False, {}

    class _GymFactory(rlmesh.EnvFactory):
        tags = None
        params = None

        def make(self) -> object:
            return _GymEnv()

    lanes = construct_authored_env(_GymFactory, num_envs=3)
    assert isinstance(lanes, list)
    assert len(lanes) == 3
    assert all(isinstance(lane, _GymEnv) for lane in lanes)

    vec = construct_authored_env(_GymFactory, num_envs=3, vectorization_mode="sync")
    assert getattr(vec, "num_envs", None) == 3
    assert hasattr(vec, "single_observation_space")


def _vec_target(
    *,
    cam_pos: object = (0.0, 0.0, 0.0),
    cam_quat: object = (1.0, 0.0, 0.0, 0.0),
) -> None: ...


def test_vector_accepts_tuple_and_coerces_ints_to_float() -> None:
    spec = ParamSpec(Param("cam_pos", type=Vector(3)))
    coerced = cast(
        "tuple[float, ...]",
        resolve(spec, _vec_target, {"cam_pos": (1, 2, 3)})["cam_pos"],
    )
    assert coerced == (1.0, 2.0, 3.0)
    assert all(isinstance(x, float) for x in coerced)


def test_vector_canonicalizes_json_list_to_tuple() -> None:
    spec = ParamSpec(Param("cam_quat", type=Vector(4)))
    out = resolve(spec, _vec_target, {"cam_quat": [1.0, 0.0, 0.0, 0.0]})
    assert out["cam_quat"] == (1.0, 0.0, 0.0, 0.0)
    assert isinstance(out["cam_quat"], tuple)


@pytest.mark.parametrize(
    ("value", "match"),
    [
        pytest.param((1.0, 2.0), "3-vector", id="wrong-length"),
        pytest.param(1.0, "3-vector", id="non-sequence"),
        pytest.param((1.0, float("nan"), 0.0), "not finite", id="non-finite-element"),
        pytest.param((True, 0.0, 0.0), "not a number", id="bool-element"),
    ],
)
def test_vector_rejects_an_invalid_value(value: object, match: str) -> None:
    spec = ParamSpec(Param("cam_pos", type=Vector(3)))
    with pytest.raises(ParamError, match=match):
        resolve(spec, _vec_target, {"cam_pos": value})


def test_vector_unit_accepts_unit_norm_and_rejects_otherwise() -> None:
    spec = ParamSpec(Param("cam_quat", type=Vector(4, unit=True)))
    assert resolve(spec, _vec_target, {"cam_quat": (1.0, 0.0, 0.0, 0.0)})[
        "cam_quat"
    ] == (
        1.0,
        0.0,
        0.0,
        0.0,
    )
    with pytest.raises(ParamError, match="unit-norm"):
        resolve(spec, _vec_target, {"cam_quat": (1.0, 1.0, 0.0, 0.0)})


def test_vector_choices_sweep_over_whole_vectors() -> None:
    presets = ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0))
    spec = ParamSpec(Param("cam_quat", type=Vector(4), choices=presets))
    assert resolve(spec, _vec_target, {"cam_quat": [0.0, 1.0, 0.0, 0.0]})[
        "cam_quat"
    ] == (
        0.0,
        1.0,
        0.0,
        0.0,
    )
    with pytest.raises(ParamError, match="not in choices"):
        resolve(spec, _vec_target, {"cam_quat": (0.0, 0.0, 1.0, 0.0)})


def test_vector_choices_authored_as_lists_match() -> None:
    presets = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    spec = ParamSpec(Param("cam_pos", type=Vector(3), choices=presets))
    out = resolve(spec, _vec_target, {"cam_pos": (0.0, 1.0, 0.0)})
    assert out["cam_pos"] == (0.0, 1.0, 0.0)


def test_param_spec_rejects_duplicate_names() -> None:
    with pytest.raises(ValueError, match="'suite' more than once"):
        ParamSpec(Param("suite", str), Param("suite", "enum", choices=("a",)))


def test_describe_emits_vector_dim_and_unit() -> None:
    spec = ParamSpec(Param("cam_quat", type=Vector(4, unit=True)))
    assert describe(spec, _vec_target)["param_spec"] == {
        "params": [
            {
                "name": "cam_quat",
                "type": "vec4",
                "required": False,
                "dim": 4,
                "unit": True,
                "default": [1.0, 0.0, 0.0, 0.0],
            }
        ],
        "extra": "forbid",
    }
