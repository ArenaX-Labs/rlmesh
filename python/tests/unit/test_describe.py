from __future__ import annotations

from typing import Any, ClassVar, cast

import numpy  # noqa: F401
import pytest
import rlmesh
from rlmesh._describe import _catalog, _gather, _variations


def test_variations_treats_bare_str_axis_as_one_value() -> None:
    assert _variations({"task": "pick-place"}) == {"task": ["pick-place"]}
    assert _variations({"task": ["a", "b"]}) == {"task": ["a", "b"]}


def _noop(**_kwargs: object) -> None: ...


def test_catalog_variant_nested_shape() -> None:
    cat = _catalog([rlmesh.Variant("s/0", {"a": 1}, name="Zero")], None, _noop)
    assert cat == [{"id": "s/0", "params": {"a": 1}, "metadata": {"name": "Zero"}}]


def test_catalog_tolerant_plain_dict_entry() -> None:
    cat = _catalog([{"id": "s/0", "params": {"a": 1}, "name": "Zero"}], None, _noop)
    assert cat == [{"id": "s/0", "params": {"a": 1}, "metadata": {"name": "Zero"}}]


def test_catalog_rejects_duplicate_id() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        _catalog([rlmesh.Variant("x", {}), rlmesh.Variant("x", {})], None, _noop)


def test_catalog_rejects_empty_or_non_str_id() -> None:
    with pytest.raises(ValueError):
        _catalog([rlmesh.Variant("", {})], None, _noop)
    with pytest.raises(ValueError):
        _catalog([{"id": 3, "params": {}}], None, _noop)


def test_catalog_rejects_non_variant_entry() -> None:
    with pytest.raises(TypeError):
        _catalog([42], None, _noop)


def test_catalog_badges_unbuildable_variant() -> None:
    spec = rlmesh.ParamSpec(rlmesh.Param("task", type=str, choices=("a", "b")))

    def make(*, task: str = "a", n: int = 0) -> None: ...

    good = _catalog([rlmesh.Variant("ok", {"task": "a"})], spec, make)
    assert "error" not in good[0]

    bad = _catalog([rlmesh.Variant("bad", {"task": "zzz"})], spec, make)
    assert "error" in bad[0]
    assert bad[0]["params"] == {"task": "zzz"}


def test_variant_defensively_copies_params() -> None:
    src = {"task_id": 0}
    variant = rlmesh.Variant("s/0", src)
    src["task_id"] = 99
    assert variant.params == {"task_id": 0}


def test_variant_rejects_non_mapping_params() -> None:
    with pytest.raises(ValueError, match="mapping"):
        rlmesh.Variant("s/0", cast("Any", [("a", 1)]))


def test_variant_eq_and_repr() -> None:
    a = rlmesh.Variant("s/0", {"a": 1}, name="Zero")
    assert a == rlmesh.Variant("s/0", {"a": 1}, name="Zero")
    assert a != rlmesh.Variant("s/1", {"a": 1}, name="Zero")
    assert a != rlmesh.Variant("s/0", {"a": 2}, name="Zero")
    assert a != rlmesh.Variant("s/0", {"a": 1}, name="One")
    assert (a == object()) is False
    assert repr(a) == "Variant(id='s/0', params={'a': 1}, metadata={'name': 'Zero'})"


def test_gather_class_with_unsafe_bare_new() -> None:
    class _CModel(int):
        params = None

        def load(self, *, checkpoint: str = "ck") -> None: ...

        def predict(self, observation: object) -> int:
            return 0

    pieces = _gather(_CModel, "load", "model", None)
    tier = cast("list[dict[str, object]]", pieces["params"]["signature_tier"])
    assert "checkpoint" in [p["name"] for p in tier]


def test_gather_groups_catalog_under_variants() -> None:
    class _Factory:
        params = None

        @classmethod
        def enumerate_variants(cls):
            return [rlmesh.Variant("only/0", {"x": 1}, name="Only")]

        def make(self, *, x: int = 0) -> None: ...

    pieces = _gather(_Factory, "make", "env", None)
    cat = cast("list[dict[str, object]]", pieces["variants"]["catalog"])
    assert cat == [{"id": "only/0", "params": {"x": 1}, "metadata": {"name": "Only"}}]


def test_gather_omits_variants_without_enumerate() -> None:
    class _Factory:
        params = None

        def make(self, *, x: int = 0) -> None: ...

    assert "variants" not in _gather(_Factory, "make", "env", None)


def test_gather_badges_broken_catalog() -> None:
    class _Factory:
        params = None

        @classmethod
        def enumerate_variants(cls):
            raise RuntimeError("boom")

        def make(self, *, x: int = 0) -> None: ...

    pieces = _gather(_Factory, "make", "env", None)
    assert "boom" in cast("str", pieces["variants"]["catalog_error"])


class _ArmEnv:
    def __init__(self) -> None:
        import gymnasium as gym
        import numpy as np

        self.observation_space = gym.spaces.Dict(
            {
                "cam": gym.spaces.Box(0, 255, (8, 8, 3), np.uint8),
                "eef_pos": gym.spaces.Box(-np.inf, np.inf, (3,), np.float32),
            }
        )
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)


class _CamArmFactory(rlmesh.EnvFactory):
    @classmethod
    def enumerate_variants(cls):
        return [rlmesh.Variant("task/0", {}, name="Only")]

    def make(self, **kwargs: Any) -> Any:
        return _ArmEnv()


class _BrokenFactory(rlmesh.EnvFactory):
    def make(self, **kwargs: Any) -> Any:
        raise RuntimeError("cannot build off-GPU")


class _TinyModel(rlmesh.Model):
    def predict(self, observation: object) -> int:
        return 0


def test_schema_constants_are_rust_owned() -> None:
    assert rlmesh.DESCRIBE_SCHEMA_VERSION == 1
    assert rlmesh.DESCRIBE_METADATA_KEY == "rlmesh.describe.v1"


def test_env_envelope_shape() -> None:
    env = rlmesh.describe(_CamArmFactory)
    assert env["schema_version"] == 1
    assert env["kind"] == "env"
    assert env["target"]["qualname"].endswith(":_CamArmFactory")
    assert env["runtime"]["language"] == "python"
    assert "param_spec" in env["params"] and "signature_tier" in env["params"]
    assert env["variants"]["catalog"][0]["id"] == "task/0"
    assert "error" not in env["env_spec"]
    assert "observation_space" in env["env_spec"]
    assert "model_spec" not in env
    assert "generated_at" not in env


def test_env_spec_error_badge_keeps_envelope_total() -> None:
    env = rlmesh.describe(_BrokenFactory)
    assert "cannot build off-GPU" in env["env_spec"]["error"]
    assert env["env_spec"]["error_type"] == "RuntimeError"
    assert env["kind"] == "env" and "params" in env and "runtime" in env


class _HalfBoundedEnv:
    def __init__(self) -> None:
        import gymnasium as gym
        import numpy as np

        self.observation_space = gym.spaces.Dict(
            {
                "cart": gym.spaces.Box(
                    np.array([-4.8, -np.inf, -0.4189, -np.inf], np.float32),
                    np.array([4.8, np.inf, 0.4189, np.inf], np.float32),
                    dtype=np.float32,
                ),
                "positive": gym.spaces.Box(0.0, np.inf, (2,), np.float32),
            }
        )
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)


class _HalfBoundedFactory(rlmesh.EnvFactory):
    def make(self, **kwargs: Any) -> Any:
        return _HalfBoundedEnv()


def test_partially_infinite_box_bounds_serialize_as_null() -> None:
    env = rlmesh.describe(_HalfBoundedFactory)
    spaces = env["env_spec"]["observation_space"]["details"]["spaces"]
    cart = spaces["cart"]["details"]
    assert cart["bounds_kind"] == "elementwise"
    assert cart["low"] == [-4.800000190734863, None, -0.4189000129699707, None]
    assert cart["high"] == [4.800000190734863, None, 0.4189000129699707, None]
    positive = spaces["positive"]["details"]
    assert positive["bounds_kind"] == "uniform"
    assert positive["low"] == 0.0 and positive["high"] is None
    assert "Infinity" not in rlmesh.describe_json(_HalfBoundedFactory)


def test_space_json_matches_space_dict_for_every_kind() -> None:
    import json

    import gymnasium as gym
    import numpy as np
    from rlmesh._describe import _finite
    from rlmesh.spaces import from_gymnasium_space
    from rlmesh.spaces._internals import spec_to_dict, spec_to_json

    spaces = [
        gym.spaces.Box(-1.0, 1.0, (3,), np.float32),
        gym.spaces.Box(0, 255, (2, 2, 3), np.uint8),
        gym.spaces.Box(
            np.array([-np.inf, 0.0]), np.array([1.5, np.inf]), dtype=np.float64
        ),
        gym.spaces.Box(np.array([0, -3]), np.array([7, 3]), dtype=np.int32),
        gym.spaces.Box(0, 2**64 - 1, (2,), np.uint64),
        gym.spaces.Box(0, 1, (2,), cast("Any", np.bool_)),
        gym.spaces.Discrete(4, start=-1),
        gym.spaces.MultiBinary(5),
        gym.spaces.MultiBinary([2, 3]),
        gym.spaces.MultiDiscrete([2, 3]),
        gym.spaces.MultiDiscrete(np.array([[2, 3], [4, 5]])),
        gym.spaces.Text(8, min_length=1, charset="abc"),
        gym.spaces.Dict(
            {
                "b": gym.spaces.Discrete(2),
                "a": gym.spaces.Tuple(
                    [gym.spaces.Box(-1, 1, (1,)), gym.spaces.Discrete(3)]
                ),
            }
        ),
    ]
    for space in spaces:
        spec = from_gymnasium_space(space).spec
        expected = json.dumps(_finite(spec_to_dict(spec)), sort_keys=True)
        assert json.dumps(json.loads(spec_to_json(spec)), sort_keys=True) == expected


def test_model_envelope_omits_spaces() -> None:
    model = rlmesh.describe(_TinyModel)
    assert model["kind"] == "model"
    assert "env_spec" not in model and "env_tags" not in model
    assert model["model_spec"] is None


class _BatchedModel(rlmesh.Model):
    def predict_chunk_batch(self, observations: object) -> object:
        return observations


def test_model_envelope_lists_defined_corners() -> None:
    assert rlmesh.describe(_TinyModel)["corners"] == ["predict"]
    assert rlmesh.describe(_BatchedModel)["corners"] == ["predict_chunk_batch"]
    assert "corners" not in rlmesh.describe(_CamArmFactory)


class _DeclaringModel(rlmesh.Model):
    native_chunk = 30

    def predict(self, observation: object) -> object:
        return 0

    def predict_chunk(self, observation: object) -> object:
        return [0]


def test_model_envelope_carries_a_declared_native_chunk() -> None:
    assert rlmesh.describe(_DeclaringModel)["native_chunk"] == 30
    assert "native_chunk" not in rlmesh.describe(_TinyModel)
    assert "native_chunk" not in rlmesh.describe(_CamArmFactory)


def test_native_chunk_comes_from_the_type_and_must_be_valid() -> None:
    model = _DeclaringModel()
    model.native_chunk = 7  # pyright: ignore[reportAttributeAccessIssue]
    assert rlmesh.describe(model)["native_chunk"] == 30

    class _NoChunkCorner:
        native_chunk = 4

        def predict(self, observation: object) -> object:
            return 0

    with pytest.raises(TypeError, match="no predict_chunk"):
        rlmesh.describe(_NoChunkCorner)

    class _ZeroChunk(_DeclaringModel):
        native_chunk = 0

    with pytest.raises(ValueError, match="native_chunk must be >= 1"):
        rlmesh.describe(_ZeroChunk)


class _WrappedPolicy:
    edition = rlmesh.current_workflow_edition()

    def load(self, checkpoint: str = "best") -> None:
        _ = checkpoint

    def predict(self, observation: object) -> object:
        return 0

    def predict_batch(self, observations: object) -> object:
        return observations


def test_a_wrapping_model_describes_its_policy() -> None:
    wrapped = rlmesh.describe(
        rlmesh.Model(_WrappedPolicy(), spec=_SpeccedModel._spec())  # pyright: ignore[reportPrivateUsage]
    )
    direct = rlmesh.describe(_WrappedPolicy())
    assert wrapped["target"] == direct["target"]
    assert wrapped["target"]["qualname"].endswith(":_WrappedPolicy")
    assert wrapped["params"] == direct["params"]
    assert wrapped["corners"] == direct["corners"] == ["predict", "predict_batch"]
    assert (
        wrapped["runtime"]["workflow_edition"] == direct["runtime"]["workflow_edition"]
    )
    assert direct["model_spec"] is None
    assert wrapped["model_spec"] is not None


def test_an_explicit_kind_must_match_the_object() -> None:
    with pytest.raises(ValueError, match="contradicts"):
        rlmesh.describe(_TinyModel, kind="env")
    with pytest.raises(ValueError, match="contradicts"):
        rlmesh.describe(_CamArmFactory, kind="model")
    assert rlmesh.describe(lambda obs: 0, kind="model")["kind"] == "model"


def test_an_empty_served_env_list_is_a_value_error() -> None:
    with pytest.raises(ValueError, match="served_env"):
        rlmesh.describe_json(_CamArmFactory, served_env=[])


def test_classmethod_matches_function() -> None:
    assert _CamArmFactory.describe() == rlmesh.describe(_CamArmFactory)
    assert _TinyModel.describe() == rlmesh.describe(_TinyModel)


def test_string_entrypoint_matches_object() -> None:
    by_string = rlmesh.describe(f"{__name__}:_CamArmFactory", kind="env")
    assert by_string["kind"] == "env"
    assert by_string["target"]["entrypoint"] == f"{__name__}:_CamArmFactory"


def test_bare_callable_requires_explicit_kind() -> None:
    with pytest.raises(TypeError, match="kind="):
        rlmesh.describe(lambda obs: 0)


def test_describe_json_is_byte_stable() -> None:
    ts = "2026-06-28T19:30:00Z"
    a = rlmesh.describe_json(_CamArmFactory, generated_at=ts)
    b = rlmesh.describe_json(_CamArmFactory, generated_at=ts)
    assert a == b
    assert a.startswith('{"schema_version":1,"kind":"env",')
    assert f'"generated_at":"{ts}"' in a


def test_describe_json_rejects_bad_timestamp() -> None:
    with pytest.raises(ValueError, match="RFC-3339"):
        rlmesh.describe_json(_CamArmFactory, generated_at="June 28")


def test_cli_out_file_is_byte_identical_to_stdout(
    tmp_path: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    from rlmesh._describe import main

    target = f"{__name__}:_CamArmFactory"
    out = tmp_path / "envelope.json"
    assert main(["--env", target, "--out", str(out)]) == 0
    assert main(["--env", target]) == 0
    assert out.read_text(encoding="utf-8") == capsys.readouterr().out


def test_importing_the_describe_module_path_no_longer_shadows_the_function() -> None:
    import importlib

    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("rlmesh.describe")
    assert callable(rlmesh.describe)


class _SpeccedModel(rlmesh.Model):
    @staticmethod
    def _spec() -> Any:
        import rlmesh.adapters as adapt

        return adapt.ModelSpec(
            input=adapt.Text(role=adapt.INSTRUCTION),
            output=adapt.Action(
                adapt.Actuator(adapt.ACTION_GRIPPER, dim=1, range=(-1.0, 1.0))
            ),
        )

    def predict(self, observation: object) -> int:
        return 0


_SpeccedModel.spec = _SpeccedModel._spec()


def _tags(role: str = "action/joint_pos") -> dict[str, object]:
    return {
        "observation": {
            "cam": {"type": "image", "role": "image/wrist", "part": "right_arm"}
        },
        "action": {"components": [{"role": role, "dim": 6, "part": "right_arm"}]},
    }


def _valid_describe(kind: str = "model") -> str:
    if kind == "model":
        return rlmesh.describe_json(_SpeccedModel)
    import json

    return json.dumps({"schema_version": 1, "kind": "env", "env_tags": _tags()})


def test_check_labels_flags_the_push_blockers() -> None:
    from rlmesh._describe import DESCRIBE_LABEL, PACKAGE_LABEL, check_labels

    report = check_labels(None)
    assert report.ok and report.failed == []
    assert any("handshake" in message for message in report.not_checked)

    report = check_labels({DESCRIBE_LABEL: _valid_describe()})
    assert report.failed == [] and report.warnings == [], report

    assert check_labels({DESCRIBE_LABEL: "{nope"}).failed
    assert check_labels({DESCRIBE_LABEL: '{"schema_version":2,"kind":"model"}'}).failed
    assert check_labels({DESCRIBE_LABEL: '{"schema_version":1,"kind":"thing"}'}).failed
    report = check_labels({DESCRIBE_LABEL: rlmesh.describe_json(_TinyModel)})
    assert report.failed == [], report
    assert any("no class-level spec" in m for m in report.warnings), report
    report = check_labels({DESCRIBE_LABEL: '{"schema_version":1,"kind":"env"}'})
    assert not any("tags" in message for message in report.failed), report
    assert any("declares no tags" in message for message in report.warnings), report

    labels = {
        DESCRIBE_LABEL: _valid_describe(),
        PACKAGE_LABEL: '{"schemaVersion":1,"checkpoints":[{"name":"Bad_Name","uri":"hf://x"}]}',
    }
    assert any("DNS label" in message for message in check_labels(labels).failed)
    labels[PACKAGE_LABEL] = '{"schemaVersion":1,"checkpoints":[{"name":"ok"}]}'
    assert any("no uri" in message for message in check_labels(labels).failed)

    labels[PACKAGE_LABEL] = (
        '{"schemaVersion":1,"checkpoints":[{"name":"ok","uri":"hf://x",'
        '"entrypoint":"libero.main:Policy"}]}'
    )
    assert check_labels(labels).failed == []
    labels[PACKAGE_LABEL] = (
        '{"schemaVersion":1,"checkpoints":[{"name":"ok","uri":"hf://x",'
        '"entrypoint":"libero.main"}]}'
    )
    assert any(
        "is not module:Class" in message for message in check_labels(labels).failed
    )


def test_check_labels_surfaces_badges_and_soft_claims_as_warnings() -> None:
    import json

    from rlmesh._describe import DESCRIBE_LABEL, PACKAGE_LABEL, check_labels

    describe = json.dumps(
        {
            "schema_version": 1,
            "kind": "env",
            "env_tags": _tags(),
            "env_spec": {"error": "sapien needs a GPU"},
            "variants": {"catalog": [{"id": "a", "error": "unbuildable"}]},
        }
    )
    package = json.dumps(
        {
            "schemaVersion": 1,
            "checkpoints": [
                {"name": "a", "uri": "hf://x", "default": True},
                {"name": "b", "uri": "hf://y", "default": True},
            ],
        }
    )
    report = check_labels({DESCRIBE_LABEL: describe, PACKAGE_LABEL: package})
    assert len(report.failed) == 1 and "env_spec" in report.failed[0], report
    assert "bake the label inside the image" in report.failed[0]
    assert not any("env_spec" in m for m in report.not_checked), report
    assert any("catalog['a']" in message for message in report.warnings)
    assert any("default checkpoints" in message for message in report.warnings)
    describe = json.dumps(
        {
            "schema_version": 1,
            "kind": "env",
            "env_tags": {"error": "to_dict blew up"},
            "env_spec": {"observation_space": {}, "action_space": {}},
        }
    )
    report = check_labels({DESCRIBE_LABEL: describe})
    assert report.failed == [], report
    assert any("env_tags: to_dict blew up" in m for m in report.warnings), report


def test_check_labels_warns_about_ad_hoc_roles_but_not_blessed_or_escape() -> None:
    import json

    from rlmesh._describe import DESCRIBE_LABEL, check_labels

    def label(tags: dict[str, object]) -> dict[str, str]:
        return {
            DESCRIBE_LABEL: json.dumps(
                {"schema_version": 1, "kind": "env", "env_tags": tags}
            )
        }

    def verdict(tags: dict[str, object]) -> tuple[list[str], list[str]]:
        report = check_labels(label(tags))
        return report.failed, report.warnings

    assert verdict(_tags()) == ([], [])

    escape = {
        "observation": {"cam": {"type": "state", "role": "x/battery"}},
        "action": {"components": []},
    }
    assert verdict(escape) == ([], [])

    ad_hoc = {
        "observation": {"cam": {"type": "image", "role": "image/front"}},
        "action": {"components": []},
    }
    failures, warnings = verdict(ad_hoc)
    assert failures == []
    assert any("image/front" in message for message in warnings), warnings

    failures, _ = verdict({"observation": {"cam": {"type": "nope"}}, "action": 3})
    assert any("does not resolve" in message for message in failures), failures


def test_runtime_names_the_suites_a_server_would_allow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RLMESH_PAIR_SUITES", "Classical")
    assert rlmesh.describe(_TinyModel)["runtime"]["pair_suites"] == ["classical"]
    monkeypatch.setenv("RLMESH_PAIR_SUITES", "quantum")
    assert rlmesh.describe(_TinyModel)["runtime"]["pair_suites"] == []


def test_runtime_carries_the_resolved_edition() -> None:
    from rlmesh._rlmesh import PAIR_REVISION, SESSION_WIRE_REVISION, build_info

    info = build_info()
    runtime = rlmesh.describe(_TinyModel)["runtime"]
    assert runtime["protocol_generation"] == info.protocol_generation
    assert runtime["session_wire_revision"] == SESSION_WIRE_REVISION >= 1
    assert runtime["pair_revision"] == PAIR_REVISION >= 1
    assert runtime["workflow_edition"] == rlmesh.current_workflow_edition()
    assert runtime["pair_suites"] == ["classical"]
    for gone in (
        "supported_workflow_editions",
        "preferred_workflow_edition",
        "workflow_edition_floats",
        "workflow_edition_error",
    ):
        assert gone not in runtime

    class Declared(_TinyModel):
        edition = rlmesh.current_workflow_edition()

    runtime = rlmesh.describe(Declared)["runtime"]
    assert runtime["workflow_edition"] == rlmesh.current_workflow_edition()
    assert rlmesh.describe_json(Declared) == rlmesh.describe_json(Declared)

    class Impossible(_TinyModel):
        edition = "1999.01"

    with pytest.raises(ValueError, match=r"1999\.01"):
        _ = rlmesh.describe(Impossible)
    from rlmesh.numpy import Model

    def act(observation: object) -> object:
        return observation

    act.edition = "1999.01"  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match=r"1999\.01"):
        _ = rlmesh.describe(Model(act))


def _arm_tags(dim: int = 1) -> Any:
    import rlmesh.adapters as adapt

    return adapt.EnvTags(
        observation={"eef_pos": adapt.StateTag(adapt.EEF_POS)},
        action=adapt.Action(adapt.Actuator("x/act", dim=dim)),
    )


class _UntaggedFactory(rlmesh.EnvFactory):
    def make(self, **kwargs: Any) -> Any:
        return _ArmEnv()


class _WrongWidthFactory(rlmesh.EnvFactory):
    tags = _arm_tags(dim=3)

    def make(self, **kwargs: Any) -> Any:
        return _ArmEnv()


class _CrashingFactory(rlmesh.EnvFactory):
    def make(self, **kwargs: Any) -> Any:
        raise RuntimeError("make() got an unexpected keyword argument")


def test_check_target_buckets(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    from rlmesh._describe import check_target

    monkeypatch.chdir(tmp_path)

    report = check_target(_SpeccedModel)
    assert report.ok and report.not_checked == [], report
    assert any("model_spec" in m for m in report.passed)

    report = check_target(_TinyModel)
    assert report.ok, report
    assert any("no class-level spec" in m for m in report.warnings), report

    class _Raw(_TinyModel):
        spec = rlmesh.NO_ADAPTER

    report = check_target(_Raw)
    assert report.ok, report
    assert not any("no class-level spec" in m for m in report.warnings), report
    assert any("NO_ADAPTER" in m for m in report.passed), report

    report = check_target(_UntaggedFactory)
    assert report.ok, report
    assert any("declares no tags" in m for m in report.warnings), report

    report = check_target(_BrokenFactory)
    assert any(
        "could not build the env on this machine" in m and "Do not bake" in m
        for m in report.not_checked
    ), report
    assert not any("env_spec" in m for m in report.failed), report

    report = check_target(_CrashingFactory)
    assert any("env_spec: RuntimeError" in m for m in report.failed), report

    class Impossible(_SpeccedModel):
        edition = "1999.01"

    report = check_target(Impossible)
    assert any("workflow edition" in m for m in report.failed), report

    report = check_target("no_such_module_xyz:Thing")
    assert report.failed and "no_such_module_xyz" in report.failed[0]


@pytest.mark.parametrize(
    ("error_type", "message", "softened"),
    [
        ("ImportError", "No module named 'robosuite'", True),
        ("ModuleNotFoundError", "No module named 'mujoco'", True),
        ("RuntimeError", "cannot build off-GPU", True),
        ("RuntimeError", "Found no NVIDIA driver on your system", True),
        ("OutOfMemoryError", "CUDA out of memory", True),
        ("CUDARuntimeError", "cudaErrorNoDevice", True),
        ("OSError", "libEGL.so.1: cannot open shared object file", True),
        ("RuntimeError", "illegal instruction", False),
        ("TypeError", "make() got an unexpected keyword argument 'cuda'", False),
        ("KeyError", "'gpu'", False),
        ("AttributeError", "'NoneType' object has no attribute 'display'", False),
        ("FileNotFoundError", "[Errno 2] No such file or directory: 'assets'", False),
        ("ValueError", "unknown device", False),
    ],
)
def test_env_spec_badges_are_classified_by_exception_type(
    error_type: str, message: str, softened: bool
) -> None:
    from rlmesh._describe import _needs_local_resources

    assert _needs_local_resources(error_type, message) is softened


def test_cli_check_and_describe_modes(
    tmp_path: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    from rlmesh._describe import DESCRIBE_LABEL, main

    specced = f"{__name__}:_SpeccedModel"
    tiny = f"{__name__}:_TinyModel"

    wrong_width = f"{__name__}:_WrongWidthFactory"
    assert main(["--check-entrypoint", wrong_width, "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert set(report) == {"failed", "warnings", "not_checked", "passed"}
    assert any("does not fit" in m for m in report["failed"])
    assert main(["--check-entrypoint", tiny, "--json"]) == 0
    assert any(
        "no class-level spec" in m
        for m in json.loads(capsys.readouterr().out)["warnings"]
    )
    assert main(["--check-entrypoint", specced]) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[-1].startswith("ok: ") and "0 failed" in out

    assert main([specced]) == 0
    envelope = capsys.readouterr().out
    assert envelope == rlmesh.describe_json(specced) + "\n"
    assert main([specced, "--label"]) == 0
    assert capsys.readouterr().out == f"{DESCRIBE_LABEL}={envelope}"

    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({DESCRIBE_LABEL: envelope.strip()}), encoding="utf-8")
    assert main(["--check-labels", str(labels), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["failed"] == []
    labels.write_text("null", encoding="utf-8")
    assert main(["--check-labels", str(labels)]) == 0
    assert "not checked: no dev.rlmesh.describe label" in capsys.readouterr().out

    with pytest.raises(SystemExit):
        main([specced, "--check-entrypoint", tiny])


class _ChattyFactory(rlmesh.EnvFactory):
    def make(self, **kwargs: Any) -> Any:
        print("[robosuite] banner on stdout")
        return _ArmEnv()


def test_cli_keeps_author_stdout_off_the_payload(
    capsys: pytest.CaptureFixture[str],
) -> None:
    import json

    from rlmesh._describe import DESCRIBE_LABEL, main

    target = f"{__name__}:_ChattyFactory"
    expected = rlmesh.describe_json(target)
    capsys.readouterr()

    assert main([target, "--label"]) == 0
    out, err = capsys.readouterr()
    assert out == f"{DESCRIBE_LABEL}={expected}\n"
    assert "banner on stdout" in err

    assert main(["--check-entrypoint", target, "--json"]) == 0
    out, err = capsys.readouterr()
    assert set(json.loads(out)) == {"failed", "warnings", "not_checked", "passed"}
    assert "banner on stdout" in err


class _BranchArmEnv:
    metadata: ClassVar[dict[str, object]] = {}

    def __init__(self, width: int) -> None:
        import gymnasium as gym
        import numpy as np

        self.observation_space = gym.spaces.Dict(
            {
                "cam": gym.spaces.Box(0, 255, (width, width, 3), np.uint8),
                "eef_pos": gym.spaces.Box(-np.inf, np.inf, (3,), np.float32),
            }
        )
        self.action_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)


def _branch_tags(role: str) -> Any:
    import rlmesh.adapters as adapt

    return adapt.EnvTags(
        observation={"eef_pos": adapt.StateTag(adapt.EEF_POS)},
        action=adapt.Action(adapt.Actuator(role, dim=3)),
    )


_BRANCH_DELTA = _branch_tags("action/delta_eef_pos")
_BRANCH_ABS = _branch_tags("action/eef_pos")


class _BranchedFactory(rlmesh.EnvFactory):
    tags = _BRANCH_DELTA
    params = rlmesh.ParamSpec(
        rlmesh.Param("action_type", type="enum", choices=("delta", "abs")),
        rlmesh.Param("width", type="enum", choices=(256, 128)),
    )
    tag_params = ("action_type", "width")

    @classmethod
    def tags_for(cls, **params: Any) -> Any:
        return _BRANCH_DELTA if params["action_type"] == "delta" else _BRANCH_ABS

    def make(self, action_type: str = "delta", width: int = 256) -> Any:
        return _BranchArmEnv(width)


def test_unbranched_envelope_carries_no_env_contracts() -> None:
    assert "env_contracts" not in rlmesh.describe(_CamArmFactory)
    assert "env_contracts" not in rlmesh.describe_json(_CamArmFactory)


def test_env_contracts_lists_every_branch_default_first() -> None:
    env = rlmesh.describe(_BranchedFactory)
    contracts = env["env_contracts"]
    assert contracts["discriminants"] == ["action_type", "width"]
    branches = contracts["branches"]
    assert [b["params"] for b in branches] == [
        {"action_type": "delta", "width": 256},
        {"action_type": "delta", "width": 128},
        {"action_type": "abs", "width": 256},
        {"action_type": "abs", "width": 128},
    ]
    assert [b["default"] for b in branches] == [True, False, False, False]


def test_default_branch_is_the_top_level_contract() -> None:
    env = rlmesh.describe(_BranchedFactory)
    default = env["env_contracts"]["branches"][0]
    assert default["env_tags"] == env["env_tags"]
    assert default["env_spec"] == env["env_spec"]


def test_each_branch_captures_its_own_spaces_and_tags() -> None:
    branches = rlmesh.describe(_BranchedFactory)["env_contracts"]["branches"]
    by_binding = {
        (b["params"]["action_type"], b["params"]["width"]): b for b in branches
    }
    spaces = by_binding[("delta", 128)]["env_spec"]["observation_space"]["details"][
        "spaces"
    ]
    assert spaces["cam"]["shape"] == [128, 128, 3]
    assert by_binding[("abs", 256)]["env_tags"]["action"]["components"][0]["role"] == (
        "action/eef_pos"
    )
    assert by_binding[("delta", 256)]["env_tags"]["action"]["components"][0][
        "role"
    ] == ("action/delta_eef_pos")


def test_check_labels_surfaces_a_non_default_branch_badge() -> None:
    import json

    from rlmesh._describe import DESCRIBE_LABEL, check_labels

    describe = json.dumps(
        {
            "schema_version": 1,
            "kind": "env",
            "env_tags": _tags(),
            "env_contracts": {
                "discriminants": ["action_type"],
                "branches": [
                    {"params": {"action_type": "delta"}, "default": True},
                    {
                        "params": {"action_type": "abs"},
                        "default": False,
                        "env_tags": _tags(),
                        "env_spec": {"error": "sapien needs a GPU"},
                    },
                ],
            },
        }
    )
    report = check_labels({DESCRIBE_LABEL: describe})
    assert report.failed == []
    assert any(
        "env_contracts.branches[{'action_type': 'abs'}].env_spec" in w and "sapien" in w
        for w in report.warnings
    )


class _DiscreteEnv:
    def __init__(self) -> None:
        import gymnasium as gym
        import numpy as np

        self.observation_space = gym.spaces.Box(-1.0, 1.0, (4,), np.float32)
        self.action_space = gym.spaces.Discrete(2)


def _discrete_tags() -> Any:
    import rlmesh.adapters as adapt

    return adapt.EnvTags(
        observation=adapt.StateTag("x/state"),
        action=adapt.Action(adapt.Actuator(role=None, dim=1)),
    )


class _DiscreteTaggedFactory(rlmesh.EnvFactory):
    tags = _discrete_tags()

    def make(self, **kwargs: Any) -> Any:
        return _DiscreteEnv()


class _TaggedArmFactory(rlmesh.EnvFactory):
    tags = _arm_tags()

    def make(self, **kwargs: Any) -> Any:
        return _ArmEnv()


class _BadBranchFactory(_BranchedFactory):
    @classmethod
    def tags_for(cls, **params: Any) -> Any:
        return _BRANCH_DELTA if params["action_type"] == "delta" else _arm_tags(dim=7)


class _UntaggedBranchFactory(_BranchedFactory):
    tags = None

    @classmethod
    def tags_for(cls, **params: Any) -> Any:
        return None


def _failed(target: Any) -> list[str]:
    from rlmesh._describe import DESCRIBE_LABEL, check_labels, check_target

    fresh = check_target(target).failed
    baked = check_labels({DESCRIBE_LABEL: rlmesh.describe_json(target)}).failed
    assert bool(fresh) == bool(baked), (fresh, baked)
    return fresh


def test_check_passes_tags_that_fit_every_branch() -> None:
    assert _failed(_TaggedArmFactory) == []
    assert _failed(_BranchedFactory) == []


class _OddSpaceFactory(rlmesh.EnvFactory):
    def make(self, **kwargs: Any) -> Any:
        import gymnasium as gym

        class Odd(gym.Space[int]): ...

        env = _ArmEnv()
        env.observation_space = cast("Any", Odd())
        return env


def test_an_env_that_cannot_be_described_fails_the_check_and_its_label() -> None:
    assert any("Unsupported space type: Odd" in m for m in _failed(_OddSpaceFactory))


def test_check_fails_tags_that_rlmesh_serve_would_refuse() -> None:
    assert any(
        "does not fit" in m and "width is 1" in m for m in _failed(_WrongWidthFactory)
    )
    assert any(
        "does not fit" in m and "Discrete" in m for m in _failed(_DiscreteTaggedFactory)
    )


def test_check_joins_each_non_default_branch() -> None:
    failed = _failed(_BadBranchFactory)
    assert failed and all("'action_type': 'abs'" in m for m in failed), failed
    assert any("width is 3" in m for m in failed), failed


def test_check_fails_a_contract_branch_without_tags() -> None:
    failed = _failed(_UntaggedBranchFactory)
    assert any("default branch has no tags" in m for m in failed), failed
    assert sum("branch has no tags" in m for m in failed) == 4, failed


class _BrokenBranchTagsFactory(_BranchedFactory):
    broken = False

    @classmethod
    def tags_for(cls, **params: Any) -> Any:
        if cls.broken and params["action_type"] == "abs":
            raise RuntimeError("abs tags need the calibration file")
        return _BRANCH_DELTA


_BrokenBranchTagsFactory.broken = True


def test_check_fails_a_contract_branch_whose_tags_are_a_badge() -> None:
    from rlmesh._describe import check_target

    failed = _failed(_BrokenBranchTagsFactory)
    assert len(failed) == 2, failed
    assert all(
        "'action_type': 'abs'" in m
        and "tags could not be read (abs tags need the calibration file)" in m
        for m in failed
    ), failed
    warnings = check_target(_BrokenBranchTagsFactory).warnings
    assert not any(".env_tags" in w for w in warnings), warnings


def _half_bounded_tags(positive_range: tuple[float, float] | None = None) -> Any:
    import rlmesh.adapters as adapt

    return adapt.EnvTags(
        observation={
            "cart": adapt.StateTag("x/cart"),
            "positive": adapt.StateTag("x/positive", range=positive_range),
        },
        action=adapt.Action(adapt.Actuator(role=None, dim=1)),
    )


class _HalfBoundedTaggedFactory(_HalfBoundedFactory):
    tags = _half_bounded_tags()


def test_check_joins_partly_infinite_box_bounds() -> None:
    assert _failed(_HalfBoundedTaggedFactory) == []


def test_envelope_bounds_join_like_the_live_spaces() -> None:
    import json

    from rlmesh._rlmesh import adapters_join_check

    live = _HalfBoundedEnv()
    spaces = rlmesh.describe(_HalfBoundedTaggedFactory)["env_spec"]
    for tags in (_half_bounded_tags(), _half_bounded_tags((0.0, 5.0))):
        tags_json = json.dumps(tags.to_dict())
        from_envelope = adapters_join_check(
            tags_json, spaces["observation_space"], spaces["action_space"]
        )
        from_live = adapters_join_check(
            tags_json, live.observation_space, live.action_space
        )
        assert [str(a) for a in from_envelope] == [str(a) for a in from_live]


def test_describe_wrapped_predict_callable_keeps_model_kind() -> None:
    def predict(obs):
        return 0

    model = rlmesh.Model(predict)
    try:
        envelope = rlmesh.describe(model)
        assert envelope["kind"] == "model"
        assert envelope["target"]["qualname"].endswith(predict.__qualname__)
    finally:
        model.close()


def test_an_env_describe_carries_its_driver_defaults_and_a_model_none() -> None:
    import json

    env = json.loads(rlmesh.describe_json(_CamArmFactory))["runtime"]
    assert env["driver_defaults"] == {
        "default_max_episode_steps": 100_000,
        "trial_index_option_key": "trial_index",
        "driver_resets": True,
        "success_info_keys": ["is_success", "success", "task_success"],
    }
    model = json.loads(rlmesh.describe_json(_SpeccedModel))["runtime"]
    assert "driver_defaults" not in model


def test_check_labels_warns_about_an_edition_this_build_does_not_know() -> None:
    import json

    from rlmesh._describe import DESCRIBE_LABEL, check_labels

    envelope = json.loads(_valid_describe())
    envelope["runtime"]["workflow_edition"] = "2099.01"
    report = check_labels({DESCRIBE_LABEL: json.dumps(envelope)})
    assert report.ok, report
    assert any("2099.01" in message for message in report.warnings), report


def test_check_labels_points_a_2026_10_label_at_2026_12() -> None:
    import json

    from rlmesh._describe import DESCRIBE_LABEL, check_labels

    envelope = json.loads(_valid_describe())
    envelope["runtime"]["workflow_edition"] = "2026.10"
    report = check_labels({DESCRIBE_LABEL: json.dumps(envelope)})
    assert report.ok, report
    assert any(
        m.endswith("which replaces it: declare 2026.12)") for m in report.warnings
    ), report
