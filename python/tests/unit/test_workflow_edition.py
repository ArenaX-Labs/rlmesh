from __future__ import annotations

import re
from typing import Any, cast

import pytest
import rlmesh
from rlmesh._editions import (
    current_workflow_edition,
    declared_edition,
    declaring,
    resolve_workflow_edition,
    validate_workflow_edition,
)

UNKNOWN_EDITION = "2099.01"


def _known() -> list[str]:
    known = []
    for name in (
        f"{year}.{month:02d}" for year in range(2026, 2041) for month in range(1, 13)
    ):
        try:
            known.append(validate_workflow_edition(name))
        except ValueError:
            pass
    return known


OLDEST = min(_known())

EDITION = current_workflow_edition()


def test_every_build_reports_the_bare_edition() -> None:
    assert re.fullmatch(r"\d{4}\.(0[1-9]|1[0-2])", EDITION)
    assert rlmesh.current_workflow_edition() == EDITION
    assert rlmesh.build_info().workflow_edition == EDITION


@pytest.mark.parametrize("declared", [None, "  "])
def test_no_declaration_runs_at_the_oldest_known_edition(declared: str | None) -> None:
    assert resolve_workflow_edition(declared) == OLDEST


def test_a_declaration_runs_at_itself() -> None:
    assert resolve_workflow_edition(f" {EDITION} ") == EDITION


def test_the_environment_declares_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RLMESH_WORKFLOW_EDITION", UNKNOWN_EDITION)
    assert resolve_workflow_edition(None) == OLDEST


def test_an_unknown_edition_is_refused_naming_the_known_ones_and_the_remedy() -> None:
    pattern = (
        rf'workflow edition "{UNKNOWN_EDITION}" is unknown to this rlmesh build, '
        rf"which knows (?:[0-9.]+, )*{re.escape(EDITION)}; upgrade the rlmesh runtime"
    )
    with pytest.raises(ValueError, match=pattern):
        _ = resolve_workflow_edition(UNKNOWN_EDITION)


def test_a_server_built_inside_declaring_takes_its_declaration() -> None:
    assert declared_edition() is None
    with declaring(EDITION):
        assert declared_edition() == EDITION
        with declaring(None):
            assert declared_edition() is None
    assert declared_edition() is None


def test_a_factory_or_model_declares_its_edition_as_edition() -> None:
    import json

    import rlmesh

    class Factory(rlmesh.EnvFactory):
        edition = "2026.12"

        def make(self) -> object:
            raise NotImplementedError

    class Policy(rlmesh.Model):
        edition = "2026.12"

        def predict(self, observation: object) -> int:
            return 0

    for source, kind in ((Factory, "env"), (Policy, "model")):
        runtime = json.loads(rlmesh.describe_json(source, kind=kind))["runtime"]
        assert runtime["workflow_edition"] == "2026.12"


@pytest.mark.parametrize("base", [rlmesh.EnvFactory, rlmesh.Model])
def test_a_class_that_sets_the_old_name_is_told_the_new_one(base: type) -> None:
    with pytest.raises(
        ValueError, match=r"Old sets workflow_edition, which is now called edition"
    ):
        type("Old", (base,), {"workflow_edition": EDITION})


def test_a_subclass_overrides_its_base() -> None:
    from rlmesh._editions import edition_declared_by

    base = type(
        "Base",
        (rlmesh.EnvFactory,),
        {"edition": "2026.12", "make": lambda self: None},
    )
    sub = type("Sub", (base,), {"edition": "2027.06"})
    for source in (sub, sub()):
        with pytest.raises(ValueError, match=r"^Sub sets edition = '2027\.06'"):
            edition_declared_by(source)
    assert edition_declared_by(base) == "2026.12"


def test_an_unknown_edition_is_refused() -> None:
    import rlmesh

    class Factory(rlmesh.EnvFactory):
        edition = UNKNOWN_EDITION

        def make(self) -> object:
            raise NotImplementedError

    class Policy(rlmesh.Model):
        edition = UNKNOWN_EDITION

        def predict(self, observation: object) -> int:
            return 0

    for source, kind in ((Factory, "env"), (Policy, "model")):
        with pytest.raises(ValueError, match=UNKNOWN_EDITION):
            rlmesh.describe_json(source, kind=kind)


class _TinyEnv:
    def __init__(self) -> None:
        from rlmesh import spaces

        self.observation_space = spaces.Discrete(1)
        self.action_space = spaces.Discrete(1)

    def reset(
        self, *, seed: object = None, options: object = None
    ) -> tuple[int, dict[str, object]]:
        return 0, {}

    def step(self, action: object) -> tuple[int, float, bool, bool, dict[str, object]]:
        return 0, 1.0, True, False, {}

    def close(self) -> None:
        pass


def test_edition_on_a_type_rlmesh_does_not_own_counts_only_in_edition_shape() -> None:
    import rlmesh
    from rlmesh._editions import edition_declared_by

    class ThirdPartyPolicy:
        edition = "v2-large"

        def __call__(self, observation: object) -> int:
            return 0

    class DeluxeEnv(_TinyEnv):
        edition = "deluxe"

    class ShapedEnv(_TinyEnv):
        edition = UNKNOWN_EDITION

    class OldNameEnv(_TinyEnv):
        workflow_edition = EDITION

    assert (
        rlmesh.Model(ThirdPartyPolicy()).run(_TinyEnv(), episodes=1).num_episodes == 1
    )
    assert rlmesh.Model(lambda _obs: 0).run(DeluxeEnv(), episodes=1).num_episodes == 1
    assert edition_declared_by(DeluxeEnv) is None
    with pytest.raises(ValueError, match=r"ShapedEnv sets edition = .* rename it"):
        edition_declared_by(ShapedEnv)
    with pytest.raises(ValueError, match=UNKNOWN_EDITION):
        rlmesh.Model(lambda _obs: 0).run(ShapedEnv(), episodes=1)
    with pytest.raises(ValueError, match="OldNameEnv sets workflow_edition"):
        rlmesh.Model(lambda _obs: 0).run(OldNameEnv(), episodes=1)


def test_a_model_declaring_no_edition_runs_without_a_warning() -> None:
    import warnings

    class Authored(rlmesh.Model):
        def predict(self, observation: object) -> object:
            return 0

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        authored = Authored()
        try:
            assert authored.run(_TinyEnv()).num_episodes == 1
        finally:
            authored.close()
    assert [str(warning.message) for warning in caught] == []


def test_an_edition_on_an_instance_or_inside_a_gymnasium_wrapper_is_heard() -> None:
    import gymnasium

    class Declaring(_TinyEnv, gymnasium.Env[Any, Any]):
        def __init__(self) -> None:
            super().__init__()
            self.edition = UNKNOWN_EDITION

    class Factory(rlmesh.EnvFactory):
        def __init__(self) -> None:
            self.edition = UNKNOWN_EDITION  # pyright: ignore[reportAttributeAccessIssue]

        def make(self) -> object:
            raise AssertionError("made")

    wrapped = gymnasium.Wrapper(gymnasium.Wrapper(Declaring()))
    model = rlmesh.Model(lambda _obs: 0)
    for source in (Declaring(), wrapped, Factory()):
        with pytest.raises(
            ValueError,
            match=rf"^this .* sets edition = '{UNKNOWN_EDITION}'.* rename it",
        ):
            model.run(cast(Any, source), episodes=1)
    for served in (Declaring(), wrapped, [wrapped]):
        with pytest.raises(ValueError, match=UNKNOWN_EDITION):
            rlmesh.EnvServer(cast(Any, served), "127.0.0.1:0")


def test_an_edition_on_the_instance_of_a_model_or_policy_is_heard() -> None:
    class Policy:
        def __init__(self) -> None:
            self.edition = UNKNOWN_EDITION

        def __call__(self, observation: object) -> int:
            return 0

    class Loads(rlmesh.Model):
        def load(self) -> None:
            self.edition = UNKNOWN_EDITION  # pyright: ignore[reportAttributeAccessIssue]

        def predict(self, observation: object) -> int:
            return 0

    late = rlmesh.Model(lambda _obs: 0)
    late.edition = UNKNOWN_EDITION  # pyright: ignore[reportAttributeAccessIssue]
    overridden = rlmesh.Model(Policy())
    overridden.edition = "2098.01"  # pyright: ignore[reportAttributeAccessIssue]
    for model, said in (
        (rlmesh.Model(Policy()), r"Policy sets edition = '2099\.01'"),
        (Loads(), r"Loads sets edition = '2099\.01'"),
        (late, r"this Model sets edition = '2099\.01'"),
        (overridden, r"this Model sets edition = '2098\.01'"),
    ):
        with pytest.raises(ValueError, match=said):
            model.run(_TinyEnv(), episodes=1)
        with pytest.raises(ValueError, match=said):
            rlmesh.describe_json(model)


def test_an_edition_that_is_no_string_is_refused() -> None:
    with pytest.raises(
        TypeError, match=r"Factory sets edition = 2026\.12; it is a string"
    ):
        type("Factory", (rlmesh.EnvFactory,), {"edition": 2026.12})


def test_only_a_gymnasium_wrapper_is_looked_into_and_a_circle_ends() -> None:
    import gymnasium
    from rlmesh._editions import edition_declared_by

    class Simulator:
        edition = "2024.10"

    class Holds(_TinyEnv, gymnasium.Env[Any, Any]):
        def __init__(self, env: object = None) -> None:
            super().__init__()
            self.env = self if env is None else env

    assert edition_declared_by(Holds(Simulator())) is None
    assert rlmesh.Model(lambda _obs: 0).run(Holds(), episodes=1).num_episodes == 1
    circle = gymnasium.Wrapper(Holds())
    circle.env = circle
    assert edition_declared_by(circle) is None


def test_lanes_are_compared_by_the_edition_they_run_at(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import rlmesh._server

    declared, blank, silent = _TinyEnv(), _TinyEnv(), _TinyEnv()
    cast(Any, declared).edition = EDITION
    cast(Any, blank).edition = f" {EDITION} "
    lanes = cast(Any, [declared, blank, silent])
    rlmesh.EnvServer(lanes, "127.0.0.1:0").shutdown()
    monkeypatch.setattr(rlmesh._server, "resolve_workflow_edition", str)
    with pytest.raises(ValueError, match="lanes run at different editions"):
        rlmesh.EnvServer(lanes, "127.0.0.1:0")


def test_an_edition_changed_on_a_wrapped_policy_is_heard() -> None:
    class Policy:
        def __init__(self) -> None:
            self.edition: str | None = UNKNOWN_EDITION

        def predict(self, observation: object) -> int:
            return 0

    policy = Policy()
    model = rlmesh.Model(policy)
    policy.edition = "2098.01"
    with pytest.raises(ValueError, match=r"this .*Policy sets edition = '2098\.01'"):
        model.run(_TinyEnv(), episodes=1)
    for edition in (EDITION, None):
        policy.edition = edition
        assert model.run(_TinyEnv(), episodes=1).num_episodes == 1
    del policy.edition
    assert model.run(_TinyEnv(), episodes=1).num_episodes == 1
