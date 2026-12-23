from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest
import rlmesh
from rlmesh._models._episodes import (
    EPISODE_STATE_CAPACITY,
    EpisodeStore,
    episode_capacity,
)
from rlmesh._models.base import accepts_episode_id
from rlmesh.numpy import Model


def raw(episode_id: str = "ep", seed: int | None = 7) -> dict[str, Any]:
    return {"episode_id": episode_id, "episode_seed": seed}


@pytest.mark.parametrize(
    ("seed", "predict_seeds"),
    [
        pytest.param(
            7, [rlmesh.predict_seed(7, 0), rlmesh.predict_seed(7, 1)], id="seeded"
        ),
        pytest.param(None, [None, None], id="unseeded-leaves-predict-seed-none"),
    ],
)
def test_store_counts_predicts_and_derives_a_seed_per_predict(
    seed: int | None, predict_seeds: list[int | None]
) -> None:
    store = EpisodeStore()

    first = store.context(raw(seed=seed))
    second = store.context(raw(seed=seed))

    assert first["predict_index"] == 0
    assert second["predict_index"] == 1
    assert [first["predict_seed"], second["predict_seed"]] == predict_seeds
    assert rlmesh.predict_seed(7, 0) != rlmesh.predict_seed(7, 1)


def test_store_keys_state_by_episode_and_hands_the_same_dict_back() -> None:
    store = EpisodeStore()

    store.context(raw("a"))["state"]["plan"] = [1, 2]
    other = store.context(raw("b"))["state"]

    assert store.context(raw("a"))["state"] == {"plan": [1, 2]}
    assert other == {}
    assert len(store) == 2


def test_store_gives_an_anonymous_row_a_throwaway_context() -> None:
    store = EpisodeStore()

    context = store.context(raw(episode_id="", seed=None))

    assert context == {
        "episode_id": "",
        "episode_seed": None,
        "predict_index": 0,
        "predict_seed": None,
        "state": {},
        "observation_space": None,
        "action_space": None,
    }
    assert len(store) == 0


def test_store_end_drops_the_entry_and_fires_the_hook() -> None:
    ended: list[str] = []
    store = EpisodeStore(ended.append)

    store.context(raw("a"))["state"]["plan"] = 1
    store.end("a")

    assert ended == ["a"]
    assert len(store) == 0
    assert store.context(raw("a"))["state"] == {}


def test_store_keeps_every_live_episode_past_the_old_eviction_cap() -> None:
    ended: list[str] = []
    store = EpisodeStore(ended.append)
    ids = [f"live-{i}" for i in range(4800)]

    for episode_id in ids:
        store.context(raw(episode_id, seed=None))["state"]["sentinel"] = True
    second = [store.context(raw(episode_id, seed=None)) for episode_id in ids]

    assert all(context["state"].get("sentinel") for context in second)
    assert all(context["predict_index"] == 1 for context in second)
    assert ended == []
    assert len(store) == 4800
    store.end("live-7")
    assert ended == ["live-7"]
    assert len(store) == 4799


def test_store_refuses_a_new_episode_at_capacity_instead_of_evicting() -> None:
    ended: list[str] = []
    store = EpisodeStore(ended.append, capacity=2)

    store.context(raw("a"))["state"]["plan"] = 1
    store.context(raw("b"))
    with pytest.raises(RuntimeError, match="RLMESH_EPISODE_CAPACITY"):
        store.context(raw("c"))

    assert ended == []
    revisit = store.context(raw("a"))
    assert revisit["state"] == {"plan": 1}
    assert revisit["predict_index"] == 1
    store.end("a")
    assert store.context(raw("c"))["predict_index"] == 0


def test_store_capacity_reads_the_env_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RLMESH_EPISODE_CAPACITY", "3")
    store = EpisodeStore()
    for episode_id in "abc":
        store.context(raw(episode_id))
    with pytest.raises(RuntimeError, match="already tracks 3 live episodes"):
        store.context(raw("d"))
    monkeypatch.setenv("RLMESH_EPISODE_CAPACITY", "not a number")
    assert episode_capacity() == EPISODE_STATE_CAPACITY


def test_accepts_episode_id_reads_the_hook_signature() -> None:
    assert not accepts_episode_id(lambda: None)
    assert accepts_episode_id(lambda _episode_id: None)
    assert accepts_episode_id(lambda *_args: None)
    assert not accepts_episode_id(lambda *, keyword=None: None)


def test_zero_argument_on_episode_end_still_fires() -> None:
    calls: list[int] = []

    class Policy(Model):
        def predict(self, observation: Any) -> Any:
            return 0

        def on_episode_end(self) -> None:
            calls.append(1)

    policy = Policy()
    policy._on_episode_end("ep-1")

    assert calls == [1]


def test_on_episode_end_taking_an_episode_id_receives_it() -> None:
    ended: list[str] = []

    class Policy(Model):
        def predict(self, observation: Any) -> Any:
            return 0

        def on_episode_end(self, episode_id: str = "") -> None:
            ended.append(episode_id)

    policy = Policy()
    policy._on_episode_end("ep-1")

    assert ended == ["ep-1"]


def test_episode_end_drops_the_store_entry_for_that_episode() -> None:
    class Policy(Model):
        def predict(self, observation: Any, context: Any) -> Any:
            context["state"]["seen"] = context["predict_index"]
            return 0

        def on_episode_end(self, episode_id: str = "") -> None:
            pass

    model = Policy()
    cast("Any", model._raw_predict)(np.zeros(2), raw("ep-1"))
    assert len(model._episode_store) == 1
    model._on_episode_end("ep-1")
    assert len(model._episode_store) == 0


def test_chunk_batch_corner_receives_a_context_per_row() -> None:
    rows: list[Any] = []

    class Policy(Model):
        def predict_chunk_batch(
            self, observations: Any, horizon: int, context: Any
        ) -> Any:
            rows.append(context)
            n = observations["x"].shape[0]
            return np.zeros((n, horizon, 2), dtype=np.float32)

    model = Policy()
    contexts = [raw("a", 1), raw("b", 2)]
    cast("Any", model._raw_predict_chunk_batch)({"x": np.zeros((2, 3))}, 4, contexts)

    assert [row["episode_id"] for row in rows[0]] == ["a", "b"]
    assert [row["predict_seed"] for row in rows[0]] == [
        rlmesh.predict_seed(1, 0),
        rlmesh.predict_seed(2, 0),
    ]


def test_derived_single_lane_corner_hands_down_a_one_element_list() -> None:
    rows: list[Any] = []

    class Policy(Model):
        def predict_chunk_batch(
            self, observations: Any, horizon: int, context: Any
        ) -> Any:
            rows.append(context)
            n = observations["x"].shape[0]
            return np.zeros((n, horizon, 2), dtype=np.float32)

    model = Policy()
    cast("Any", model._raw_predict_chunk)({"x": np.zeros(3)}, 4, raw("a", 1))
    cast("Any", model._raw_predict)({"x": np.zeros(3)}, raw("a", 1))

    assert [len(batch) for batch in rows] == [1, 1]
    assert [batch[0]["episode_id"] for batch in rows] == ["a", "a"]
    assert [batch[0]["predict_index"] for batch in rows] == [0, 1]


def test_a_corner_that_never_asked_for_a_context_is_left_alone() -> None:
    class Policy(Model):
        def predict(self, observation: Any) -> Any:
            return np.zeros(2, dtype=np.float32)

    model = Policy()
    model._raw_predict(np.zeros(3))

    assert len(model._episode_store) == 0


def test_chunk_corner_without_a_horizon_keeps_its_context() -> None:
    seen: list[Any] = []

    class Policy(Model):
        def predict_chunk(self, observation: Any, context: Any) -> Any:
            seen.append(context)
            return np.zeros((3, 2), dtype=np.float32)

    model = Policy()
    cast("Any", model._raw_predict_chunk)(np.zeros(3), 4, raw("a", 5))

    assert seen[0]["episode_id"] == "a"
    assert seen[0]["predict_seed"] == rlmesh.predict_seed(5, 0)


class _Env:
    def __init__(self) -> None:
        from rlmesh import spaces

        self.observation_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
        self.action_space = spaces.Discrete(5)
        self._t = 0

    def reset(self, *, seed: object = None, options: object = None) -> Any:
        _ = (seed, options)
        self._t = 0
        return np.zeros(3, dtype=np.float32), {}

    def step(self, action: object) -> Any:
        _ = action
        self._t += 1
        return np.zeros(3, dtype=np.float32), 0.0, self._t >= 2, False, {}

    def close(self) -> None:
        pass


@pytest.mark.parametrize("chunked", [False, True])
def test_an_adapterless_model_reads_its_envs_spaces_from_the_context(
    chunked: bool,
) -> None:
    from rlmesh import spaces

    seen: list[tuple[object, object]] = []

    class Sampler(Model):
        spec = rlmesh.NO_ADAPTER

        def predict(self, observation: Any, context: Any) -> Any:
            seen.append((context["observation_space"], context["action_space"]))
            return context["action_space"].sample()

        if chunked:

            def predict_chunk(self, observation: Any, context: Any) -> Any:
                seen.append((context["observation_space"], context["action_space"]))
                return np.asarray([context["action_space"].sample()] * 2)

    result = Sampler().run(
        _Env(),
        seeds=[0],
        clock=rlmesh.Clock.stepped(replan_every=2) if chunked else None,
    )
    assert result.episodes
    assert seen
    for observation_space, action_space in seen:
        assert isinstance(action_space, spaces.Discrete)
        assert action_space.n == 5
        assert isinstance(observation_space, spaces.Box)
        assert tuple(observation_space.shape) == (3,)
    assert len({id(action) for _, action in seen}) == 1
    model = Sampler()
    assert model._episode_store.context(raw())["action_space"] is None  # pyright: ignore[reportPrivateUsage]
