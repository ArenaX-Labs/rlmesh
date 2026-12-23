"""Random evaluations, each compared with a plain loop over the same env and model.

A failure prints its case and the line that repeats it. ``RLMESH_PLAIN_LOOP=5000:1000`` plays the
1000 cases from 5000 on in every test, in place of the usual ones.

It does not see the rows in the recorder's ``trajectory.parquet``, which its Rust tests read.
"""

from __future__ import annotations

import copy
import json
import os
import random
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rlmesh
import rlmesh.numpy
from gymnasium import spaces
from gymnasium.vector import AutoresetMode, SyncVectorEnv
from live_support import served_model
from plain_loop import (
    DigestEnv,
    Episode,
    Policy,
    Step,
    answers,
    digest,
    fingerprint,
    plain_episode,
    plain_info,
    plain_vector,
    random_space,
)
from rlmesh.adapters import (
    Action,
    Actuator,
    Concat,
    EnvTags,
    Image,
    ImageTag,
    ModelSpec,
    Previous,
    State,
    StateTag,
    tag,
)

ANY_PORT = "127.0.0.1:0/env"


def cases(usual: int) -> pytest.MarkDecorator:
    first, _, count = os.environ.get("RLMESH_PLAIN_LOOP", f"0:{usual}").partition(":")
    return pytest.mark.parametrize("case", range(int(first), int(first) + int(count)))


@pytest.fixture
def r(case: int, request: pytest.FixtureRequest) -> random.Random:
    test = request.node.nodeid.partition("[")[0]
    print(f"to repeat it: RLMESH_PLAIN_LOOP={case}:1 uv run pytest {test}")
    return random.Random(f"{request.function.__name__} {case}")


@pytest.fixture
def opened() -> Iterator[ExitStack]:
    with ExitStack() as stack:
        yield stack


def served(opened: ExitStack, env: Any) -> str:
    server = rlmesh.EnvServer(env, ANY_PORT)
    server.start()
    opened.callback(server.shutdown)
    return server.address


def vector_of(envs: Sequence[Any]) -> Any:
    return SyncVectorEnv(
        [lambda env=env: env for env in envs], autoreset_mode=AutoresetMode.NEXT_STEP
    )


def rows_of(space: Any, batch: Any) -> list[Any]:
    """The lanes of a batched observation."""
    if isinstance(space, spaces.Dict):
        columns = {key: rows_of(child, batch[key]) for key, child in space.items()}
        lanes = zip(*columns.values(), strict=True)
        return [dict(zip(columns, lane, strict=True)) for lane in lanes]
    if isinstance(space, spaces.Tuple):
        return list(zip(*map(rows_of, space.spaces, batch), strict=True))
    return list(batch)


def stacked(space: Any, items: Sequence[Any]) -> Any:
    if isinstance(space, spaces.Dict):
        return {
            key: stacked(child, [item[key] for item in items])
            for key, child in space.items()
        }
    if isinstance(space, spaces.Tuple):
        return tuple(
            stacked(child, [item[part] for item in items])
            for part, child in enumerate(space.spaces)
        )
    return np.stack(items)


def zipped(space: Any, items: Sequence[Any]) -> Any:
    """The parts of ``items``, each a list."""
    if isinstance(space, spaces.Dict):
        return {
            key: zipped(child, [item[key] for item in items])
            for key, child in space.items()
        }
    if isinstance(space, spaces.Tuple):
        return tuple(map(zipped, space.spaces, zip(*items, strict=True)))
    return list(items)


def random_model(
    r: random.Random, observations: Any, actions: Any, length: int, corners: list[str]
) -> Any:
    """A model with one of ``corners``, which answers as :func:`answers`."""
    corner = r.choice(corners)
    ways: dict[str, Callable[[list[Any]], Any]] = {
        "an array": lambda items: stacked(actions, items),
        "a list": list,
        "parts": lambda items: zipped(actions, items),
    }
    if corner.endswith("batch") and not isinstance(actions, spaces.Tuple):
        ways["a tuple"] = tuple
    way = r.choice(list(ways))
    within = (
        r.choice(["an array", "a list"]) if way in ("a list", "a tuple") else "an array"
    )
    print(f"{corner}, written as {way} of {within}: {observations} -> {actions}")
    write, write_chunk = ways[way], ways[within]
    seen, drawn = copy.deepcopy(observations), copy.deepcopy(actions)

    def offered(observation: Any) -> list[Any]:
        return answers(drawn, fingerprint(seen, observation), length)

    corner_of: dict[str, Callable[[Any, Any], Any]] = {
        "predict": lambda _, one: offered(one)[0],
        "predict of a vector env": lambda _, batch: write(
            [offered(row)[0] for row in rows_of(seen, batch)]
        ),
        "predict_batch": lambda _, batch: write(
            [offered(row)[0] for row in rows_of(seen, batch)]
        ),
        "predict_chunk": lambda _, one: write(offered(one)),
        "predict_chunk_batch": lambda _, batch: write(
            [write_chunk(offered(row)) for row in rows_of(seen, batch)]
        ),
    }
    members = {corner.partition(" ")[0]: corner_of[corner]}
    return type("Digest", (rlmesh.numpy.Model,), members)()


def policy_of(observations: Any, actions: Any, length: int) -> Policy:
    seen, drawn = copy.deepcopy(observations), copy.deepcopy(actions)

    def policy(before: Sequence[Any], _: Sequence[Any]) -> list[Any]:
        return answers(drawn, fingerprint(seen, before[-1]), length)

    return policy


class Watch(rlmesh.RunHooks):
    def __init__(self, observations: Any, actions: Any) -> None:
        self.spaces = copy.deepcopy(observations), copy.deepcopy(actions)
        self.steps: defaultdict[int, list[Step]] = defaultdict(list)
        self.starts: list[tuple[int, int | None]] = []
        self.ends: list[rlmesh.EpisodeResult] = []

    def on_episode_start(self, *, episode: int, seed: int | None) -> None:
        self.starts.append((episode, seed))

    def on_step(self, event: rlmesh.StepEvent) -> None:
        observations, actions = self.spaces
        last = event.final_observation
        self.steps[event.episode].append(
            Step(
                fingerprint(observations, event.observation),
                fingerprint(actions, event.action),
                event.reward,
                event.terminated,
                event.truncated,
                plain_info(dict(event.info)),
                None if last is None else fingerprint(observations, last),
            )
        )

    def on_episode_end(self, result: rlmesh.EpisodeResult) -> None:
        self.ends.append(result)


def summary(episode: rlmesh.EpisodeResult) -> tuple[Any, ...]:
    return (
        episode.seed,
        episode.steps,
        episode.reward,
        episode.terminated,
        episode.truncated,
        episode.success,
        episode.end_reason,
    )


def agrees(
    episodes: Sequence[rlmesh.EpisodeResult],
    watch: Watch | None,
    wanted: list[Episode],
) -> None:
    assert [episode.index for episode in episodes] == list(range(len(wanted)))
    assert list(map(summary, episodes)) == [episode.summary for episode in wanted]
    if watch is None:
        return
    for index, episode in enumerate(wanted):
        assert watch.steps[index] == episode.steps, f"episode {index}"
    assert sorted(watch.ends, key=lambda end: end.index) == list(episodes)


def played_only(envs: Sequence[DigestEnv], wanted: list[Episode]) -> None:
    """The envs took the actions of these episodes, and no other."""

    def taken(episodes: Sequence[Episode]) -> list[str]:
        return sorted(
            repr((one.seed, [step.action for step in one.steps])) for one in episodes
        )

    played = [episode for env in envs for episode in env.episodes]
    assert taken(played) == taken(wanted)


def short_clock(r: random.Random, length: int) -> tuple[int, int]:
    """A clock that asks for more actions than the chunk has, so the run replans early."""
    replan_every = r.randint(length, length + 2)
    return replan_every, min(r.choice([0, 1, 2]), length - 1)


def random_clock(r: random.Random, length: int) -> tuple[int, int]:
    replan_every = r.randint(1, length)
    spare = length - replan_every if length > 1 else 1
    return replan_every, min(r.choice([0, 0, 1, 2]), replan_every, spare)


@pytest.mark.filterwarnings("ignore:the model returned:RuntimeWarning")
@cases(130)
def test_run(r: random.Random, case: int, opened: ExitStack) -> None:
    observations = random_space(r, action=False)
    actions = random_space(r, action=True)
    length = r.choice([1, 1, 2, 3, 5])
    where = r.choice(["here", "served", "copies"])
    lanes = r.randint(2, 4) if where == "copies" else 1
    corners = ["predict", "predict_batch"]
    if length > 1:
        corners = ["predict_chunk", "predict_chunk_batch"]
    model = random_model(r, observations, actions, length, corners)
    pick_clock = short_clock if length > 1 and r.random() < 0.2 else random_clock
    replan_every, latency = pick_clock(r, length)
    cap = r.choice([None, None, 1, 3, 6])
    seeds = r.sample(range(1000), r.randint(1, 8))
    options: dict[str, Any] = {
        "salt": case,
        "longest": r.choice([1, 4, 9, 20]),
        "reuses": r.random() < 0.3,
    }
    model_served = r.random() < 0.25
    print(
        f"{where=} {lanes=} {length=} {replan_every=} {latency=} {cap=} {seeds=} {model_served=}"
    )

    envs = [DigestEnv(observations, actions, **options) for _ in range(lanes)]
    target: Any = envs[0]
    if where != "here":
        target = served(opened, envs if lanes > 1 else envs[0])
    runner = model
    if model_served:
        runner = rlmesh.numpy.Model(opened.enter_context(served_model(model)))
    # Without a hook the env sends only the observations that the model reads.
    watch = Watch(observations, actions) if r.random() < 0.5 else None
    result = runner.run(
        target,
        seeds=seeds,
        max_episode_steps=cap,
        clock=rlmesh.Clock.stepped(replan_every=replan_every, latency=latency),
        hooks=watch,
    )
    plain = DigestEnv(observations, actions, **options)
    policy = policy_of(observations, actions, length)
    wanted = [
        plain_episode(
            plain, seed, policy, cap=cap, replan_every=replan_every, latency=latency
        )
        for seed in seeds
    ]
    agrees(result.episodes, watch, wanted)
    played_only(envs, wanted)


@cases(25)
def test_copies_that_share_a_call(
    r: random.Random, case: int, opened: ExitStack
) -> None:
    """Copies end at different times, so the number of rows in a shared call keeps changing."""
    observations = random_space(r, action=False)
    actions = spaces.Tuple(
        [random_space(r, action=True) for _ in range(r.randint(1, 3))]
    )
    lanes = r.randint(3, 5)
    seeds = r.sample(range(1000), 3 * lanes)
    print(f"{lanes=} {seeds=}")
    model = random_model(r, observations, actions, 1, ["predict_batch"])
    envs = [DigestEnv(observations, actions, salt=case) for _ in range(lanes)]
    watch = Watch(observations, actions)
    result = model.run(served(opened, envs), seeds=seeds, hooks=watch)
    plain = DigestEnv(observations, actions, salt=case)
    policy = policy_of(observations, actions, 1)
    wanted = [plain_episode(plain, seed, policy) for seed in seeds]
    agrees(result.episodes, watch, wanted)
    played_only(envs, wanted)


def holds_tuple(space: Any) -> bool:
    if isinstance(space, spaces.Dict):
        return any(map(holds_tuple, space.values()))
    return isinstance(space, spaces.Tuple)


def resized(space: Any, value: Any, more: bool) -> Any:
    """``value`` with a part too many, or one too few, in each innermost Tuple."""
    if isinstance(space, spaces.Dict):
        return {key: resized(of, value[key], more) for key, of in space.items()}
    if not isinstance(space, spaces.Tuple):
        return value
    if any(map(holds_tuple, space.spaces)):
        return tuple(
            resized(of, part, more)
            for of, part in zip(space.spaces, value, strict=True)
        )
    return (*value, value[0]) if more else value[:-1]


@cases(80)
def test_an_action_with_another_number_of_parts_is_refused(
    r: random.Random, case: int
) -> None:
    observations = spaces.Discrete(3)
    actions = random_space(r, action=True)
    while not holds_tuple(actions):
        actions = random_space(r, action=True)
    corner = r.choice(["predict", "predict_batch", "predict_chunk"])
    count, more = r.randint(2, 4), r.random() < 0.5
    answer = answers(actions, case, count)
    wrong = r.randrange(count)
    answer[wrong] = resized(actions, answer[wrong], more)
    print(f"{corner}, {count=} {wrong=} {more=}: {actions}")

    members = {corner: lambda *_: answer}
    model = type("Resized", (rlmesh.numpy.Model,), members)()
    chunk = corner == "predict_chunk"
    envs = [
        DigestEnv(observations, actions, salt=case)
        for _ in range(1 if chunk else count)
    ]
    clock = rlmesh.Clock.stepped(replan_every=count if chunk else 1)
    with pytest.raises(Exception, match="Tuple space"):
        model.run(envs[0] if chunk else vector_of(envs), episodes=1, clock=clock)
    assert not any(episode.steps for env in envs for episode in env.episodes)


@cases(60)
def test_bind(r: random.Random, case: int) -> None:
    observations = random_space(r, action=False)
    actions = random_space(r, action=True)
    length = r.choice([1, 1, 3, 5])
    corners = ["predict", "predict_batch"] if length == 1 else ["predict_chunk_batch"]
    model = random_model(r, observations, actions, length, corners)
    replan_every = r.randint(1, length)
    seeds = r.sample(range(1000), r.randint(1, 6))
    print(f"{length=} {replan_every=} {seeds=}")

    env = DigestEnv(observations, actions, salt=case)
    plain = DigestEnv(observations, actions, salt=case)
    policy = policy_of(observations, actions, length)
    wanted = [
        plain_episode(plain, seed, policy, replan_every=replan_every) for seed in seeds
    ]
    watch = Watch(observations, actions)
    with model.bind(env, hooks=watch, replan_every=replan_every) as binding:
        for episode in wanted:
            seen, _ = binding.reset(seed=episode.seed)
            for step in episode.steps:
                assert fingerprint(plain.observation_space, seen) == step.observation
                seen, reward, terminated, truncated, info = binding.step()
                got = (reward, terminated, truncated, plain_info(info))
                assert got == (step.reward, step.terminated, step.truncated, step.info)
                assert bool(info["near"]) == step.info["near"]
            assert binding.done
    agrees(watch.ends, watch, wanted)
    played_only([env], wanted)


@cases(60)
def test_vector_env(r: random.Random, case: int, opened: ExitStack) -> None:
    observations = random_space(r, action=False)
    actions = random_space(r, action=True)
    lanes = r.randint(2, 4)
    corners = ["predict of a vector env", "predict_batch"]
    model = random_model(r, observations, actions, 1, corners)
    episodes = r.randint(1, 9)
    remote = r.random() < 0.4
    print(f"{lanes=} {episodes=} {remote=}")

    def make() -> list[DigestEnv]:
        return [
            DigestEnv(observations, actions, salt=(case, lane)) for lane in range(lanes)
        ]

    vector = vector_of(make())
    target = served(opened, vector) if remote else vector
    watch = Watch(observations, actions)
    result = model.run(target, episodes=episodes, hooks=watch)
    agrees(
        result.episodes,
        watch,
        plain_vector(make(), policy_of(observations, actions, 1), episodes),
    )


@cases(40)
def test_chunks_on_a_vector_env(r: random.Random, case: int) -> None:
    """Each action is action ``k`` of the chunk for its own episode's observation ``k`` ticks before.

    That is less than the plain loop says: when a lane restarts within a chunk is not compared.
    """
    observations = spaces.Box(-1.0, 1.0, (3,), np.float32)
    actions = spaces.Box(-1.0, 1.0, (r.randint(1, 4),), np.float32)
    lanes, length = r.randint(2, 4), r.randint(2, 8)
    model = random_model(r, observations, actions, length, ["predict_chunk_batch"])
    replan_every, latency = random_clock(r, length)
    episodes = r.randint(1, 8)
    print(f"{lanes=} {length=} {replan_every=} {latency=} {episodes=}")

    envs = [
        DigestEnv(observations, actions, salt=(case, lane), longest=20)
        for lane in range(lanes)
    ]
    watch = Watch(observations, actions)
    clock = rlmesh.Clock.stepped(replan_every=replan_every, latency=latency)
    result = model.run(vector_of(envs), episodes=episodes, clock=clock, hooks=watch)
    assert [episode.index for episode in result.episodes] == list(range(episodes))
    played = [episode.steps for env in envs for episode in env.episodes]
    for index, episode in enumerate(result.episodes):
        steps = watch.steps[index]
        assert steps in played
        assert summary(episode) == Episode(None, steps).summary
        ages: list[int] = []
        for tick, step in enumerate(steps):
            chunks = (
                answers(actions, steps[tick - age].observation, length)[age]
                for age in range(min(tick + 1, length))
            )
            taken = [fingerprint(actions, action) for action in chunks]
            assert step.action in taken, f"episode {index}, tick {tick}, ages {ages}"
            ages.append(taken.index(step.action))
        right_ages(ages, replan_every, latency)


def right_ages(ages: list[int], replan_every: int, latency: int) -> None:
    """How many ticks before each action its chunk's observation was, on a vector env.

    A chunk starts ``latency`` ticks late, except where an episode is too young for that.
    """
    assert ages[0] == 0 and max(ages) < replan_every + latency
    for tick, (before, age) in enumerate(pairwise(ages), 1):
        if age != before + 1:
            young = tick < latency + replan_every
            assert age <= latency if young else age == latency, ages


END = -1  # the tick of a plan's StopRun from on_episode_end


class Ends(Watch):
    """Ends episodes and runs where ``plan`` says so, by seed and tick."""

    def __init__(self, name: str, plan: dict[Any, Any], *of: Any) -> None:
        super().__init__(*of)
        self.name, self.plan = name, plan
        self.heard: list[Any] = []

    def signal(self, seed: int | None, tick: int) -> None:
        self.heard.append((seed, tick))
        if signal := self.plan.get((seed, tick)):
            raise signal(self.name)

    def on_episode_start(self, *, episode: int, seed: int | None) -> None:
        super().on_episode_start(episode=episode, seed=seed)
        self.signal(seed, 0)

    def on_step(self, event: rlmesh.StepEvent) -> None:
        super().on_step(event)
        self.signal(event.seed, event.step + 1)

    def on_episode_end(self, result: rlmesh.EpisodeResult) -> None:
        super().on_episode_end(result)
        self.signal(result.seed, END)


@cases(60)
def test_hooks_that_end_episodes_and_runs(
    r: random.Random, case: int, opened: ExitStack
) -> None:
    observations = random_space(r, action=False)
    actions = spaces.Discrete(5)
    lanes = r.choice([1, 1, 3])
    seeds = list(range(r.randint(1, 7)))
    signals = [rlmesh.EndEpisode, rlmesh.EndEpisode, rlmesh.StopRun]
    plans = [
        {
            (r.choice(seeds), r.randint(0, 5)): r.choice(signals)
            for _ in range(r.randint(0, 2))
        }
        for _ in range(3)
    ]
    if r.random() < 0.3:
        r.choice(plans)[r.choice(seeds), END] = rlmesh.StopRun
    length = r.choice([1, 1, 4, 6])
    replan_every, latency = random_clock(r, length) if length > 1 else (1, 0)
    print(f"{lanes=} {seeds=} {plans=} {length=} {replan_every=} {latency=}")
    hooks = [
        Ends(f"hook {n}", plan, observations, actions) for n, plan in enumerate(plans)
    ]
    corner = "predict_chunk" if length > 1 else "predict"
    model = random_model(r, observations, actions, length, [corner])
    envs = [DigestEnv(observations, actions, salt=case) for _ in range(lanes)]
    target = envs[0]
    if lanes > 1 or r.random() < 0.5:
        target = served(opened, envs if lanes > 1 else envs[0])
    clock = rlmesh.Clock.stepped(replan_every=replan_every, latency=latency)
    result = model.run(target, seeds=seeds, clock=clock, hooks=hooks)

    for hook in hooks[1:]:
        assert hook.heard == hooks[0].heard
        assert (hook.steps, hook.ends) == (hooks[0].steps, hooks[0].ends)
    assert sorted(hooks[0].ends, key=lambda end: end.index) == list(result.episodes)

    def ends(seed: int | None, tick: int) -> str | None:
        asked = [(plan.get((seed, tick)), f"hook {n}") for n, plan in enumerate(plans)]
        stops = [name for signal, name in asked if signal is rlmesh.StopRun]
        return next(iter([*stops, *(name for signal, name in asked if signal)]), None)

    def stops(episode: Episode) -> bool:
        last = (episode.seed, len(episode.steps)), (episode.seed, END)
        return any(plan.get(at) is rlmesh.StopRun for plan in plans for at in last)

    plain = DigestEnv(observations, actions, salt=case)
    policy = policy_of(observations, actions, length)
    whole = [
        plain_episode(
            plain, seed, policy, replan_every=replan_every, latency=latency, ends=ends
        )
        for seed in seeds
    ]
    stopping = [index for index, episode in enumerate(whole) if stops(episode)]
    if lanes == 1 or not stopping:
        wanted = whole[: stopping[0] + 1] if stopping else whole
        assert (result.stop_reason is not None) == bool(stopping)
        agrees(result.episodes, hooks[0], wanted)
        return
    # Which lane stops the run depends on timing: each episode is played as far as the run went.
    for episode in result.episodes:
        steps, full = hooks[0].steps[episode.index], whole[episode.index]
        if (episode.steps, episode.end_reason) == (len(full.steps), full.reason):
            assert summary(episode) == full.summary and steps == full.steps
        else:
            assert episode.truncated and episode.end_reason == result.stop_reason
            assert [s.action for s in steps] == [
                s.action for s in full.steps[: len(steps)]
            ]


@cases(25)
def test_run_routes(r: random.Random, case: int, opened: ExitStack) -> None:
    observations = random_space(r, action=False)
    actions = random_space(r, action=True)
    model = random_model(r, observations, actions, 1, ["predict"])
    routes = r.randint(1, 3)
    seeds = r.sample(range(1000), r.randint(routes, 8))
    cap = r.choice([None, 3])
    print(f"{routes=} {seeds=} {cap=}")

    envs = [DigestEnv(observations, actions, salt=case) for _ in range(routes)]
    targets: list[Any] = [
        served(opened, env) if r.random() < 0.5 else env for env in envs
    ]
    runner = rlmesh.numpy.Model(opened.enter_context(served_model(model)))
    results = runner.run_routes(targets, seeds=seeds, max_episode_steps=cap)
    plain = DigestEnv(observations, actions, salt=case)
    policy = policy_of(observations, actions, 1)
    wanted = [plain_episode(plain, seed, policy, cap=cap) for seed in seeds]
    for result in results:
        if isinstance(result, Exception):
            raise result
    episodes = [episode for result in results for episode in result.episodes]
    assert [episode.trial for episode in episodes] == list(range(len(seeds)))
    assert list(map(summary, episodes)) == [episode.summary for episode in wanted]
    played_only(envs, wanted)


CAMERA_AND_ARM = spaces.Dict(
    {
        "camera": spaces.Box(0, 255, (4, 5, 3), np.uint8),
        "joints": spaces.Box(-3.0, 3.0, (4,), np.float32),
    }
)
ARM = Action(Actuator("action/joint_pos", 4), Actuator("action/gripper", 1))
TAGS = EnvTags(
    observation={
        "camera": ImageTag("image/primary"),
        "joints": StateTag("proprio/joint_pos"),
    },
    action=ARM,
)


class Seen(rlmesh.RunHooks):
    """The observations and the actions of each episode, as they are."""

    def __init__(self) -> None:
        self.steps: dict[int, tuple[list[Any], list[Any]]] = defaultdict(
            lambda: ([], [])
        )

    def on_step(self, event: rlmesh.StepEvent) -> None:
        observations, actions = self.steps[event.episode]
        observations.append(copy.deepcopy(event.observation))
        actions.append(np.array(event.action))


@cases(60)
def test_a_model_that_reads_history(
    r: random.Random, case: int, opened: ExitStack
) -> None:
    actions = spaces.Box(-3.0, 3.0, (5,), np.float32)
    depth, stride = r.randint(1, 4), r.randint(1, 2)
    length = r.choice([1, 2, 4, 6])
    replan_every = r.randint(1, length)
    latency = min(r.choice([0, 0, 1, 2]), length - replan_every, replan_every - 1)
    where = r.choice(["here", "copies", "vector env", "bind"])
    batched = where == "vector env" or r.random() < 0.5
    seeds = r.sample(range(1000), r.randint(1, 6))
    if where == "vector env":
        latency = min(latency, 2)
    if where == "bind":
        latency = 0
    print(f"{where=} {depth=} {stride=} {length=} {replan_every=} {latency=} {seeds=}")

    def offered(frames: Any, state: Any) -> list[Any]:
        drawn = copy.deepcopy(actions)
        parts = np.asarray(frames).tobytes(), np.asarray(state, np.float32).tobytes()
        return answers(drawn, digest(*parts), length)

    def predict(_: Any, given: Any) -> Any:
        if not batched:
            chunk = np.stack(offered(given["frames"], given["state"]))
            return chunk if length > 1 else chunk[0]
        lanes = zip(given["frames"], given["state"], strict=True)
        chunks = np.stack([offered(*lane) for lane in lanes])
        return chunks if length > 1 else chunks[:, 0]

    corner = "predict" + "_chunk" * (length > 1) + "_batch" * batched
    frames = (
        Image("image/primary", stack=depth, stride=stride)
        if depth > 1
        else Image("image/primary")
    )
    previous = Previous("action/joint_pos", fill=0.25)
    state = Concat(State("proprio/joint_pos"), previous)
    spec = ModelSpec(input={"frames": frames, "state": state}, output=ARM)
    model = type("Reads", (rlmesh.numpy.Model,), {corner: predict, "spec": spec})()

    def policy(before: Sequence[Any], taken: Sequence[Any]) -> list[Any]:
        now = len(before) - 1
        images = [
            before[max(0, now - back * stride)]["camera"]
            for back in reversed(range(depth))
        ]
        last = taken[-1][:4] if taken else np.full(4, 0.25, np.float32)
        joined = np.concatenate([before[-1]["joints"], last])
        return offered(np.stack(images) if depth > 1 else images[0], joined)

    def is_action(before: list[Any], taken: list[Any], tick: int, age: int) -> bool:
        start = tick - age
        chunk = policy(before[: start + 1], taken[:start])
        return np.array_equal(chunk[age], taken[tick])

    def make(salt: object) -> DigestEnv:
        return DigestEnv(CAMERA_AND_ARM, actions, salt=salt, longest=20)

    clock = rlmesh.Clock.stepped(replan_every=replan_every, latency=latency)
    plain = make(case)
    wanted = [
        plain_episode(plain, seed, policy, replan_every=replan_every, latency=latency)
        for seed in seeds
    ]
    if where == "vector env":
        vector = tag(
            vector_of([make((case, lane)) for lane in range(3)]), TAGS, validate=False
        )
        seen = Seen()
        result = model.run(vector, episodes=len(seeds), clock=clock, hooks=seen)
        episodes = result.episodes
        assert [episode.index for episode in episodes] == list(range(len(seeds)))
        if length > 1:
            for episode in episodes:
                before, taken = seen.steps[episode.index]
                assert len(taken) == episode.steps
                ages = [
                    next(
                        age
                        for age in range(min(tick + 1, length))
                        if is_action(before, taken, tick, age)
                    )
                    for tick in range(len(taken))
                ]
                right_ages(ages, replan_every, latency)
            return
        wanted = plain_vector(
            [make((case, lane)) for lane in range(3)], policy, len(seeds)
        )
    elif where == "bind":
        watch = Watch(CAMERA_AND_ARM, actions)
        env = tag(make(case), TAGS)
        with model.bind(env, hooks=watch, replan_every=replan_every) as binding:
            for seed in seeds:
                binding.reset(seed=seed)
                while not binding.done:
                    binding.step()
        episodes = watch.ends
    else:
        envs = [tag(make(case), TAGS) for _ in range(3 if where == "copies" else 1)]
        target: Any = served(opened, envs) if where == "copies" else envs[0]
        episodes = model.run(target, seeds=seeds, clock=clock).episodes
    assert list(map(summary, episodes)) == [episode.summary for episode in wanted]


def by_index(episode: rlmesh.EpisodeResult) -> int:
    return episode.index


class Breaks(DigestEnv):
    """Raises from the step ``at``, a seed and a tick."""

    at: tuple[int, int] | None = None

    def step(self, action: Any) -> Any:
        episode = self.episodes[-1]
        if self.at == (episode.seed, len(episode.steps)):
            raise RuntimeError("enough")
        return super().step(action)


@cases(60)
def test_the_recorders_files(
    r: random.Random,
    case: int,
    opened: ExitStack,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What a bundle holds of one run or two, also when the first one fails half way."""
    monkeypatch.chdir(tmp_path)
    observations = random_space(r, action=False)
    actions = random_space(r, action=True)
    model = random_model(r, observations, actions, 1, ["predict"])
    lanes, runs = r.choice([1, 2, 4]), r.randint(1, 2)
    fails = r.choice([None, "a hook", "the env"]) if runs == 2 else None
    seeds = r.sample(range(1000), r.randint(6, 12) if fails else r.randint(runs, 8))
    ticks = [END, 1, 2] if fails == "a hook" else [1, 1, 2, 3]
    at = r.choice(seeds[::runs][-2:]), r.choice(ticks)
    recorded_first = r.random() < 0.5
    print(f"{lanes=} {runs=} {seeds=} {fails=} {at=} {recorded_first=}")

    recorder = rlmesh.Recorder()
    tree = recorder.record(model="tree", env="e")
    flat = recorder.capture(model="flat", env="e", cameras=[])
    stop = r.choice([None, r.choice(seeds)])
    kept_of: list[list[rlmesh.EpisodeResult]] = []
    for run in range(runs):
        envs = [
            Breaks(observations, actions, salt=case, videos=Path())
            for _ in range(lanes)
        ]
        plan: dict[Any, Any] = {(stop, 1): rlmesh.EndEpisode}
        if run == 0 and fails == "a hook":
            plan[at] = RuntimeError
        for env in envs:
            env.at = at if run == 0 and fails == "the env" else None
        ends = Ends("enough", plan, observations, actions)
        target = served(opened, envs) if lanes > 1 else envs[0]
        hooks = [tree, flat, ends] if recorded_first else [ends, tree, flat]
        try:
            result = model.run(target, seeds=seeds[run::runs], hooks=hooks)
        except Exception as error:
            assert run == 0 and fails and "enough" in str(error)
            if at[1] == END and not recorded_first:
                ends.ends.pop()  # the recorder has not heard of its end
            print(f"the first run failed after {len(ends.ends)} episodes")
        else:
            assert sorted(ends.ends, key=by_index) == list(result.episodes)
        kept_of.append(sorted(ends.ends, key=by_index))
    ordered = [episode for episodes in kept_of for episode in episodes]
    root = recorder.export(tmp_path / "bundle")
    recorder.close()

    workloads = json.loads((root / "result.json").read_text())["workloads"]
    assert len(workloads) == 2
    for workload in workloads:
        kept = [
            tuple(one[key] for key in ("seed", "steps", "reward", "success"))
            for one in workload["episodes"]
        ]
        assert kept == [(e.seed, e.steps, e.reward, e.success) for e in ordered]
        numbers = [one["index"] for one in workload["episodes"]]
        assert numbers == sorted(set(numbers))
        for episodes in kept_of:
            shifts = {numbers.pop(0) - episode.index for episode in episodes}
            assert len(shifts) <= 1, shifts
        for one in workload["episodes"]:
            videos = [root / media["path"] for media in one.get("media", [])]
            named = [str(one["seed"])] if one["steps"] else []
            assert [video.read_text() for video in videos] == named
    folders = sorted((root / workloads[0]["artifactRoot"] / "episodes").iterdir())
    written = [json.loads((one / "episode.json").read_text()) for one in folders]
    verdicts = {None: "unknown", True: "success", False: "failure"}
    assert [
        (one["seed"], one["steps"], one["reward"], one["verdict"]) for one in written
    ] == [(e.seed, e.steps, e.reward, verdicts[e.success]) for e in ordered]
    assert all((one / "trajectory.parquet").stat().st_size for one in folders)

    loaded = rlmesh.RunResult.load(result.save(tmp_path / "saved"))
    assert list(map(summary, loaded.episodes)) == list(map(summary, result.episodes))
    overall = rlmesh.EvalReport.load(root).to_dict()["models"]
    won = sum(episode.success is True for episode in ordered)
    for one in overall:
        assert (one["overall"]["episodes"], one["overall"]["successes"]) == (
            len(ordered),
            won,
        )
