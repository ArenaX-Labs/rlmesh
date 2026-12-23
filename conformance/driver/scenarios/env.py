"""Scenarios of the env area: writing and serving environments."""

from __future__ import annotations

import re
import signal
from typing import Any

import numpy as np

from .. import reference as ref
from ..scenario import Trial, scenario
from .common import BOX3, DISCRETE, action, episode, observation, reset_seed, script

UNKNOWN_ID = "UnknownEnv-v1"


@scenario("env.author", "episode_arrives", kind="journey")
def episode_arrives(t: Trial) -> None:
    """Every observation, reward and flag of a seeded script arrives, and every action reaches the env."""
    env_script = script(t, BOX3, DISCRETE, steps=4)
    env_script["steps"][1]["truncated"] = True
    env_script["steps"][3]["truncated"] = True
    episode(t, env_script, t.serve(env_script))


@scenario("env.author", "seed_reaches_reset")
def seed_reaches_reset(t: Trial) -> None:
    """The env gets the seed the client sent, and no seed as none rather than zero."""
    env_script = script(t, DISCRETE)
    served = t.serve(env_script)
    seed = reset_seed(t)
    with t.client(served.address) as env:
        t.step("reset with a seed")
        with t.driving("reset"):
            env.reset(seed=seed)
        t.step("reset without a seed")
        with t.driving("reset"):
            env.reset()
    t.step("report")
    resets = t.field(t.lane(served), "resets", kind=list)
    t.check("seeds", [t.field(r, "seed") for r in resets], [seed, None])


@scenario("env.author", "close_runs_once")
def close_runs_once(t: Trial) -> None:
    """Shutting a server down closes its env once, or not at all when asked to leave it open."""
    for close in (True, False):
        t.step(f"close_on_shutdown {close}")
        served = t.serve(
            script(t, DISCRETE),
            close_on_shutdown=close,
            options={"close_timeout_seconds": 5.0},
        )
        t.call("server.shutdown", server=served.server)
        t.check("closes", t.field(t.lane(served), "closes"), 1 if close else 0)


def rich_info(t: Trial, step: int) -> dict[str, Any]:
    """Info holding every free-form kind a binding marshals."""
    return {
        "step": step,
        "nested": {
            "list": [1, 2.5, "three", None],
            "deep": {"flag": True, "off": False},
        },
        "nan": float("nan"),
        "minus_inf": float("-inf"),
        "minus_zero": -0.0,
        "big": (1 << 62) + step,
        "small": -(1 << 62),
        "bytes": bytes(range(step, step + 5)),
        "none": None,
        "text": "étape 日本",
        "array": np.array([t.number() % 100, -1.5, 2.25], dtype=np.float32),
    }


@scenario("env.info", "rich_info_arrives", kind="journey")
def rich_info_arrives(t: Trial) -> None:
    """Info from reset and step arrives as the env returned it, kind for kind."""
    env_script = script(t, DISCRETE)
    env_script["reset_info"] = ref.encode(rich_info(t, 0))
    for i, entry in enumerate(env_script["steps"], 1):
        entry["info"] = ref.encode(rich_info(t, i))
    episode(t, env_script, t.serve(env_script))


def options_value(t: Trial) -> dict[str, Any]:
    """Reset options the driver picks."""
    return {
        "difficulty": t.number() % 10,
        "scale": float(t.number() % 1000) / 4.0,
        "name": f"task-{t.number() % 97}",
        "weights": [1, 2, 3],
        "enabled": True,
        "nested": {"level": t.number() % 5},
    }


@scenario("env.reset_options", "options_reach_env", kind="journey")
def options_reach_env(t: Trial) -> None:
    """Reset options reach the env as the client sent them; no options arrive as none."""
    served = t.serve(script(t, DISCRETE))
    options = options_value(t)
    with t.client(served.address) as env:
        t.step("reset with options")
        with t.driving("reset"):
            env.reset(seed=reset_seed(t), options=options)
        t.step("reset without options")
        with t.driving("reset"):
            env.reset(seed=reset_seed(t))
    t.step("report")
    resets = t.field(t.lane(served), "resets", kind=list)
    t.check("resets", len(resets), 2)
    t.check("options", t.value(resets, 0, "options"), options)
    t.check("no options", t.field(resets, 1, "options"), None)


@scenario("env.trial_index", "trial_index_read")
def trial_index_read(t: Trial) -> None:
    """The env reads the trial index from its reset options with the helper; without one it reads none."""
    served = t.serve(script(t, DISCRETE))
    index = t.number() % 1000
    with t.client(served.address) as env:
        t.step("reset with a trial index")
        with t.driving("reset"):
            env.reset(seed=reset_seed(t), options={"trial_index": index})
        t.step("reset without one")
        with t.driving("reset"):
            env.reset(seed=reset_seed(t), options={"other": 1})
    t.step("report")
    resets = t.field(t.lane(served), "resets", kind=list)
    t.check("trial indices", [t.field(r, "trial_index") for r in resets], [index, None])


FRAME = {"box": {"dtype": "uint8", "shape": [6, 8, 3], "low": 0, "high": 255}}


@scenario("env.render", "frame_arrives", kind="journey")
def frame_arrives(t: Trial) -> None:
    """The client receives the env's frame byte for byte, after reset and after a step."""
    env_script = script(t, DISCRETE, render={"mode": "rgb_array", "frame": FRAME})
    served = t.serve(env_script)
    seed = int(env_script["seed"])
    with t.client(served.address) as env:
        t.step("reset")
        with t.driving("reset"):
            env.reset(seed=reset_seed(t))
        t.step("render after reset")
        with t.driving("render"):
            frame = np.asarray(env.render())
        t.check("frame", frame, ref.generate(FRAME, seed, ref.FRAME_WORD))
        t.step("step")
        with t.driving("step"):
            env.step(action(t, env_script, 1))
        t.step("render after a step")
        with t.driving("render"):
            frame = np.asarray(env.render())
        t.check("frame", frame, ref.generate(FRAME, seed, ref.FRAME_WORD + 1))


@scenario("env.render", "render_mode_published")
def render_mode_published(t: Trial) -> None:
    """The client reads the render mode the env declares, and none when it declares none."""
    for mode in ("rgb_array", None):
        t.step(f"render mode {mode}")
        render = {"mode": mode, "frame": FRAME} if mode else None
        served = t.serve(script(t, DISCRETE, render=render))
        with t.client(served.address) as env, t.driving("render_mode"):
            got = env.render_mode
        t.check("render mode", got, mode)


@scenario("env.attributes", "attributes_arrive", kind="journey")
def attributes_arrive(t: Trial) -> None:
    """The client reads the env's declared id and metadata; an env declaring no id serves the default."""
    name = f"Scripted{t.number() % 1000}-v{t.number() % 9}"
    metadata = {
        "render_fps": t.number() % 60 + 1,
        "suite": "conformance",
        "weights": [1.5, -2.25],
    }
    served = t.serve(script(t, DISCRETE, id=name, metadata=ref.encode(metadata)))
    t.step("declared")
    with t.client(served.address) as env, t.driving("env_contract"):
        contract = env.env_contract
        got_id, got_metadata = contract.id, dict(contract.metadata or {})
    t.check("id", got_id, name)
    t.check("metadata", {k: got_metadata.get(k) for k in metadata}, metadata)
    t.step("undeclared")
    served = t.serve(script(t, DISCRETE))
    with t.client(served.address) as env, t.driving("env_contract"):
        got_id = env.env_contract.id
    t.check("default id", got_id, UNKNOWN_ID)


def _without_place(text: str) -> str:
    return re.sub(r" \([^()/\\]+:\d+ in \S+\)$", "", text)


def _failure(t: Trial, phase: str, recoverable: bool) -> None:
    text = f"scripted {phase} failure {t.number() % 1000}"
    env_script = script(
        t,
        DISCRETE,
        fail={"phase": phase, "at": 1, "recoverable": recoverable, "text": text},
    )
    served = t.serve(env_script)
    import rlmesh

    want = (
        rlmesh.RecoverableEnvironmentException
        if recoverable
        else rlmesh.EnvironmentException
    )
    with t.client(served.address) as env:
        t.step(phase)

        def act() -> None:
            env.reset(seed=reset_seed(t))
            env.step(action(t, env_script, 1))

        error = t.raises(act)
        t.record("class", type(error).__name__)
        got = _without_place(str(error))
        t.record("text", got)
        t.check("class", type(error).__name__, want.__name__)
        t.check("text", got, f"[INTERNAL] {phase} failed: {text}")
        owner = f"rlmesh.{type(error).__name__}"
        t.touched.update({f"{owner}.is_recoverable", f"{owner}.code"})
        t.check("recoverable", getattr(error, "is_recoverable", None), recoverable)
        t.record("code", getattr(error, "code", None))
        if recoverable:
            t.step("reset after")
            with t.driving("reset"):
                obs, _ = env.reset(seed=reset_seed(t))
            t.check("observation", obs, observation(env_script, 0))
            t.step("step after")
            with t.driving("step"):
                env.step(action(t, env_script, 1))


@scenario("env.errors", "reset_failure_arrives", kind="journey")
def reset_failure_arrives(t: Trial) -> None:
    """An env failing in reset raises the environment error with its text and phase."""
    _failure(t, "reset", False)


@scenario("env.errors", "step_failure_arrives", kind="journey")
def step_failure_arrives(t: Trial) -> None:
    """An env failing in step raises the environment error with its text and phase."""
    _failure(t, "step", False)


@scenario("env.errors", "recoverable_failure_arrives", kind="journey")
def recoverable_failure_arrives(t: Trial) -> None:
    """A recoverable failure arrives as such, and the next reset and step work."""
    _failure(t, "step", True)


LANES = 3


def _lanes_episode(t: Trial, vector: bool) -> None:
    env_script = script(t, {"dict": {"pos": BOX3, "mode": DISCRETE}}, DISCRETE)
    served = t.serve(env_script, lanes=LANES, vector=vector)
    seed = reset_seed(t)
    sent: list[list[str]] = [[] for _ in range(LANES)]
    with t.client(served.address, vector=True) as env:
        t.step("reset")
        with t.driving("reset"):
            obs, _ = env.reset(seed=[seed + k for k in range(LANES)])
        for k in range(LANES):
            t.check(
                f"lane {k} observation",
                {n: v[k] for n, v in obs.items()},
                _lane_obs(env_script, 0, k),
            )
        for i, entry in enumerate(env_script["steps"], 1):
            t.step(f"step {i}")
            acts = [action(t, env_script, i, k) for k in range(LANES)]
            for k, a in enumerate(acts):
                sent[k].append(ref.digest(env_script["action_space"], a))
            with t.driving("step"):
                obs, rew, terminated, _, _ = env.step(np.array(acts, dtype=np.int64))
            for k in range(LANES):
                t.check(
                    f"lane {k} observation",
                    {n: v[k] for n, v in obs.items()},
                    _lane_obs(env_script, i, k),
                )
                t.check(
                    f"lane {k} reward",
                    float(rew[k]),
                    float(ref.decode(entry["reward"])),
                )
                t.check(
                    f"lane {k} terminated",
                    bool(terminated[k]),
                    bool(entry["terminated"]),
                )
            if entry["terminated"]:
                break
    t.step("report")
    report = t.field(t.report(served), "lanes", kind=list)
    t.check(
        "reset seeds",
        [t.field(lane, "resets", 0, "seed") for lane in report],
        [seed + k for k in range(LANES)],
    )
    t.check("action digests", [t.field(lane, "actions") for lane in report], sent)


def _lane_obs(env_script: dict[str, Any], word: int, lane: int) -> Any:
    value = observation(env_script, word, lane)
    return {k: (np.int64(v) if isinstance(v, int) else v) for k, v in value.items()}


@scenario("env.vector", "batched_episode_arrives", kind="journey")
def batched_episode_arrives(t: Trial) -> None:
    """A vector env's lanes each follow their own script, both ways, with the seed each lane was given."""
    _lanes_episode(t, vector=True)


@scenario("env.vector", "autoreset_mode_published")
def autoreset_mode_published(t: Trial) -> None:
    """The client reads how the vector env resets finished lanes, for each mode it declares."""
    for mode in ("NextStep", "SameStep"):
        t.step(f"autoreset {mode}")
        env_script = script(t, DISCRETE, metadata=ref.encode({"autoreset_mode": mode}))
        served = t.serve(env_script, lanes=2, vector=True)
        with t.client(served.address, vector=True) as env, t.driving("env_contract"):
            got = str(env.env_contract.autoreset_mode)
        t.record("autoreset mode", got)
        t.check("autoreset mode", got.lower().replace("_", ""), mode.lower())


@scenario("env.lanes", "each_lane_steps_its_own_env", kind="journey")
def each_lane_steps_its_own_env(t: Trial) -> None:
    """A server given several envs serves them as lanes, each following its own script."""
    _lanes_episode(t, vector=False)


@scenario("env.serve.background", "assigned_address_is_dialable", kind="journey")
def assigned_address_is_dialable(t: Trial) -> None:
    """A server started at port 0 reports the address it was given, and a client dials it."""
    env_script = script(t, DISCRETE)
    served = t.serve(env_script, address=":0/env")
    t.check("participant", served.address.rsplit("/", 1)[-1], "env")
    t.check(
        "port assigned",
        served.address.split(":", 1)[-1].split("#")[0] not in ("", "0"),
        True,
    )
    with t.client(served.address) as env:
        t.step("reset")
        with t.driving("reset"):
            obs, _ = env.reset(seed=reset_seed(t))
        t.check("observation", obs, observation(env_script, 0))


@scenario("env.serve.background", "wait_reports_serving")
def wait_reports_serving(t: Trial) -> None:
    """Waiting reports the server running, then stopped after shutdown."""
    served = t.serve(script(t, DISCRETE))
    t.step("wait while serving")
    t.check(
        "stopped",
        t.field(t.call("server.wait", server=served.server, timeout=0.05), "stopped"),
        False,
    )
    t.step("shutdown")
    t.call("server.shutdown", server=served.server)
    t.step("wait after shutdown")
    t.check(
        "stopped",
        t.field(t.call("server.wait", server=served.server, timeout=10.0), "stopped"),
        True,
    )


@scenario("env.serve.background", "contract_matches_env")
def contract_matches_env(t: Trial) -> None:
    """The server's own contract names the env's id and lane count."""
    name = f"Contract{t.number() % 100}-v0"
    for lanes in (1, LANES):
        t.step(f"{lanes} lanes")
        served = t.serve(script(t, DISCRETE, id=name), lanes=lanes)
        contract = t.call("server.contract", server=served.server)
        t.check("num_envs", t.field(contract, "num_envs"), lanes)
        t.check("id", t.field(contract, "id"), name)


def _foreground(t: Trial, sig: signal.Signals) -> dict[str, Any]:
    env_script = script(t, DISCRETE)
    process = t.blocking({"script": env_script, "address": ":0/env"})
    t.step("ready")
    address = process.address(t.current)
    with t.client(address) as env:
        t.step("reset")
        with t.driving("reset"):
            obs, _ = env.reset(seed=reset_seed(t))
        t.check("observation", obs, observation(env_script, 0))
    t.step(f"{sig.name}")
    report = t.stop(process, sig)
    t.check("closes", t.field(report, "report", "lanes", 0, "closes"), 1)
    return t.field(report, "outcome", kind=dict)


@scenario("env.serve.foreground", "sigterm_stops_cleanly", process="blocking")
def sigterm_stops_cleanly(t: Trial) -> None:
    """A foreground serve stops on SIGTERM, returns normally and closes the env."""
    outcome = _foreground(t, signal.SIGTERM)
    t.check("outcome", outcome, {"ok": {}})


@scenario("env.serve.foreground", "sigint_is_cancellation", process="blocking")
def sigint_is_cancellation(t: Trial) -> None:
    """A foreground serve stops on SIGINT, fails with the cancellation class and closes the env."""
    outcome = _foreground(t, signal.SIGINT)
    t.check("error class", outcome.get("error", {}).get("class"), "KeyboardInterrupt")


ARM_OBSERVATION = {
    "dict": {
        "cam": {"box": {"dtype": "uint8", "shape": [8, 8, 3], "low": 0, "high": 255}},
        "eef_pos": {"box": {"dtype": "float32", "shape": [3], "low": -1, "high": 1}},
        "eef_quat": {"box": {"dtype": "float32", "shape": [4], "low": -1, "high": 1}},
        "gripper": {"box": {"dtype": "float32", "shape": [1], "low": 0, "high": 1}},
    }
}
ARM_ACTION = {"box": {"dtype": "float32", "shape": [7], "low": -1, "high": 1}}


def arm_tags() -> Any:
    """The env tags of the scripted arm, from the Python adapters."""
    import rlmesh.adapters as adapt

    return adapt.EnvTags(
        observation={
            "cam": adapt.ImageTag(role=adapt.IMAGE_PRIMARY),
            "eef_pos": adapt.StateTag(role=adapt.EEF_POS),
            "eef_quat": adapt.StateTag(role=adapt.EEF_ROT, encoding="quat_xyzw"),
            "gripper": adapt.StateTag(role=adapt.GRIPPER_POS),
        },
        action=adapt.Action(
            adapt.Actuator(adapt.ACTION_DELTA_POS, dim=3),
            adapt.Actuator(adapt.ACTION_DELTA_ROT, dim=3, encoding="axis_angle"),
            adapt.Actuator(adapt.ACTION_GRIPPER, dim=1, range=(-1.0, 1.0)),
            clip=(-1.0, 1.0),
        ),
    )


@scenario("env.serve.tags", "tagged_env_runs_a_spec_model", kind="journey")
def tagged_env_runs_a_spec_model(t: Trial) -> None:
    """An env served with tags publishes them, and a Python model with a spec runs against it."""
    import rlmesh.adapters as adapt
    from rlmesh.numpy import Model

    tags = arm_tags()
    steps = 2
    env_script = script(t, ARM_OBSERVATION, ARM_ACTION, steps=steps)
    served = t.serve(env_script, tags=tags.to_dict())
    t.step("tags")
    with t.client(served.address) as env, t.driving("env_contract"):
        published = adapt.EnvTags.from_metadata(env.env_contract.metadata or {})
    t.check("tags", published == tags, True)
    t.step("run a model with a spec")
    spec = adapt.ModelSpec(
        input={
            "image": adapt.Image(role=adapt.IMAGE_PRIMARY, height=8, width=8),
            "state": adapt.Concat(adapt.EEF_POS, adapt.GRIPPER_POS, container="list"),
        },
        output=adapt.Action(*tags.action.components),
    )
    seen: list[list[str]] = []

    def predict(payload: dict[str, Any]) -> Any:
        seen.append(sorted(payload))
        return np.zeros(7, dtype=np.float32)

    result = t.bounded(
        "run", lambda: Model(predict, spec=spec).run(served.address, episodes=1)
    )
    t.check("episodes", len(result.episodes), 1)
    t.check("payload keys", seen[0] if seen else None, ["image", "state"])
    t.check("model calls", len(seen), steps)


def factory_script(t: Trial, **extra: Any) -> dict[str, Any]:
    """A factory script around a small scripted env."""
    return {"env": script(t, DISCRETE), "edition": None, **extra}


def _describe(t: Trial, factory: dict[str, Any]) -> dict[str, Any]:
    return t.value(t.call("factory.describe", factory=factory), "describe", kind=dict)


def _factory_run(
    t: Trial, factory: dict[str, Any], make_kwargs: dict[str, Any]
) -> dict[str, Any]:
    process = t.blocking(
        {
            "factory": factory,
            "address": ":0/env",
            "make_kwargs": ref.encode(make_kwargs),
        }
    )
    t.step("ready")
    address = process.address(t.current)
    env_script = factory["env"]
    with t.client(address) as env:
        t.step("reset")
        with t.driving("reset"):
            obs, _ = env.reset(seed=reset_seed(t))
        t.check("observation", obs, observation(env_script, 0))
        t.step("step")
        with t.driving("step"):
            obs, rew, *_ = env.step(action(t, env_script, 1))
        t.check("observation", obs, observation(env_script, 1))
        t.check(
            "reward", float(rew), float(ref.decode(env_script["steps"][0]["reward"]))
        )
    t.step("SIGTERM")
    report = t.stop(process, signal.SIGTERM)
    t.check("outcome", t.field(report, "outcome"), {"ok": {}})
    return t.field(report, "report", kind=dict)


@scenario("env.factory", "prepare_then_make", kind="journey", process="blocking")
def prepare_then_make(t: Trial) -> None:
    """A served factory prepares once, makes with the arguments given, and its env runs."""
    kwargs = {"level": t.number() % 10, "label": f"run-{t.number() % 50}"}
    report = _factory_run(t, factory_script(t), kwargs)
    t.check("prepares", t.field(report, "prepares"), 1)
    t.check("makes", t.value(report, "makes"), [kwargs])


@scenario("env.factory.variants", "tags_and_variants_published", process="blocking")
def tags_and_variants_published(t: Trial) -> None:
    """A factory's declared tags ride the env it makes, and its variants appear in its description."""
    import rlmesh.adapters as adapt

    factory = factory_script(t, tags=arm_tags().to_dict())
    factory["env"] = script(t, ARM_OBSERVATION, ARM_ACTION)
    process = t.blocking({"factory": factory, "address": ":0/env", "make_kwargs": {}})
    t.step("ready")
    address = process.address(t.current)
    with t.client(address) as env, t.driving("env_contract"):
        published = adapt.EnvTags.from_metadata(env.env_contract.metadata or {})
    t.check("tags", published == arm_tags(), True)
    t.step("SIGTERM")
    t.check("outcome", t.field(t.stop(process, signal.SIGTERM), "outcome"), {"ok": {}})


@scenario("env.factory.describe", "describe_names_the_factory")
def describe_names_the_factory(t: Trial) -> None:
    """Describing a factory publishes its variants and the language that hosts it."""
    variants = [f"task-{k}" for k in range(1 + t.number() % 3)]
    described = _describe(t, factory_script(t, variants=variants))
    t.record("kind", described.get("kind"))
    catalog = (described.get("variants") or {}).get("catalog") or []
    t.check("variant ids", [v.get("id") for v in catalog], variants)
    t.check("language", (described.get("runtime") or {}).get("language"), t.binding)
    t.step("no variants")
    described = _describe(t, factory_script(t))
    t.check("no variants", described.get("variants"), None)


@scenario("env.factory.params", "params_published")
def params_published(t: Trial) -> None:
    """A factory's declared parameters appear in its description."""
    params = {"level": {"type": "int", "choices": [1, 2, 3 + t.number() % 5]}}
    t.step("declared")
    described = _describe(t, factory_script(t, params=params))
    t.record("params", described.get("params"))
    t.check("declared", _published_params(described), params)
    t.step("undeclared")
    described = _describe(t, factory_script(t))
    t.check("undeclared", _published_params(described), {})


def _published_params(described: dict[str, Any]) -> dict[str, Any]:
    """The name, type and choices of each parameter a description publishes."""
    spec = (described.get("params") or {}).get("param_spec") or {}
    return {
        str(p.get("name")): {"type": p.get("type"), "choices": p.get("choices")}
        for p in spec.get("params") or []
    }


@scenario("env.factory.edition", "declared_edition_is_checked")
def declared_edition_is_checked(t: Trial) -> None:
    """A factory declaring this build's edition is described at it, and an unknown edition is refused."""
    import rlmesh

    edition = rlmesh.current_workflow_edition()
    t.step("declared")
    described = _describe(t, factory_script(t, edition=edition))
    t.check(
        "edition", (described.get("runtime") or {}).get("workflow_edition"), edition
    )
    t.step("unknown")
    error = t.call_error(
        "factory.describe", factory=factory_script(t, edition="1999.01")
    )
    t.record("class", error.cls)
    start = error.text.find('workflow edition "1999.01"')
    t.check("names the edition", start >= 0, True)
    t.record("text", error.text[start:])
