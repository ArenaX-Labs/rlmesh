"""The Python conformance program: a plain dispatcher over the rlmesh package."""

from __future__ import annotations

import argparse
import json
import socket
import sys
from collections.abc import Callable, Mapping
from types import SimpleNamespace
from typing import Any

import numpy as np
import rlmesh
import rlmesh.numpy

from conformance.driver import reference as ref

BINDING = "python"


class Traced:
    """A view of an rlmesh object that records each public name used through it."""

    __slots__ = ("_name", "_object", "_touched")

    def __init__(self, touched: set[str], value: Any, name: str) -> None:
        object.__setattr__(self, "_touched", touched)
        object.__setattr__(self, "_object", value)
        object.__setattr__(self, "_name", name)

    def __getattr__(self, attr: str) -> Any:
        value = getattr(self._object, attr)
        name = f"{self._name}.{attr}"
        self._touched.add(name)
        if callable(value) or type(value).__name__ == "module":
            return Traced(self._touched, value, name)
        own = _exported(type(value))
        if own is not None:
            self._touched.add(own)
            return Traced(self._touched, value, own)
        return value

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        result = self._object(
            *map(unwrap, args), **{k: unwrap(v) for k, v in kwargs.items()}
        )
        if isinstance(self._object, type) and type(result).__module__.startswith(
            "rlmesh"
        ):
            return Traced(self._touched, result, self._name)
        return result

    @property
    def unwrapped(self) -> Any:
        """The traced object itself."""
        return self._object


def unwrap(value: Any) -> Any:
    """Return the object behind a traced view, through lists and tuples."""
    if isinstance(value, Traced):
        return value.unwrapped
    if isinstance(value, (list, tuple)):
        return type(value)(unwrap(v) for v in value)
    if isinstance(value, dict):
        return {k: unwrap(v) for k, v in value.items()}
    return value


_EXPORTS: dict[type, str] = {}


def _exported(cls: type) -> str | None:
    """The public name of an rlmesh class, if it is one."""
    if not _EXPORTS:
        import importlib

        for module in (
            "rlmesh",
            "rlmesh.spaces",
            "rlmesh.specs",
            "rlmesh.adapters",
            "rlmesh.types",
            "rlmesh.numpy",
        ):
            loaded = importlib.import_module(module)
            for name in getattr(loaded, "__all__", ()):
                value = getattr(loaded, name, None)
                if isinstance(value, type):
                    _EXPORTS.setdefault(value, f"{module}.{name}")
    return _EXPORTS.get(cls)


def _error(error: BaseException) -> dict[str, Any]:
    return {"error": {"class": type(error).__name__, "text": str(error)}}


class ScriptedEnv:
    """An env that plays its script and reports what its callbacks saw."""

    def __init__(self, script: Mapping[str, Any], lane: int, program: Program) -> None:
        self._script = script
        self._seed = int(script["seed"]) + lane
        self._program = program
        self._t = 0
        self._calls = {"reset": 0, "step": 0}
        self._failed = False
        self.resets: list[dict[str, Any]] = []
        self.actions: list[str] = []
        self.closes = 0
        self._observation_space = program.space(script["observation_space"])
        self._action_space = program.space(script["action_space"])
        if script.get("render"):
            self.render_mode = script["render"]["mode"]
        self.metadata = {
            program.rl.ENV_RESET_OPTIONS_KEY: ["trial_index"],
            **ref.decode(script.get("metadata") or {}),
        }
        if script.get("id") is not None:
            self.spec = SimpleNamespace(id=script["id"])

    @property
    def observation_space(self) -> Any:
        """The scripted observation space."""
        self._touch("observation_space")
        return self._observation_space

    @property
    def action_space(self) -> Any:
        """The scripted action space."""
        self._touch("action_space")
        return self._action_space

    def _touch(self, member: str) -> None:
        self._program.touched.add(f"rlmesh.types.EnvLike.{member}")

    def _fail(self, phase: str) -> None:
        self._calls[phase] += 1
        fail = self._script.get("fail")
        if (
            fail
            and not self._failed
            and fail["phase"] == phase
            and fail["at"] == self._calls[phase]
        ):
            self._failed = True
            cls = (
                self._program.rl.RecoverableEnvironmentException
                if fail["recoverable"]
                else self._program.rl.EnvironmentException
            )
            raise cls.unwrapped(fail["text"])

    def _observation(self, word: int) -> Any:
        explicit = self._script.get("observations")
        if explicit is not None and word < len(explicit) and explicit[word] is not None:
            return ref.decode(explicit[word])
        return ref.generate(self._script["observation_space"], self._seed, word)

    def reset(self, *, seed: int | None = None, options: Any = None) -> tuple[Any, Any]:
        """Record the seed and options, then return the generated observation."""
        self._touch("reset")
        self.resets.append(
            {
                "seed": seed,
                "options": None if options is None else ref.encode(options),
                "trial_index": self._program.rl.trial_index(options),
            }
        )
        self._fail("reset")
        self._t = 0
        return self._observation(0), ref.decode(self._script.get("reset_info") or {})

    def step(self, action: Any) -> tuple[Any, float, bool, bool, Any]:
        """Record the action's digest, then play the next scripted step."""
        self._touch("step")
        self.actions.append(ref.digest(self._script["action_space"], action))
        self._fail("step")
        self._t += 1
        steps = self._script["steps"]
        if self._t > len(steps):
            raise self._program.rl.EnvironmentException.unwrapped("script ended")
        entry = steps[self._t - 1]
        reward = float(ref.decode(entry["reward"]))
        info = ref.decode(entry.get("info") or {})
        return (
            self._observation(self._t),
            reward,
            bool(entry["terminated"]),
            bool(entry["truncated"]),
            info,
        )

    def render(self) -> Any:
        """Return the generated frame for the current step."""
        return ref.generate(
            self._script["render"]["frame"], self._seed, ref.FRAME_WORD + self._t
        )

    def close(self) -> None:
        """Count the close."""
        self._touch("close")
        self.closes += 1

    def report(self) -> dict[str, Any]:
        """What this env's callbacks saw."""
        return {"resets": self.resets, "actions": self.actions, "closes": self.closes}


def _batch(space: Mapping[str, Any], values: list[Any]) -> Any:
    ((kind, desc),) = space.items()
    if kind in ("box", "multi_binary", "multi_discrete"):
        return np.stack(values)
    if kind == "discrete":
        return np.array(values, dtype=np.int64)
    if kind == "dict":
        return {k: _batch(child, [v[k] for v in values]) for k, child in desc.items()}
    if kind == "tuple":
        return tuple(
            _batch(child, [v[j] for v in values]) for j, child in enumerate(desc)
        )
    return list(values)


def _lane(space: Mapping[str, Any], batch: Any, lane: int) -> Any:
    ((kind, desc),) = space.items()
    if kind == "discrete":
        return int(np.asarray(batch)[lane])
    if kind == "dict":
        return {k: _lane(child, batch[k], lane) for k, child in desc.items()}
    if kind == "tuple":
        return tuple(_lane(child, batch[j], lane) for j, child in enumerate(desc))
    return batch[lane]


class ScriptedVectorEnv:
    """A vector env whose lanes each play the script with their own seed."""

    def __init__(self, script: Mapping[str, Any], lanes: int, program: Program) -> None:
        self._script = script
        self._program = program
        self.lanes = [ScriptedEnv(script, k, program) for k in range(lanes)]
        self._num_envs = lanes
        if script.get("metadata") is not None:
            self.metadata = ref.decode(script["metadata"])

    @property
    def num_envs(self) -> int:
        """The lane count."""
        self._touch("num_envs")
        return self._num_envs

    @property
    def single_observation_space(self) -> Any:
        """One lane's observation space."""
        self._touch("single_observation_space")
        return self.lanes[0].observation_space

    @property
    def single_action_space(self) -> Any:
        """One lane's action space."""
        self._touch("single_action_space")
        return self.lanes[0].action_space

    def _touch(self, member: str) -> None:
        self._program.touched.add(f"rlmesh.types.VectorEnvLike.{member}")

    def reset(self, *, seed: Any = None, options: Any = None) -> tuple[Any, Any]:
        """Reset every lane with its own seed."""
        self._touch("reset")
        seeds = (
            list(seed)
            if isinstance(seed, (list, tuple, np.ndarray))
            else [seed] * self._num_envs
        )
        if seed is not None and not isinstance(seed, (list, tuple, np.ndarray)):
            seeds = [seed + k for k in range(self._num_envs)]
        out = [
            lane.reset(seed=None if s is None else int(s), options=options)
            for lane, s in zip(self.lanes, seeds, strict=True)
        ]
        return _batch(self._script["observation_space"], [o for o, _ in out]), {}

    def step(self, actions: Any) -> tuple[Any, Any, Any, Any, Any]:
        """Step every lane with its action."""
        self._touch("step")
        space = self._script["action_space"]
        out = [lane.step(_lane(space, actions, k)) for k, lane in enumerate(self.lanes)]
        observation = _batch(self._script["observation_space"], [o[0] for o in out])
        reward = np.array([o[1] for o in out], dtype=np.float64)
        terminated = np.array([o[2] for o in out], dtype=np.bool_)
        truncated = np.array([o[3] for o in out], dtype=np.bool_)
        return observation, reward, terminated, truncated, {}

    def close(self) -> None:
        """Close every lane."""
        self._touch("close")
        for lane in self.lanes:
            lane.close()


class Program:
    """Dispatch protocol requests to the rlmesh package."""

    def __init__(self) -> None:
        self.touched: set[str] = set()
        self.rl = Traced(self.touched, rlmesh, "rlmesh")
        self._servers: dict[int, tuple[Any, list[ScriptedEnv]]] = {}
        self._ops: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
            "hello": self._hello,
            "env.serve": self._env_serve,
            "server.wait": self._server_wait,
            "server.contract": self._server_contract,
            "server.shutdown": self._server_shutdown,
            "env.report": self._env_report,
            "factory.describe": self._factory_describe,
            "space.inspect": self._space_inspect,
            "exit": lambda _: {},
        }

    def handle(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Answer one request."""
        op = self._ops.get(str(request.get("op")))
        reply: dict[str, Any]
        if op is None:
            reply = {"unsupported": f"no operation {request.get('op')!r}"}
        else:
            try:
                reply = {"ok": op(request.get("args") or {})}
            except Exception as error:
                reply = _error(error)
        return {"id": request.get("id"), **reply}

    def _hello(self, _: Mapping[str, Any]) -> dict[str, Any]:
        return {"binding": BINDING, "ops": sorted(self._ops)}

    def space(self, desc: Mapping[str, Any]) -> Any:
        """Build a space through the traced `rlmesh.spaces`."""
        return unwrap(ref.build_space(desc, self.rl.spaces))

    def _space_inspect(self, args: Mapping[str, Any]) -> dict[str, Any]:
        rl = self.rl
        space = ref.build_space(args["space"], rl.spaces)
        space.seed(int(args["seed"]))
        sample = space.sample()
        spec = space.spec
        round_trip = rl.spaces.space_from_spec(spec) == unwrap(space)
        rebuilt = (
            spec.to_space(),
            spec.to_gym_space(),
            rl.numpy.space_from_spec(spec),
            spec.kind,
            spec.dtype,
            spec.shape,
        )
        details: dict[str, Any] = {}
        kind = space.kind
        if kind == "box":
            details = {
                "bounds_kind": space.bounds_kind,
                "low": ref.encode(space.low),
                "high": ref.encode(space.high),
            }
        elif kind == "discrete":
            details = {"n": int(space.n), "start": int(space.start)}
        elif kind == "dict":
            details = {
                "keys": list(space.keys()),
                "children": len(list(space.values())),
                "items": len(list(space.items())),
                "spaces": len(space.spaces),
            }
        gym = space.to_gymnasium_space()
        return {
            "kind": kind,
            "dtype": str(space.dtype),
            "shape": [int(n) for n in space.shape],
            "contains": bool(space.contains(ref.decode(args["value"]))),
            "sample": ref.encode(unwrap(sample)),
            "spec_round_trip": bool(round_trip)
            and all(part is not None for part in (*rebuilt, gym)),
            "details": details,
        }

    def build(self, args: Mapping[str, Any]) -> tuple[Any, list[ScriptedEnv]]:
        """Build the env, lanes or vector env a request names."""
        script, lanes = args["script"], int(args.get("lanes", 1))
        if args.get("vector"):
            vector = ScriptedVectorEnv(script, lanes, self)
            return vector, vector.lanes
        envs = [ScriptedEnv(script, k, self) for k in range(lanes)]
        return (envs[0] if lanes == 1 else envs), envs

    def _env_serve(self, args: Mapping[str, Any]) -> dict[str, Any]:
        env, envs = self.build(args)
        tags = args.get("tags")
        options = args.get("options")
        server = self.rl.EnvServer(
            env,
            args.get("address"),
            close_env_on_shutdown=bool(args.get("close_on_shutdown", True)),
            tags=None if tags is None else self.rl.adapters.EnvTags.from_dict(tags),
            options=None
            if options is None
            else self.rl.ServeOptions(
                close_timeout_seconds=float(options["close_timeout_seconds"])
            ),
        )
        server.start()
        handle = len(self._servers) + 1
        self._servers[handle] = (server, envs)
        return {"server": handle, "address": server.address}

    def _server_wait(self, args: Mapping[str, Any]) -> dict[str, Any]:
        server, _ = self._servers[int(args["server"])]
        return {"stopped": bool(server.wait(float(args["timeout"])))}

    def _server_contract(self, args: Mapping[str, Any]) -> dict[str, Any]:
        server, _ = self._servers[int(args["server"])]
        contract = server.env_contract
        return {"num_envs": int(contract.num_envs), "id": contract.id}

    def _server_shutdown(self, args: Mapping[str, Any]) -> dict[str, Any]:
        server, _ = self._servers[int(args["server"])]
        server.shutdown()
        return {}

    def _env_report(self, args: Mapping[str, Any]) -> dict[str, Any]:
        _, envs = self._servers[int(args["server"])]
        return {"lanes": [env.report() for env in envs]}

    def factory(self, script: Mapping[str, Any]) -> tuple[Any, dict[str, Any]]:
        """Return a factory class built from a factory script and its record."""
        record: dict[str, Any] = {"prepares": 0, "makes": [], "closes": 0, "envs": []}
        program = self

        rl = self.rl
        declared_params = script.get("params")
        declared_tags = script.get("tags")
        declared_variants = script.get("variants")

        class Factory(rl.EnvFactory.unwrapped):  # type: ignore[misc]
            edition = script.get("edition")
            reset_options = ("trial_index",)
            if declared_params is not None:
                params = unwrap(
                    rl.params.ParamSpec(
                        *(
                            rl.params.Param(n, p["type"], choices=tuple(p["choices"]))
                            for n, p in declared_params.items()
                        )
                    )
                )
            if declared_tags is not None:
                tags = unwrap(rl.adapters.EnvTags.from_dict(declared_tags))
            if declared_variants is not None:

                @classmethod
                def enumerate_variants(cls) -> list[Any]:
                    return [unwrap(rl.Variant(v, {})) for v in declared_variants or ()]

            def prepare(self) -> None:
                program.touched.add("rlmesh.EnvFactory.prepare")
                record["prepares"] += 1

            def make(self, **kwargs: Any) -> Any:
                program.touched.add("rlmesh.EnvFactory.make")
                record["makes"].append(ref.encode(kwargs))
                env = ScriptedEnv(script["env"], len(record["envs"]), program)
                record["envs"].append(env)
                return env

        declared = ["reset_options"] + [
            name
            for name in ("edition", "tags", "params")
            if script.get(name) is not None
        ]
        self.touched.update(f"rlmesh.EnvFactory.{name}" for name in declared)
        return Factory, record

    def _factory_describe(self, args: Mapping[str, Any]) -> dict[str, Any]:
        factory, _ = self.factory(args["factory"])
        self.touched.add("rlmesh.EnvFactory.describe")
        return {"describe": ref.encode(factory().describe())}

    def serve_blocking(self, args: Mapping[str, Any]) -> dict[str, Any]:
        """Serve in the foreground until a signal, then report."""
        if "factory" in args:
            factory, record = self.factory(args["factory"])
            self.touched.add("rlmesh.EnvFactory.serve")
            try:
                factory().serve(
                    args.get("address") or ":0/env",
                    **ref.decode(args.get("make_kwargs") or {}),
                )
                outcome: dict[str, Any] = {"ok": {}}
            except BaseException as error:
                outcome = _error(error)
            report = {
                "prepares": record["prepares"],
                "makes": record["makes"],
                "lanes": [env.report() for env in record["envs"]],
            }
            return {
                "outcome": outcome,
                "report": report,
                "touched": sorted(self.touched),
            }
        env, envs = self.build(args)
        server = self.rl.EnvServer(env, args.get("address"))
        try:
            server.serve()
            outcome = {"ok": {}}
        except BaseException as error:
            outcome = _error(error)
        return {
            "outcome": outcome,
            "report": {"lanes": [e.report() for e in envs]},
            "touched": sorted(self.touched),
        }


def main() -> int:
    """Run the program as a process: over a socket, or as one blocking serve."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--connect")
    parser.add_argument("--serve")
    parser.add_argument("--report")
    options = parser.parse_args()
    program = Program()
    if options.serve:
        with open(options.serve) as file:
            args = json.load(file)
        report = program.serve_blocking(args)
        with open(options.report, "w") as file:
            json.dump(report, file)
        return 0
    host, port = options.connect.rsplit(":", 1)
    with socket.create_connection((host, int(port))) as connection:
        reader = connection.makefile("rb")
        for line in reader:
            request = json.loads(line)
            reply = program.handle(request)
            connection.sendall(json.dumps(reply).encode() + b"\n")
            if request.get("op") == "exit":
                break
    return 0


if __name__ == "__main__":
    sys.exit(main())
