"""The controller side: a controller, its binding and run settings, and ``drive``."""

from __future__ import annotations

import enum
import functools
import inspect
import json
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from types import TracebackType
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Literal, ParamSpec, cast

from .._client._endpoint import redact_address
from .._rlmesh import (
    SessionException,
    V2Controller,
    V2Observation,
    run_session,
)
from .._value_conversion import ValueBridge, identity_bridge
from ._clock import Clock
from ._convert import (
    ArrayT,
    _actions,  # pyright: ignore[reportPrivateUsage]
    _Field,  # pyright: ignore[reportPrivateUsage]
    _fields,  # pyright: ignore[reportPrivateUsage]
    _json,  # pyright: ignore[reportPrivateUsage]
    _lowered,  # pyright: ignore[reportPrivateUsage]
    _sample,  # pyright: ignore[reportPrivateUsage]
)
from ._entries import Conversion
from ._host import (
    Host,
    _address,  # pyright: ignore[reportPrivateUsage]
    _close_leaving,  # pyright: ignore[reportPrivateUsage]
    _participant,  # pyright: ignore[reportPrivateUsage]
)
from ._observation import Observation, Step
from .results import Event, HandBack, Health, Held, RunStats

if TYPE_CHECKING:
    from typing_extensions import Self

    from .._server import EnvServer
    from ..types import SupportsMake, SupportsResetStep

#: A predict function: an observation in (and, when it takes a second
#: argument, the :class:`Controller` running it), one ``[chunk, ...]`` array (or a
#: dict of arrays) per action entry out.
Predict = (
    Callable[["Observation"], Mapping[str, Any]]
    | Callable[["Observation", "Controller[Any]"], Mapping[str, Any]]
)

_P = ParamSpec("_P")


class RunMode(enum.Enum):
    """What :meth:`Controller.run` does with a start it cannot command.

    A start cannot command while the controller holds none of its leases: the
    session is not armed, a higher class preempted it, or its robot is held.
    """

    #: The start is skipped (``no_lease``): ``predict`` runs only while the
    #: controller can command. The default.
    COMMAND = "command"
    #: ``predict`` runs on the same rate and inputs, and its actions are
    #: converted and checked as for sending, then dropped: nothing reaches a
    #: robot. The run commands from the first start whose inputs were read
    #: with a lease held, without a restart.
    SHADOW = "shadow"


class Resume(enum.Enum):
    """What :meth:`Controller.run` does once a higher class took a part from it and let go.

    A part is taken when a participant of a higher priority class preempts
    the controller (an operator jumping in). Losing a lease for any other reason
    (its own lapse, a disarm, its robot held or restarting) never parks it:
    it is asked for again as soon as it can be.
    """

    #: The part stays parked: the controller does not take it back when the
    #: holder releases it, detaches or dies, until :meth:`Controller.resume`,
    #: or until the holder hands it back (``release(to="model")``). The
    #: robot's part goes to its safe behaviour meanwhile. The default.
    MANUAL = "manual"
    #: The part is asked for again as soon as it is free: the robot moves
    #: again the moment its holder lets go, however it lets go (its
    #: process dying too). Prefer the default and an explicit hand-back.
    AUTO = "auto"


class BindingTable:
    """A binding table: what each entry is bound to and how it is delivered."""

    __slots__ = ("fingerprint", "json", "replan_hz", "table", "warnings")

    def __init__(self, native: V2Controller) -> None:
        #: The binding table, for people to read.
        self.table: str = native.table
        #: The binding fingerprint (16 hex digits).
        self.fingerprint: str = native.fingerprint
        #: The machine-readable table the fingerprint is taken over.
        self.json: dict[str, Any] = cast(
            "dict[str, Any]", json.loads(native.table_json)
        )
        #: Warnings the binding was accepted with.
        self.warnings: list[str] = native.warnings
        #: The replan rate R.
        self.replan_hz: float = native.replan_hz

    def __str__(self) -> str:
        return self.table

    def __repr__(self) -> str:
        return f"BindingTable({self.json['controller']!r} on {self.json['robot']!r}, {self.fingerprint})"


def _arity(predict: Callable[..., Any]) -> int:
    """2 for ``predict(obs, controller)``: two required positional parameters; else 1."""
    try:
        params = list(inspect.signature(predict).parameters.values())
    except (TypeError, ValueError):
        return 1
    ordered = (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    )
    positional = [p for p in params if p.kind in ordered]
    required = [p for p in positional if p.default is inspect.Parameter.empty]
    if len(required) > 2:
        raise TypeError(
            f"predict takes {len(required)} arguments: def predict(obs) or "
            "def predict(obs, controller)"
        )
    if len(required) == 2:
        return 2
    if not positional and not any(
        p.kind is inspect.Parameter.VAR_POSITIONAL for p in params
    ):
        raise TypeError(
            "predict takes no argument: def predict(obs) or def predict(obs, controller)"
        )
    return 1


class Controller(Generic[ArrayT]):
    """A controller: its spec and, once bound, the loop that runs it.

    The spec is given by keyword, its entries built with
    :mod:`~rlmesh.realtime.inputs` and :mod:`~rlmesh.realtime.actions`::

        tracker = realtime.Controller(
            hz=15,
            inputs={"cam": inputs.camera("webcam:cam")},
            actions={
                "servos": actions.joints(
                    "gimbal-1:servos", command=Command.POSITION, hz=50, chunk=4
                )
            },
            session="",
        )

    or as one dict, its first argument, with the same keys: ``hz`` (the
    replan rate), ``inputs``, ``actions`` and ``allow`` (conversions every
    entry may use). Passing both raises ``TypeError``.

    An entry may also be a leaf space, from :mod:`rlmesh.spaces` or
    Gymnasium: ``Box``, ``Discrete``, ``MultiDiscrete``, ``MultiBinary`` or
    ``Text``. It stands for the part a served environment declares for an
    untagged leaf of that space, so it binds by kind. A ``Dict`` or ``Tuple`` space raises
    ``TypeError``, so give one entry per leaf space.

    ``session`` is the session the controller joins: a :class:`Host` or its
    address. Left out, binding a robot by name joins the local session, or
    hosts it, by the hosting rule (:class:`Host`), as a :class:`Robot` does.
    Binding an environment object without it serves the environment in a
    session of its own, so it never meets a robot on this machine.

    ``priority`` is the lease class it attaches with: ``model`` (default),
    ``operator`` (preempts models: teleop), ``safety`` or ``scripted``.

    ``timeout`` is how long :meth:`bind` waits for the robots to join, and
    :meth:`acquire` and a hand-back wait for what they need; ``None`` waits
    for as long as it takes (Ctrl-C interrupts it).

    ``publishes`` declares parts of the controller's own to :meth:`publish`
    annotations on (a detector's boxes, a tracker's target), built with
    :mod:`~rlmesh.realtime.parts`, none commandable:
    ``{"target": parts.Custom(kind="x/target", hz=30, fields={"xy":
    parts.array("float32", 2)})}``. They appear under the controller's name
    (``tracker/target``): recorded, readable by other controllers
    (:func:`rlmesh.realtime.inputs.of`), and never bound to this one.
    A controller that publishes runs on the wall clock only.

    The robot it binds to decides the clock (:attr:`clock`), and
    :meth:`run` follows it, so one ``predict`` runs either::

        reach.bind("sim").run(predict, episodes=20)  # lockstep: evaluated, repeatable
        reach.bind("ur10e").run(predict)  # wall clock: drives the real robot

    It runs a Gym environment the same way. :meth:`bind` serves the
    environment you give it, and leaving the ``with`` block stops it::

        balance = realtime.Controller(
            hz=50,
            inputs={"x": spaces.Box(-np.inf, np.inf, (4,), np.float32)},
            actions={"push": spaces.Discrete(2)},
        )
        with balance:
            stats = balance.bind(gym.make("CartPole-v1")).run(lean, episodes=2, seed=0)

    ``predict`` receives read-only ``rlmesh.Tensor`` inputs. To get NumPy,
    Torch or JAX arrays instead, import ``realtime`` from ``rlmesh.numpy``,
    ``rlmesh.torch`` or ``rlmesh.jax``. ``predict`` may return any of these
    arrays, or nested lists of numbers.
    """

    _bridge: ClassVar[ValueBridge] = identity_bridge

    def __init__(
        self,
        spec: Mapping[str, Any] | None = None,
        *,
        hz: float | None = None,
        inputs: Mapping[str, Any] | None = None,
        actions: Mapping[str, Any] | None = None,
        allow: Sequence[Conversion] | None = None,
        session: Host | str | None = None,
        name: str = "controller",
        priority: str = "model",
        timeout: float | None = 10.0,
        publishes: Mapping[str, Any] | None = None,
    ) -> None:
        keywords = {"hz": hz, "inputs": inputs, "actions": actions, "allow": allow}
        given = [key for key, value in keywords.items() if value is not None]
        if spec is not None and given:
            raise TypeError(
                "Controller takes the controller spec as one dict or as keywords, not both: "
                f"drop {'=, '.join(given)}= or the dict"
            )
        if spec is None:
            if hz is None:
                raise TypeError(
                    "Controller needs hz= with inputs= or actions= (or the spec as one dict)"
                )
            if inputs is None and actions is None:
                raise TypeError("Controller needs inputs=, actions= or both")
            spec = {key: value for key, value in keywords.items() if value is not None}
        self._spec_json = _json(_lowered(spec))
        self._publishes_json = _json(publishes) if publishes else None
        self._address = None if session is None else _address(session)
        self._name = name
        self._priority = priority
        self._timeout = timeout
        self._native: V2Controller | None = None
        self._fields: dict[str, tuple[_Field, ...]] = {}
        self._server: EnvServer | None = None
        self._built_env: object = None

    @property
    def name(self) -> str:
        """The controller's participant id."""
        return self._name

    def __repr__(self) -> str:
        session = None if self._address is None else redact_address(self._address)
        return f"Controller({self._name!r}, session={session!r})"

    def bind(
        self,
        robot: str | SupportsResetStep | SupportsMake | None = None,
        *,
        under: str | None = None,
        at: Mapping[str, str] | None = None,
        names: Mapping[str, str] | None = None,
        allow: Sequence[Conversion] | None = None,
        timeout: float | None | Literal["controller"] = "controller",
        **captures: str,
    ) -> Self:
        """Attach, bind to ``robot``'s parts and declare the binding; returns the controller, to :meth:`run`.

        With no ``robot`` it binds the session's view of every robot, each
        under its name, so one controller drives several: its actions name
        their robot (``"at": "gimbal-1:servos"``).
        ``under`` scopes relative selectors, ``at`` overrides an entry's
        path, ``names={"entry": "positional"}`` binds joints by index,
        ``allow`` adds conversions for every entry, and keyword captures
        fill ``{name}`` segments. Raises :class:`BindingRefused` with the
        binder's explanation, at once; a robot that has not appeared yet is
        waited for, up to ``timeout`` (then ``TimeoutError``, naming it):
        ``"controller"`` (default) is the controller's, a number overrides it for
        this bind alone (:meth:`acquire` and a hand-back keep the controller's),
        ``None`` waits for as long as it takes.

        The robot's clock, as it declared it on joining, is the controller's
        (:attr:`clock`): a lockstep robot is bound alone, and a binding that
        names several robots, any of them lockstep, raises
        :class:`BindingRefused`. :attr:`binding` is the table bound.

        ``robot`` may also be an environment object: a Gymnasium environment,
        another object with ``reset()``, ``step()`` and its spaces, or an
        :class:`~rlmesh.EnvFactory`. The controller serves it in this process
        as the robot ``env``, in the controller's session or, without one, in
        a session of its own. :meth:`close` stops that server. Your
        environment stays open, and one built from a factory is closed.
        """
        if self._native is not None:
            raise SessionException(f"controller {self._name} is already bound")
        if isinstance(timeout, str) and timeout != "controller":
            raise ValueError(
                f'timeout={timeout!r}: give seconds, None or "controller" (its own)'
            )
        positional: list[str] = []
        for entry, mode in (names or {}).items():
            if mode != "positional":
                raise ValueError(
                    f'names={{{entry!r}: {mode!r}}}: only "positional" is an override; '
                    "joint name lists belong in the controller spec"
                )
            positional.append(entry)
        local = self._address is None and (robot is None or isinstance(robot, str))
        if robot is None or isinstance(robot, str):
            address, name = self._address or "", robot
        else:
            address, name = self._serve(robot), "env"
        try:
            self._native = V2Controller(
                address,
                self._name,
                self._spec_json,
                name,
                priority=self._priority,
                under=under,
                at=dict(at or {}),
                positional=positional,
                allow=list(allow or ()),
                captures=dict(captures),
                timeout_s=self._timeout if timeout == "controller" else timeout,
                wait_timeout_s=self._timeout,
                publishes_json=self._publishes_json,
            )
        except BaseException as err:
            self._release()
            if local and isinstance(err, TimeoutError):
                raise TimeoutError(
                    f"{err}; the controller joined the local session, so give "
                    "it session= when its robots are in another"
                ) from err
            raise
        self._fields = {
            cast("str", part["path"]): _fields(
                cast("list[tuple[str, str, list[int]]]", part["fields"])
            )
            for part in self._native.published_parts()
        }
        return self

    def _serve(self, target: object) -> str:
        """Serve the environment ``target`` as robot ``env`` and return its session's address."""
        from .._models._connect import (
            classify_env_target,
            factory_env,
            local_edition,
            serve_local,
        )

        refusal = TypeError(
            "bind() takes a robot's name or an environment object, not "
            f"{type(target).__name__}: for a served environment, give the "
            "controller its session= and bind its name"
        )
        try:
            kind, payload = classify_env_target(target)
        except TypeError:
            raise refusal from None
        if kind not in ("env", "factory"):
            raise refusal
        session = run_session(None) if self._address is None else self._address
        env = payload
        if kind == "factory":
            env = self._built_env = factory_env(payload)
        try:
            self._server = serve_local(
                env, _participant(session, "env"), local_edition(payload)
            )
        except BaseException:
            self._release()
            raise
        # Where the env actually serves: its session's address, or its own listener's.
        return self._server.address.rsplit("/", 1)[0]

    def _release(self) -> None:
        from .._models._connect import shutdown_env

        server, self._server = self._server, None
        env, self._built_env = self._built_env, None
        try:
            if server is not None:
                server.shutdown()
        finally:
            if env is not None:
                shutdown_env(env)

    def publish(
        self,
        path: str,
        value: object = None,
        /,
        *,
        capture_ns: int | None = None,
        **fields: object,
    ) -> int | None:
        """Publish one sample of one of the controller's own parts (``publishes``), after :meth:`bind`.

        Takes values the way :meth:`Part.publish` does, and never blocks
        on the network. Returns the sample's seq, or ``None`` when it was
        coalesced.
        """
        native = self._bound()
        if not self._fields:
            raise ValueError(
                f"controller {self._name} publishes nothing: pass publishes="
            )
        values = _sample(self._name, self._fields, path, value, fields)
        encode = self._bridge.encode
        return native.publish(path, [encode(item) for item in values], capture_ns)

    def _bound(self) -> V2Controller:
        if self._native is None:
            raise SessionException(
                f"controller {self._name} is not bound: call bind() first"
            )
        return self._native

    @property
    def binding(self) -> BindingTable:
        """The binding table in force (after :meth:`bind`): after a ``rebound`` event, the new one."""
        return BindingTable(self._bound())

    @property
    def clock(self) -> Clock:
        """The bound robot's clock (after :meth:`bind`), which :meth:`run` follows."""
        return Clock(self._bound().clock)

    def observe(self) -> Observation:
        """A controller start now; raises :class:`StartSkipped` when one is skipped."""
        return Observation(self._bound().observe(), self._bridge)

    def send(
        self, actions: Mapping[str, Any], observation: Observation
    ) -> dict[str, int | None]:
        """Send one timed chunk per action entry, computed from ``observation``.

        ``actions`` maps each action entry to its ``[chunk, ...]`` array
        (or a dict of arrays). Returns each entry's chunk seq, or ``None``
        when this controller does not hold the part's lease.
        """
        native = observation._native  # pyright: ignore[reportPrivateUsage]
        return self._bound().send(_actions(actions, self._bridge.encode), native)

    def acquire(self) -> dict[str, int]:
        """Take the binding's leases now (preempting a lower class), then keep them.

        Waits, up to the controller's ``timeout``, for the host to measure the
        clocks an edge needs, so a chunk sent right after is not rejected
        (``TimeoutError`` naming whose is missing). Returns the lease token
        per part, keyed ``robot:path`` (``{"ur10e:arm": token}``); raises :class:`SessionRefused` (``status`` ``LEASE_BUSY``,
        ``GROUP_BUSY``, ``NOT_READY``, ...) when they cannot be granted.

        It asks for parts that a higher class took, too. With several robots
        it may be granted some parts only: check the parts it returns. A part
        it was not granted stays parked, also once it is free, until
        :meth:`resume` or the next ``acquire()``. A call that is interrupted
        may still be granted.
        """
        return dict(self._bound().acquire())

    def release(self, *, to: str | None = None) -> list[HandBack] | None:
        """Give the leases back; they are not re-requested until acquire() or run().

        ``to="model"`` hands them back to the model this controller took the
        parts from (an operator letting go of a robot it took over by
        :meth:`acquire`): that controller resumes those parts, and only those,
        as if its own :meth:`resume` had been called, and reports a
        ``handed_back`` event. A plain release leaves it parked. The hand-back
        waits, up to the controller's ``timeout``, for the model to hold the parts
        again, and returns one dict per controller handed back to: ``to`` (its
        name), ``parts`` (``robot:path``) and ``taken`` (whether it held them
        again in time).

        Between the release and the model's first chunk the robot does what it
        does after any release: a position part holds its last target, any
        other runs its safe behaviour, for at most the part's ``hold_max``;
        the model's new lease then holds it, untimed, until its first chunk.

        Raises :class:`SessionRefused`, releasing nothing, when a part was taken
        from nobody (no model is parked on it) or from another class, when
        its robot is held (a hand-back never clears a hold), when the model's
        process or the session host is too old to resume on a hand-back
        (``status`` ``INCOMPATIBLE``), or when this controller holds nothing.
        """
        native = self._bound()
        if to is None:
            native.release()
            return None
        return cast("list[HandBack] | None", native.release(to))

    @property
    def holds(self) -> bool:
        """Whether this controller holds every lease its binding commands."""
        return self._bound().holds()

    def run(
        self,
        predict: Predict,
        *,
        duration: float | None = None,
        mode: RunMode = RunMode.COMMAND,
        on_step: Callable[[Step[ArrayT]], object] | None = None,
        resume: Resume | None = None,
        episodes: int | None = None,
        seed: int | None = None,
    ) -> RunStats:
        """Run the controller on this thread, on its robot's clock; returns the run's counters (:meth:`stats`).

        ``predict(obs)`` gets each start's observation and returns one
        ``[chunk, ...]`` array (or a dict of arrays) per action entry. A
        ``predict`` with two required positional parameters is called as
        ``predict(obs, controller)``, with this controller (to :meth:`publish` from
        inside it); any other with one. The choice is made once, when the
        run starts. If ``predict`` raises, the controller stops commanding,
        releases its leases and the exception propagates. ``on_step(step)``,
        if given, is called after each completed start with a :class:`Step`:
        the actions as the robot receives them, marked ``shadow`` or with
        their chunk seqs; if it raises, the run ends as when ``predict``
        raises.

        The two clocks take different settings, and each raises
        ``ValueError`` at once for the other's: ``duration``, ``mode`` and
        ``resume`` are the wall clock's, ``episodes`` and ``seed`` lockstep's.

        **Lockstep** (:attr:`clock` is ``Clock.LOCKSTEP``): runs ``episodes``
        episodes (default 1), each from the robot's reset, until it ends or
        :meth:`stop`. ``seed`` is a base seed: each episode's reset seed is
        derived from it, the robot and the episode's number exactly as
        ``Model.run_routes(..., base_seed=)`` derives it, so the same seed
        runs the same episodes through either. An env that declared the ``trial_index``
        reset option gets each episode's 0-based ordinal in it, as
        ``Model.run`` sends it. One ``predict`` per chunk: a chunk of H
        actions is H steps, their rewards summed. The controller's action rate
        sets the session time a step stands for, so ``obs.age_ms`` and
        history windows keep their meaning; nothing waits on real time, and
        no input is ever stale or missing. Arming and the lease are taken
        care of; ``mode=RunMode.SHADOW`` and ``resume`` raise. The result
        has ``clock`` ``"lockstep"``, ``starts``, ``chunks_sent`` and
        ``episodes``: one ``{"return", "steps", "terminated", "truncated"}``
        per episode.

        **Wall clock**: ``predict`` is called at most at the replan rate, one
        inference in flight; a start that falls while it runs is skipped,
        never queued. Leases are requested once the inputs are warm,
        re-requested after a lapse, a disarm or a re-arm, and released when
        the run returns. Stops after ``duration`` seconds or on
        :meth:`stop`; ``episodes`` and ``seed`` raise.

        A part a higher class takes (an operator preempting the controller) is
        parked: the controller does not take it back when the operator releases
        it or their process dies; the robot's part goes to its safe
        behaviour. A ``parked`` event names the part and who took it, starts
        are skipped as ``parked``, and :meth:`stats` lists it under
        ``parked``, until :meth:`resume` (from any thread) or the operator's
        ``release(to="model")`` hands it back (a ``handed_back`` event).
        ``resume=Resume.AUTO`` takes it back as soon as it is free
        (``Resume.MANUAL`` is the default). Raises :class:`SessionLost`
        (``reason`` ``robot_lost`` or ``host_lost``) when the robot's
        heartbeats lapse or the host is gone.

        On a session that is not armed it waits for an operator to arm it,
        commanding nothing: it warns once each time (a ``waiting_to_arm``
        event), and :meth:`stats` says so under ``waiting``.

        When an input's publisher goes away (an ``input_lost`` event) the
        starts that need it are skipped as ``publisher_gone``; when it comes
        back, restarts or declares its parts again, the controller binds again on
        its own (a ``rebound`` event) and keeps the leases it holds. A part
        that comes back as something the controller cannot read raises
        :class:`BindingRefused`, naming it and what changed.

        With ``mode=RunMode.SHADOW`` a start that cannot command (the session
        not armed, preempted, its robot held) still calls ``predict``, so its
        own published parts keep flowing and a failing model surfaces at
        once; its actions are converted and checked, and nothing is sent.
        The run commands from the first start whose inputs were read with a
        lease held, and says so on each change (``shadowing`` and
        ``commanding`` events). :meth:`stats` counts ``shadow_predictions``.
        """
        native = self._bound()
        if not isinstance(mode, RunMode):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(f"mode must be a RunMode, not {mode!r}")
        if resume is not None and not isinstance(resume, Resume):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(f"resume must be a Resume, not {resume!r}")

        bridge = self._bridge
        if _arity(predict) == 2:
            two = cast(
                "Callable[[Observation, Controller[ArrayT]], Mapping[str, Any]]",
                predict,
            )

            def call(raw: V2Observation) -> dict[str, Any]:
                return _actions(two(Observation(raw, bridge), self), bridge.encode)

        else:
            one = cast("Callable[[Observation], Mapping[str, Any]]", predict)

            def call(raw: V2Observation) -> dict[str, Any]:
                return _actions(one(Observation(raw, bridge)), bridge.encode)

        def step(raw: dict[str, Any]) -> None:
            if on_step is not None:
                on_step(Step(raw, bridge))

        native.run(
            call,
            duration,
            mode.value,
            None if on_step is None else step,
            None if resume is None else resume.value,
            episodes,
            seed,
        )
        return self.stats()

    def stop(self) -> None:
        """Ask a :meth:`run` in progress (on another thread) to return."""
        self._bound().stop()

    def health(self, *, wait: bool = False, timeout: float | None = None) -> Health:
        """The session's live link health, as the host last published it (once a second).

        The first call subscribes (nothing is received or decoded before
        it) and waits for the host's first publication; later calls return
        the newest at once, and ``wait=True`` waits for the next one. Raises
        ``TimeoutError`` past ``timeout`` seconds (default: the object's
        ``timeout``).

        Returns ``epoch``, ``host_ns`` (the host's clock when it published)
        and ``links``: one dict per attached participant, keyed by its
        name, as the host measures it. Durations are in ms, as in
        :meth:`Controller.stats` and :meth:`Part.edge_stats`:

        - ``heartbeats``, ``rtt_ms`` (the latest heartbeat round trip;
          ``None`` before one), ``jitter_ms``, ``heartbeat_gap_max_ms``,
          ``last_heartbeat_age_ms``;
        - ``offset_ms`` and ``offset_error_ms``: its clock mapping, host
          minus participant, and the mapping's error bound (``None`` until
          mapped);
        - ``health``: what it reports of itself (``ok``, ``degraded``,
          ``unhealthy``, ``unknown``);
        - robots: ``last_chunk_accepted`` and ``last_chunk_applied`` (the
          newest chunk seq, 0 for none), ``queue_depth``, ``rejected`` and
          ``rejected_by`` (chunks refused since it attached, by reason, as
          :meth:`Part.edge_stats` names them), ``clock_refused`` (one dict
          per part refusing for a clock error: ``part``, ``participant``,
          ``error_ms``, ``bound_ms``);
        - ``published``: per part it publishes (``robot:path``), samples
          ``published`` and ``coalesced``; ``last_seq_seen``: the newest seq
          it received per part it reads;
        - ``run``: a bound controller's counters from its latest report
          (``starts``, ``completions``, ``skipped`` by reason,
          ``chunks_sent``, ``pending_ms``, ``latency_p50_ms``,
          ``latency_p99_ms``, ``drifting``), else ``None``.
        """
        limit = self._timeout if timeout is None else timeout
        return cast("Health", self._bound().health(wait, limit))

    def resume(self) -> list[str]:
        """Hand the parts a higher class took back to this controller; returns them (``robot:path``).

        Safe to call from any thread while :meth:`run` is in progress on
        another. The controller asks for them again: at once when they are free,
        or once their holder lets go.
        """
        return self._bound().resume()

    def stats(self) -> RunStats:
        """The latest run's counters, its ``clock`` saying which: see :meth:`run` for a lockstep run's.

        On the wall clock: starts, completions, skips by reason, chunks sent
        and latency.

        ``aligned_to`` names the input whose publication the starts are
        phased just after (wall clock), ``phase_offset_ms`` how far.
        ``clock_refused`` says, per leased part whose edge refuses this
        controller's chunks for its clock, the measured error and the bound.
        ``waiting`` says what the controller waits for before it can command
        (the session not armed), or is ``None``. ``shadow_predictions``
        counts the starts a shadow run predicted without a lease; they are
        not ``no_lease`` skips. ``parked`` lists the parts a higher class
        took, ``robot:path``, kept from the controller until :meth:`resume` or a
        hand-back. ``inputs`` has one row per input bound to a part:
        ``entry``, ``part``, and the samples ``received`` and ``lost`` (seq
        gaps: dropped on the way) since the controller was last bound. An input
        that takes every sample (a window) also logs a warning when it
        loses some, at most every few seconds.
        """
        return cast("RunStats", self._bound().stats())

    @property
    def held(self) -> list[Held]:
        """Every robot held until re-armed by name: ``robot``, ``reason``, ``detail``, ``at_ns``, ``message``."""
        return cast("list[Held]", self._bound().held)

    def events(self) -> list[Event]:
        """Take the events reported so far: ``rate_drift``, ``inference_pending``, ``robot_held``, ``clock_refused``, ``waiting_to_arm``, ``shadowing``, ``commanding``, ``input_lost`` (with ``part``), ``rebound`` (with ``parts``), ``parked`` and ``handed_back`` (with ``part`` and ``by``)."""
        return cast("list[Event]", self._bound().events())

    def close(self) -> None:
        """Release the leases and detach, and stop the environment :meth:`bind` served."""
        try:
            if self._native is not None:
                self._native.close()
        finally:
            self._release()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        _close_leaving(self.close, exc)


#: The ``Controller`` class ``drive`` builds: a backend's, inside its ``drive``.
_driven: ContextVar[type[Controller[Any]]] = ContextVar("_driven", default=Controller)


def drive(
    spec: Mapping[str, Any],
    robot: str | None,
    predict: Predict,
    *,
    session: Host | str,
    name: str = "controller",
    priority: str = "model",
    under: str | None = None,
    at: Mapping[str, str] | None = None,
    names: Mapping[str, str] | None = None,
    allow: Sequence[Conversion] | None = None,
    duration: float | None = None,
    mode: RunMode = RunMode.COMMAND,
    on_step: Callable[[Step[Any]], object] | None = None,
    timeout: float | None = 10.0,
    publishes: Mapping[str, Any] | None = None,
    resume: Resume | None = None,
    episodes: int | None = None,
    seed: int | None = None,
    **captures: str,
) -> RunStats:
    """Bind a controller of ``spec`` to ``robot`` (``None``: every robot's view) and drive it with ``predict`` on its clock.

    Shorthand for :class:`Controller` + :meth:`Controller.bind` + :meth:`Controller.run`;
    ``predict`` may take the controller as its second argument, and the run
    takes ``duration`` on the wall clock or ``episodes`` and ``seed`` in
    lockstep, as for :meth:`Controller.run`.
    It keeps no handle: a part a higher class took stays parked for the
    rest of the run unless ``resume=Resume.AUTO``; use :class:`Controller` to
    :meth:`Controller.resume` one.
    """
    with _driven.get()(
        spec,
        session=session,
        name=name,
        priority=priority,
        timeout=timeout,
        publishes=publishes,
    ) as p:
        p.bind(
            robot,
            under=under,
            at=at,
            names=names,
            allow=allow,
            timeout=timeout,
            **captures,
        )
        return p.run(
            predict,
            duration=duration,
            mode=mode,
            on_step=on_step,
            resume=resume,
            episodes=episodes,
            seed=seed,
        )


def _rebound(  # pyright: ignore[reportUnusedFunction]
    drive: Callable[_P, RunStats], controller: type[Controller[Any]]
) -> Callable[_P, RunStats]:
    """``drive`` with the same signature, building ``controller``: a backend's ``Controller``."""

    @functools.wraps(drive)
    def rebound(*args: _P.args, **kwargs: _P.kwargs) -> RunStats:
        token = _driven.set(controller)
        try:
            return drive(*args, **kwargs)
        finally:
            _driven.reset(token)

    return rebound
