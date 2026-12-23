from __future__ import annotations

import contextlib
import dataclasses
import functools
import inspect
import os
import weakref
from collections.abc import Callable, Coroutine, Mapping, Sequence
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Generic,
    Literal,
    TypeVar,
    cast,
    overload,
)

from .._exit import living_models, serving_models
from .._load_native import load_native
from .._upgrade import (
    BIND_HAS_NO_CLOCK,
    CLOCK_SETTINGS,
    PREFETCH_LEAD,
    misplaced_keyword,
    model_session,
    removed,
    removed_keyword,
)
from .._value_conversion import FLAT_VECTOR, ValueBridge
from ..adapters.specs._codec import warn_unknown_words
from ..types import EnvTarget, LocalEnvTarget, Value, ViewArg
from ._calls import CLOSED_TEXT, ModelCalls
from ._concurrency import Concurrency, check_limit, is_async, resolve_limit
from ._construct import (
    _episode_end_hook,  # pyright: ignore[reportPrivateUsage]
    _random_only,  # pyright: ignore[reportPrivateUsage]
    _suppress_autoload,  # pyright: ignore[reportPrivateUsage]
)
from ._construct import accepts_episode_id as accepts_episode_id
from ._construct import suppress_autoload as suppress_autoload
from ._corners import (
    Corner,
    SplitCorner,
    _forward_of,  # pyright: ignore[reportPrivateUsage]
    _normalize_chunk,  # pyright: ignore[reportPrivateUsage]
    _refusing_coroutines,  # pyright: ignore[reportPrivateUsage]
    _synthesize_corners,  # pyright: ignore[reportPrivateUsage]
    _with_episode_state,  # pyright: ignore[reportPrivateUsage]
    accepts_context,
    overlapping_predicts,
    split_lanes,
)
from ._episodes import EpisodeStore
from ._instruction import text_placements, tree_set
from ._weak import weak_self, weakly

if TYPE_CHECKING:
    from datetime import timedelta

    from rlmesh._rlmesh import Clock, PyModel, ServeOptions
    from rlmesh.params import ParamSpec

    from .._server import EnvServer
    from ._binding import Binding
    from ._eval import HooksArg, NativeRunContext, RunResult

ObsT = TypeVar("ObsT")
ActT = TypeVar("ActT")
LifecycleCallback = Callable[..., None]
PredictFn = Callable[[ObsT], ActT]


def _split(preprocess: Callable[[Any], Any], corner: Corner | None) -> Corner | None:
    return None if corner is None else SplitCorner(preprocess, corner)


#: Stands for a subclass that is its own policy: holding itself would be a cycle.
_ITSELF = object()

PREDICT_CORNERS = ("predict", "predict_chunk", "predict_batch", "predict_chunk_batch")
_ModelT = TypeVar("_ModelT", bound="ModelBase[Any, Any]")

_NATIVE_CHUNK_WITHOUT_CORNER = (
    "native_chunk declares how long ONE action chunk is, but this model "
    "defines no predict_chunk() / predict_chunk_batch(). Add a chunk "
    "corner, or drop native_chunk."
)


def _is_sandbox_model(model: object) -> bool:
    return (
        callable(getattr(model, "session", None))
        and not isinstance(model, type)
        and not isinstance(model, ModelBase)
    )


@dataclasses.dataclass(frozen=True)
class BatchOptions:
    """How a served model puts predicts from several drivers into one batch (Experimental).

    The model still runs one forward at a time. A batch closes when it is full, when every route
    has a request in it, or ``batch_window_ms`` after its first request, counted from the end of a
    running forward. A model that cannot batch, with no batched corner or ``allow_fusion = False``,
    gets none. ``None`` takes the native default.

    Attributes:
        max_batch_size: The most requests in a batch; 1 turns batching off.
        batch_window_ms: How long a batch waits for more.
        batch_byte_budget: The most observation bytes in a batch.
        max_in_flight_batches: 2 lets the next batch fill while one runs.
        batch_records: A file that gets one JSON line per batch: size, wait, timing, outcome.
    """

    max_batch_size: int | None = None
    batch_window_ms: int | None = None
    batch_byte_budget: int | None = None
    max_in_flight_batches: int | None = None
    batch_records: str | os.PathLike[str] | None = None


class ModelBase(Generic[ObsT, ActT]):
    """A model: a policy you serve, or run against an env.

    Wrap a predict callable, ``Model(lambda obs: ...)``, or subclass ``Model``, override
    ``predict`` and load the weights in ``load``. ``MyModel()`` loads with ``load``'s defaults,
    ``MyModel.from_config(checkpoint=...)`` with yours.

    With a ``spec`` the model works in its own format: the adapter for each env comes from the
    spec and the env's tags.

    Args:
        source: A predict callable, a policy object, or the address of a served model
            (``"lab:7447/openpi"``). Omit it when subclassing.
        spec: A :class:`rlmesh.adapters.ModelSpec`, or :data:`rlmesh.NO_ADAPTER` to take a tagged
            env's observations as they are. Wins over the class attribute.
        on_episode_end / on_close: Win over the subclass's methods and a policy's ``reset`` and
            ``close``. No hook marks an episode's beginning: clear its state at its end.
        trust_entrypoints: Let a spec's ``module:callable`` inputs be imported.
        concurrency: See :attr:`concurrency`.

    Example::

        from rlmesh.numpy import Model

        result = Model(lambda observation: 0).run("127.0.0.1:5555", seeds=[0])
        print(result.mean_reward)
    """

    _bridge: ClassVar[ValueBridge]
    #: A ``ModelSpec``, ``NO_ADAPTER``, or ``None``.
    spec: object | None = None
    #: Declared parameters of ``load``; see :mod:`rlmesh.params`.
    params: ClassVar[ParamSpec | None] = None
    #: The workflow edition the model was written for; ``None`` is the oldest this build knows.
    edition: ClassVar[str | None] = None
    #: Where inputs go before :meth:`predict` (torch and jax only). Set it in :meth:`load`.
    device: object | None = None
    #: Whether rows of different envs may share one batched predict; ``False`` for a forward that
    #: needs batches of one size. Which rows share one depends on timing, so batch sizes, and with
    #: them the last digits on many GPUs, vary between runs.
    allow_fusion: bool = True
    #: The chunk length, read once after ``load()``. Declared, a chunk of another length fails, and
    #: so does a run that needs more actions.
    native_chunk: int | None = None
    #: How many :meth:`predict` calls may run at once, for a model that waits on I/O. An ``async``
    #: one takes 32 by default. A plain one takes one at a time unless this is set, and must then be
    #: safe to call from several threads. Calls for one episode never overlap. Not for a model with
    #: a batched corner or one that calls inner models. An ``async`` model's event loop, and the clients
    #: bound to it, live until :meth:`close`.
    concurrency: int | None = None

    #: How many actions of a chunk to play; a checkpoint may set it in ``load()``.
    execution_horizon: int | None = None
    _preprocesses: bool = False

    def _set_up_overlap(
        self,
        predict: Corner | None,
        predict_chunk: Corner | None,
        predict_batch: Corner | None,
        predict_chunk_batch: Corner | None,
        explicit: object,
    ) -> Corner | None:
        owner = type(self).__name__ if type(self) is not ModelBase else "Model"
        for name, corner in (
            ("predict_chunk", predict_chunk),
            ("predict_batch", predict_batch),
            ("predict_chunk_batch", predict_chunk_batch),
        ):
            if corner is not None and is_async(corner):
                raise TypeError(f"{owner}.{name} cannot be async: only predict can")
        self._explicit_concurrency = check_limit(explicit, owner=owner)
        declared = (
            self._explicit_concurrency
            if self._explicit_concurrency is not None
            else check_limit(type(self).concurrency, owner=owner)
        )
        self._has_batch_corner = (
            predict_batch is not None or predict_chunk_batch is not None
        )
        self._predict_concurrency: Concurrency | None = None
        self._authored_predict: Corner | None = predict
        if predict is None:
            if declared is not None and declared > 1:
                raise TypeError(f"{owner}: concurrency overlaps predict(); define one")
            return None
        if not is_async(predict):
            self._check_overlap(owner, declared or 1, asynchronous=False)
            return _refusing_coroutines(predict, owner)
        self._check_overlap(owner, declared, asynchronous=True)
        self._predict_concurrency = self._ending_with_model(
            Concurrency(
                resolve_limit(declared, asynchronous=True, owner=owner),
                asynchronous=True,
                name=owner,
            )
        )
        return self._predict_concurrency.sync(
            cast("Callable[..., Coroutine[Any, Any, Any]]", predict)
        )

    def _check_preprocesses(
        self,
        preprocess: Callable[[Any], Any] | None,
        preprocess_batch: Callable[[Any], Any] | None,
        rows: tuple[Corner | None, Corner | None],
        batches: tuple[Corner | None, Corner | None],
    ) -> None:
        owner = type(self).__name__ if type(self) is not ModelBase else "Model"
        for name, fn in (
            ("preprocess", preprocess),
            ("preprocess_batch", preprocess_batch),
        ):
            if fn is not None and is_async(fn):
                raise TypeError(
                    f"{owner}.{name} cannot be async: it runs on its own thread, "
                    "outside the model's lock"
                )
        if preprocess is not None and all(corner is None for corner in rows):
            raise TypeError(
                f"{owner}.preprocess preprocesses the observation of predict() or "
                "predict_chunk(), and the model defines neither; define "
                "preprocess_batch() for predict_batch() or predict_chunk_batch()"
            )
        if preprocess_batch is not None and all(corner is None for corner in batches):
            raise TypeError(
                f"{owner}.preprocess_batch preprocesses the batch of predict_batch() or "
                "predict_chunk_batch(), and the model defines neither; define "
                "preprocess() for predict() or predict_chunk()"
            )
        self._preprocesses = preprocess is not None or preprocess_batch is not None
        if self._preprocesses and self._predict_concurrency is not None:
            raise TypeError(
                f"{owner}: an async predict overlaps predict() calls, and a model with "
                "preprocess or preprocess_batch overlaps its preprocess with one forward "
                "instead; define one or the other"
            )

    def _gated(self, corner: Corner | None) -> Corner | None:
        """``corner`` with its calls through the model's gate; a preprocess stage stays outside it."""
        if not isinstance(corner, SplitCorner):
            return self._call_gate.gated(corner)
        preprocess = corner.preprocess
        calls = self._call_gate

        def gated_preprocess(observation: object) -> object:
            if calls.closed:
                raise RuntimeError(CLOSED_TEXT)
            with calls.preprocess:
                return preprocess(observation)

        return SplitCorner(
            gated_preprocess, cast("Corner", calls.gated(corner.forward))
        )

    def _check_overlap(
        self, owner: str, limit: int | None, *, asynchronous: bool
    ) -> None:
        if not asynchronous and (limit is None or limit == 1):
            return
        if self._has_batch_corner:
            what = "an async predict" if asynchronous else "concurrency"
            raise TypeError(
                f"{owner}: {what} overlaps predict() calls, and a model with "
                "predict_batch or predict_chunk_batch batches them instead; "
                "define one or the other"
            )

    def _resolve_concurrency(self, *, inner_models: bool) -> Concurrency | None:
        owner = type(self).__name__ if type(self) is not ModelBase else "Model"
        declared = self._explicit_concurrency
        policy = getattr(self._authored_policy, "concurrency", None)
        for source in (vars(self).get("concurrency"), policy):
            if declared is None:
                declared = check_limit(source, owner=owner)
        if declared is None:
            declared = check_limit(type(self).concurrency, owner=owner)
        concurrency = self._predict_concurrency
        asynchronous = concurrency is not None and concurrency.asynchronous
        limit = resolve_limit(declared, asynchronous=asynchronous, owner=owner)
        self._check_overlap(owner, limit, asynchronous=asynchronous)
        if self._preprocesses and limit > 1:
            raise TypeError(
                f"{owner}: concurrency overlaps predict() calls, and a model with "
                "preprocess or preprocess_batch overlaps its preprocess with one forward instead; "
                "define one or the other"
            )
        if inner_models and (asynchronous or limit > 1):
            raise TypeError(
                f"{owner} calls inner models, which run inside one predict at a time: "
                "use a plain predict without concurrency"
            )
        if concurrency is not None:
            concurrency.limit = limit
        elif limit > 1:
            concurrency = self._ending_with_model(
                Concurrency(limit, asynchronous=False, name=owner)
            )
            self._predict_concurrency = concurrency
        if concurrency is not None:
            self._call_gate.also_inside(concurrency.owns_current_thread)
        return concurrency

    def _ending_with_model(self, concurrency: Concurrency) -> Concurrency:
        weakref.finalize(self, concurrency.abandon).atexit = False
        return concurrency

    def _take_served_address(self, address: str) -> Callable[[object], object]:
        from .._client._endpoint import redact_address
        from .._rlmesh import parse_address, refused_address

        shown = redact_address(address)
        if why := refused_address(address, "policy"):
            raise ValueError(f"Model: {why}")
        parsed = parse_address(address)
        if not parsed.get("participant"):
            raise ValueError(
                f"Model({shown!r}) names no model: end the address with the model's "
                "name, e.g. 'lab:7447/openpi'"
            )
        self._served_address = address

        def served_only(observation: object) -> object:
            raise TypeError(
                f"Model({shown!r}) is served elsewhere and predicts per env: run it, "
                "bind it to a target, or serve it"
            )

        return served_only

    @classmethod
    def describe(cls) -> dict[str, Any]:
        """This model's metadata; see :func:`rlmesh.describe`."""
        from .._describe import describe

        return describe(cls, kind="model")

    @classmethod
    def from_config(cls: type[_ModelT], **config: Any) -> _ModelT:
        """Build this model with ``load(**config)`` instead of ``load``'s defaults.

        The keywords are checked against ``load``'s signature and :attr:`params` first, and a wrong
        one raises :class:`~rlmesh.params.ParamError`. A served model is built the same way.
        """
        if all(
            getattr(cls, name) is getattr(ModelBase, name) for name in PREDICT_CORNERS
        ):
            raise TypeError(
                f"{cls.__name__}.from_config() needs an authored Model subclass "
                "(one that implements predict() or another predict corner); wrap "
                "an existing policy with Model(predict, spec=...) instead."
            )
        from .._bootstrap.loaders import construct_authored_model

        return cast("_ModelT", construct_authored_model(cls, **config))

    @overload
    def __init__(
        self,
        source: type[Any],
        *,
        spec: object | None = None,
        on_episode_end: LifecycleCallback | None = None,
        on_close: LifecycleCallback | None = None,
        trust_entrypoints: bool = False,
        concurrency: int | None = None,
    ) -> None: ...
    @overload
    def __init__(
        self,
        source: PredictFn[ObsT, ActT],
        *,
        spec: object | None = None,
        on_episode_end: LifecycleCallback | None = None,
        on_close: LifecycleCallback | None = None,
        trust_entrypoints: bool = False,
        concurrency: int | None = None,
    ) -> None: ...
    @overload
    def __init__(
        self,
        source: object | None = None,
        *,
        spec: object | None = None,
        on_episode_end: LifecycleCallback | None = None,
        on_close: LifecycleCallback | None = None,
        trust_entrypoints: bool = False,
        concurrency: int | None = None,
    ) -> None: ...
    def __init__(
        self,
        source: Callable[..., object] | object | None = None,
        *,
        spec: object | None = None,
        on_episode_end: LifecycleCallback | None = None,
        on_close: LifecycleCallback | None = None,
        trust_entrypoints: bool = False,
        concurrency: int | None = None,
    ) -> None:
        self._call_gate = ModelCalls()
        living_models[id(self)] = self
        self._bridge.ensure_available()

        def _overridden(method_name: str) -> Corner | None:
            if getattr(type(self), method_name) is getattr(ModelBase, method_name):
                return None
            return cast("Corner", weakly(self, getattr(self, method_name)))

        corners = {name: _overridden(name) for name in PREDICT_CORNERS}
        self._served_address: str | None = None
        self._samples_randomly = False
        from ._coerce import RANDOM_SAMPLE

        if source is RANDOM_SAMPLE:
            self._samples_randomly = True
            source = _random_only
        if isinstance(source, str):
            source = self._take_served_address(source)
        autoload = False

        if source is None and any(fn is not None for fn in corners.values()):
            autoload = not _suppress_autoload.get()
            resolved_spec = spec if spec is not None else type(self).spec
            coerced_on_episode_end: LifecycleCallback | None = weakly(
                self, self.on_episode_end
            )
            # An authored close() is the public close; as a hook, super().close() would fire it twice.
            coerced_on_close: LifecycleCallback | None = None
            policy: object = self
            raw_predict: Corner | None = corners["predict"]
            raw_predict_chunk = corners["predict_chunk"]
            raw_predict_batch = corners["predict_batch"]
            raw_predict_chunk_batch = corners["predict_chunk_batch"]
            raw_preprocess = _overridden("preprocess")
            raw_preprocess_batch = _overridden("preprocess_batch")
        elif source is None:
            raise TypeError(
                "Model() needs a predict callable, e.g. Model(lambda obs: ...), or "
                "subclass Model and override predict() (or predict_chunk / "
                "predict_batch / predict_chunk_batch)."
            )
        else:
            if isinstance(source, ModelBase) or (
                isinstance(source, type) and issubclass(source, ModelBase)
            ):
                raise TypeError(
                    "Model received a Model as its source. Instantiate your Model "
                    "subclass directly (it builds its own worker), or pass a predict "
                    "callable."
                )
            from ._coerce import coerce_model

            coerced = coerce_model(source, spec=spec)
            raw_predict = coerced.predict
            raw_predict_chunk = coerced.predict_chunk
            raw_predict_batch = coerced.predict_batch
            raw_predict_chunk_batch = coerced.predict_chunk_batch
            raw_preprocess = coerced.preprocess
            raw_preprocess_batch = coerced.preprocess_batch
            resolved_spec = coerced.spec
            coerced_on_episode_end = coerced.on_episode_end
            coerced_on_close = coerced.on_close
            policy = coerced.policy

        raw_predict = self._set_up_overlap(
            raw_predict,
            raw_predict_chunk,
            raw_predict_batch,
            raw_predict_chunk_batch,
            concurrency,
        )
        self._check_preprocesses(
            raw_preprocess,
            raw_preprocess_batch,
            (raw_predict, raw_predict_chunk),
            (raw_predict_batch, raw_predict_chunk_batch),
        )
        raw_predict_chunk = _normalize_chunk(raw_predict_chunk)
        raw_predict_chunk_batch = _normalize_chunk(raw_predict_chunk_batch)

        self._episode_store = EpisodeStore(
            _episode_end_hook(
                on_episode_end if on_episode_end is not None else coerced_on_episode_end
            ),
            bridge=self._bridge,
        )
        raw_predict = _with_episode_state(
            self._episode_store, raw_predict, arity=1, batched=False
        )
        raw_predict_chunk = _with_episode_state(
            self._episode_store, raw_predict_chunk, arity=2, batched=False
        )
        raw_predict_batch = _with_episode_state(
            self._episode_store, raw_predict_batch, arity=1, batched=True
        )
        raw_predict_chunk_batch = _with_episode_state(
            self._episode_store, raw_predict_chunk_batch, arity=2, batched=True
        )

        if raw_preprocess is not None:
            raw_predict = _split(raw_preprocess, raw_predict)
            raw_predict_chunk = _split(raw_preprocess, raw_predict_chunk)
        if raw_preprocess_batch is not None:
            raw_predict_batch = _split(raw_preprocess_batch, raw_predict_batch)
            raw_predict_chunk_batch = _split(
                raw_preprocess_batch, raw_predict_chunk_batch
            )

        raw_predict, raw_predict_chunk, raw_predict_batch, raw_predict_chunk_batch = (
            _synthesize_corners(
                self._bridge,
                raw_predict,
                raw_predict_chunk,
                raw_predict_batch,
                raw_predict_chunk_batch,
                weakly(self, self._native_chunk),
                weakly(self, self._action_space),
            )
        )
        if raw_predict is None:
            raise TypeError(
                "could not derive predict(): define predict(), or a corner it can be "
                "derived from (a chunk-only model on the raw Value bridge needs an "
                "explicit predict())."
            )
        self._has_chunk_corner = (
            raw_predict_chunk is not None or raw_predict_chunk_batch is not None
        )
        if (
            getattr(type(policy), "native_chunk", None) is not None
            and not self._has_chunk_corner
        ):
            raise TypeError(_NATIVE_CHUNK_WITHOUT_CORNER)

        self._raw_predict = cast("PredictFn[ObsT, ActT]", self._gated(raw_predict))
        self._raw_predict_chunk = self._gated(raw_predict_chunk)
        self._raw_predict_batch = self._gated(raw_predict_batch)
        self._raw_predict_chunk_batch = self._gated(raw_predict_chunk_batch)
        self.spec = resolved_spec
        warn_unknown_words(resolved_spec, stacklevel=3)
        self._wrapped_policy = _ITSELF if policy is self else policy
        self._edition_source: object = source if policy is None else None
        self._on_close = on_close if on_close is not None else coerced_on_close
        episodes = self._episode_store
        calls = self._call_gate

        def end_episode(episode_id: str = "") -> None:
            calls.hook(episodes.end, episode_id)

        def drop_env(env_id: str) -> None:
            calls.hook(episodes.drop_env, env_id)

        self._on_episode_end: LifecycleCallback = end_episode
        self._drop_env_entries: Callable[[str], None] = drop_env
        self._trust_entrypoints = trust_entrypoints
        self._native_worker: PyModel | None = None
        self._native_worker_spec: object = None
        self._run_instruction: str | None = None
        self._native_run: NativeRunContext | None = None
        self._loaded_native_chunk: int | None = None
        self._loaded_execution_horizon: int | None = None
        self._loaded_allow_fusion = True
        if autoload and self.__dict__.get("_constructing"):
            # Inside an authored __init__ the outermost one loads once it
            # returns, so load() sees everything it set.
            self._load_pending = True
        else:
            if autoload:
                self.load()
            if autoload or policy is not self:
                self._read_declarations()

    @property
    def _authored_policy(self) -> object | None:
        return self if self._wrapped_policy is _ITSELF else self._wrapped_policy

    def _read_declarations(self) -> None:
        """Read what ``load()`` may have set, once, and refuse a declaration that cannot hold."""
        policy = self._authored_policy
        native_chunk = (
            getattr(policy, "native_chunk", None) if policy is not None else None
        )
        allow_fusion = (
            bool(getattr(policy, "allow_fusion", True)) if policy is not None else True
        )
        if native_chunk is not None:
            if not self._has_chunk_corner:
                raise TypeError(_NATIVE_CHUNK_WITHOUT_CORNER)
            if int(native_chunk) < 1:
                raise ValueError(
                    "native_chunk must be >= 1 (or None when undeclared), got "
                    f"{native_chunk!r}"
                )
            native_chunk = int(native_chunk)
        self._loaded_native_chunk = native_chunk
        loaded = (
            getattr(policy, "execution_horizon", None) if policy is not None else None
        )
        if loaded is not None:
            load_native("check_execution_horizon")(loaded, native_chunk)
        self._loaded_execution_horizon = loaded
        self._loaded_allow_fusion = allow_fusion
        if policy is not self and policy is not None:
            self.native_chunk = native_chunk
            self.execution_horizon = loaded
            self.allow_fusion = allow_fusion
            from .._editions import edition_declared_by

            declared = edition_declared_by(policy, checked=False)
            self._copied_edition = declared
            setattr(self, "edition", declared)  # noqa: B010

    def _timing_execution(self) -> object:
        from ..adapters import ModelSpec

        return self.spec.timing.execution if isinstance(self.spec, ModelSpec) else None

    def _action_space(self, contexts: Sequence[Any] | None) -> object:
        from ..adapters import ModelSpec

        if isinstance(self.spec, ModelSpec):
            return FLAT_VECTOR
        contract = contexts[0].get("env_contract") if contexts else None
        return getattr(contract, "action_space", None)

    def _native_chunk(self) -> int | None:
        return self._loaded_native_chunk

    def _payload_to_device(self, value: object) -> object:
        """At predict time: ``load`` sets ``device`` after the worker is built."""
        return self._bridge.to_device(value, self.device)

    def _require_device_support(self) -> None:
        if self.device is not None and not self._bridge.supports_device():
            raise ValueError(
                "device=... requires a torch/jax model; this model's framework "
                "(numpy / raw Value) has no device."
            )

    def load(self, **kwargs: Any) -> None:
        """Load the weights here; a subclass hook that does nothing by default.

        Runs once, after the subclass's own ``__init__`` has ended. Its parameters come from
        :meth:`from_config`: ``MyModel(variant="b")`` is refused.
        """

    def predict(self, observation: ObsT) -> ActT:
        """Map one observation to an action. Override it, as a plain method or ``async`` (see ``concurrency``).

        On a vector env, a model with neither a spec nor :meth:`predict_batch` gets the whole batch
        here, and answers as :meth:`predict_batch` does.

        On a model you did not subclass it works only from the ``predict`` of another model that holds
        it as an attribute and has no spec: it then answers that model's current episode, in the
        env's format.
        """
        from .._load_native import load_native

        try:
            action = load_native("nested_predict")(
                id(self), self._bridge.encode(observation)
            )
        except LookupError:
            if self._served_address is not None:
                from .._client._endpoint import redact_address

                raise TypeError(
                    f"Model({redact_address(self._served_address)!r}) is served elsewhere and "
                    "predicts per env: run it, bind it to a target, serve it, or "
                    "call it from the predict of a model that holds it and has no spec "
                    "(or spec = NO_ADAPTER on a tagged env)"
                ) from None
            raise NotImplementedError(
                f"{type(self).__name__}.predict() runs only as another model's inner "
                "model, and no such predict is running: override predict() in a Model "
                "subclass, or hold this model as an attribute of a model with no spec "
                "and call it from that model's predict() while a run, bind or serve "
                "drives it on a single env, not a vector env. On a tagged env the "
                "holding model takes spec = NO_ADAPTER and this model carries the "
                "ModelSpec (or NO_ADAPTER)"
            ) from None
        return cast(ActT, self._bridge.decode(action))

    def reset_options(self, episode: Mapping[str, Any]) -> Mapping[str, Any] | None:
        """Optional: options to add to the env reset that starts ``episode``.

        ``episode`` holds ``episode_id``, ``seed`` and ``trial_index``. The runtime's own keys win a
        clash, a reset of several lanes gets a list per key, and an env that resets itself gets none.
        """
        return None

    def predict_chunk(self, observation: ObsT) -> ActT:
        """Optional: map one observation to a chunk of actions (leading axis = chunk).

        Return the model's whole chunk: the runtime plays the first of its actions, one per step, and
        asks again. A decoder that can stop early may take ``execution_horizon: int = 1`` as second
        or keyword-only parameter: how many actions the runtime needs.

        For a ``Tuple`` action space return a list of one tuple for each step, as ``list(actions)``
        is, or a tuple of the parts, each a chunk. ``tuple(actions)`` is read as the parts. A part that
        is itself a ``Tuple`` follows the same rule. ``tuple(zip(*actions))`` gives the parts only when
        none of them is a ``Tuple`` or a ``Dict``.
        """
        raise NotImplementedError(
            "this model does not emit action chunks; override predict_chunk() to "
            "return a chunk (leading axis = chunk), or use predict() per step."
        )

    def predict_batch(self, observations: ObsT) -> ActT:
        """Optional: one forward for all lanes of a vector env, or for several envs.

        Every leaf has a leading batch axis, ``{key: array[N, ...]}``, and so does what you return, or
        return a list of N actions. A text leaf is a list of N strings. Plain ``rlmesh.Model`` gets
        and returns a list of N observations instead.

        For a ``Tuple`` action space return a list of one tuple for each lane, as ``list(actions)``
        is, or a tuple of the parts, each batched. ``tuple(actions)`` is read as the parts. A part that
        is itself a ``Tuple`` follows the same rule. ``tuple(zip(*actions))`` gives the parts only when
        none of them is a ``Tuple`` or a ``Dict``.
        """
        raise NotImplementedError(
            "this model does not define predict_batch(): on a vector env, a model with "
            "a spec or with overlapping predicts (async, or concurrency above 1) gets "
            "one lane per predict() call, and any other model without "
            "predict_chunk_batch() gets the whole batch in predict() and returns one "
            "action per lane"
        )

    def predict_chunk_batch(self, observations: ObsT) -> ActT:
        """Optional: :meth:`predict_batch` for chunks: returns leaves of ``[N, chunk, ...]``.

        It may take ``execution_horizon``, as :meth:`predict_chunk` may.
        """
        raise NotImplementedError(
            "this model does not define a batched predict_chunk_batch(); use "
            "predict_chunk() (per lane) or predict_batch()."
        )

    def preprocess(self, observation: ObsT) -> object:
        """Optional: the CPU half of :meth:`predict` and :meth:`predict_chunk`, which then receive what it returns.

        It runs on its own thread, outside the model's lock, while the batch before it is in its
        forward. It must not touch per-episode state, and it cannot be ``async`` or go with
        ``concurrency`` or an ``async`` predict. A model without a ``spec`` runs it right before the forward, with no overlap.
        """
        raise NotImplementedError("this model defines no preprocess stage")

    def preprocess_batch(self, observations: ObsT) -> object:
        """Optional: :meth:`preprocess` for :meth:`predict_batch` and :meth:`predict_chunk_batch`."""
        raise NotImplementedError("this model defines no batched preprocess stage")

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        from .._editions import declared_on

        declared_on(cls)
        authored_init = cls.__dict__.get("__init__")
        if callable(authored_init):

            @functools.wraps(authored_init)
            def init(self: ModelBase[Any, Any], *args: Any, **kwargs: Any) -> None:
                if kwargs:
                    _refuse_load_keywords(type(self), kwargs)
                outermost = not self.__dict__.get("_constructing")
                self.__dict__["_constructing"] = True
                try:
                    authored_init(self, *args, **kwargs)
                    if "_call_gate" not in self.__dict__:
                        super(cls, self).__init__()
                finally:
                    if outermost:
                        del self.__dict__["_constructing"]
                if outermost and self.__dict__.pop("_load_pending", False):
                    self.load()
                    self._read_declarations()

            cls.__init__ = init  # type: ignore[method-assign]
        else:
            inherited: Callable[..., None] = cls.__init__

            @functools.wraps(inherited)
            def checked(self: ModelBase[Any, Any], *args: Any, **kwargs: Any) -> None:
                if kwargs:
                    _refuse_load_keywords(type(self), kwargs)
                inherited(self, *args, **kwargs)

            cls.__init__ = checked  # type: ignore[method-assign]
        authored_close = cls.__dict__.get("close")
        if callable(authored_close):

            @functools.wraps(authored_close)
            def close(self: ModelBase[Any, Any], *args: Any, **kwargs: Any) -> None:
                if self._call_gate.closing_here():
                    authored_close(self, *args, **kwargs)
                    return
                self._close_with(
                    functools.partial(authored_close, self, *args, **kwargs)
                )

            cls.close = close  # type: ignore[method-assign]
        if "reset" in cls.__dict__:
            raise TypeError(
                f"{cls.__name__}.reset is never called: the Model episode hook is "
                "on_episode_end(self, episode_id='') (a wrapped policy object's "
                "reset() is still honored)"
            )

    def on_episode_end(self, episode_id: str = "") -> None:
        """Optional: clear what the model keeps for an episode; called when it ends.

        ``episode_id`` tells interleaved episodes apart. ``def on_episode_end(self)`` works too.
        """

    def close(self) -> None:
        """End the model's life: stop its serve, wait for calls in progress, fire the close hook once.

        Every later call raises ``RuntimeError``. ``run`` never closes a model, and a model that is
        dropped unclosed fires no hook. Override it to unload weights.
        """
        if self._call_gate.closing_here():
            return
        self._close_with(None)

    def _overlapping_predicts(
        self, concurrency: Concurrency, observe: Callable[[Value], Any]
    ) -> Callable[[list[Value], list[Mapping[str, Any]]], list[Value]]:
        """A row whose predict raised holds its exception; with a spec the first one fails the whole call."""
        return overlapping_predicts(
            cast("Corner", self._authored_predict),
            self._bridge,
            self._episode_store,
            concurrency,
            observe,
        )

    def _renew_in_child(self) -> None:
        self._call_gate.renew_in_child()
        # Another thread may have been making this model.
        concurrency: Concurrency | None = getattr(self, "_predict_concurrency", None)
        if concurrency is not None:
            concurrency.renew_in_child()
        # The parent's may be in a run that ends in the parent only.
        self._native_worker = None

    def _close_with(self, authored: Callable[[], object] | None) -> None:
        calls = self._call_gate
        if not calls.begin_close():
            return
        try:
            hook = self._on_close if self._on_close is not None else authored
            if hook is not None:
                calls.run_close_hook(hook)
        finally:
            calls.finish_close()
            if self._predict_concurrency is not None:
                self._predict_concurrency.close()
            self._native_worker = None

    def _install_worker(self) -> PyModel:
        """The native worker, built at the first serve, run or bind, and again when :attr:`spec` changed."""
        spec = self.spec
        previous = self._native_worker
        if previous is not None and self._native_worker_spec is spec:
            return previous
        from .._load_native import load_native
        from ..adapters import ModelSpec
        from ..adapters.resolver import spec_text
        from ._eval import resolve_adapter

        if self._served_address is not None:
            served: PyModel = load_native("PyModel").served(
                self._served_address,
                timing_execution=self._timing_execution(),
            )
            self._native_worker, self._native_worker_spec = served, spec
            return served
        if self._samples_randomly:
            random: PyModel = load_native("PyModel").random_sample()
            self._native_worker, self._native_worker_spec = random, spec
            return random

        # The callbacks below may not keep the model alive, as the model keeps them.
        model = weak_self(self)
        bridge = self._bridge
        raw_predict = self._raw_predict

        def said() -> str | None:
            return spec_text(spec) if isinstance(spec, ModelSpec) else None

        def configure(env_contract: object) -> object:
            """``trust_entrypoints`` is read here, not when the worker is built: a run's override is that run's."""
            this = model()
            adapter = resolve_adapter(
                spec,
                cast("Any", env_contract),
                trust_entrypoints=this._trust_entrypoints,
            )
            if this._native_run is not None:
                this._native_run.contract = env_contract
            return adapter.serve_route(bridge) if adapter is not None else None

        placements = text_placements(spec)

        def observe(observation: Value) -> Any:
            this = model()
            payload = this._payload_to_device(bridge.decode(observation))
            instruction = this._run_instruction
            if instruction is not None:
                for placement in placements:
                    value: Any = [instruction] if placement.as_list else instruction
                    payload = tree_set(payload, placement.segments, value)
            return payload

        def preprocess_of(
            corner: Corner | None, batched: bool
        ) -> Callable[[Any], object] | None:
            if not isinstance(corner, SplitCorner):
                return None
            preprocess = corner.preprocess
            if batched:
                return lambda observations: preprocess(
                    bridge.tree_stack([observe(o) for o in observations])
                )
            return lambda observation: preprocess(observe(observation))

        preprocess_fns = {
            "preprocess_fn": preprocess_of(raw_predict, False),
            "preprocess_chunk_fn": preprocess_of(self._raw_predict_chunk, False),
            "preprocess_batch_fn": preprocess_of(self._raw_predict_batch, True),
            "preprocess_chunk_batch_fn": preprocess_of(
                self._raw_predict_chunk_batch, True
            ),
        }

        def forward_of(corner: Corner) -> tuple[Corner, Callable[[Any], Any]]:
            if isinstance(corner, SplitCorner):
                return corner.forward, lambda preprocessed: preprocessed
            return corner, observe

        predict_call, predict_input = forward_of(cast("Corner", raw_predict))
        raw_predict_takes_context = accepts_context(predict_call, 1)

        def predict_neutral(
            observation: Value, context: Mapping[str, Any] | None = None
        ) -> Value:
            decoded = predict_input(observation)
            if context is not None and raw_predict_takes_context:
                action = predict_call(decoded, context)
            else:
                action = predict_call(decoded)
            return bridge.encode(action)

        raw_predict_chunk = self._raw_predict_chunk
        predict_chunk_neutral: Callable[..., Value] | None = None
        if raw_predict_chunk is not None:
            chunk_fn, chunk_input = forward_of(raw_predict_chunk)
            chunk_fn_takes_context = accepts_context(chunk_fn, 2)

            def _predict_chunk_neutral(
                observation: Value,
                horizon: int,
                context: Mapping[str, Any] | None = None,
            ) -> Value:
                decoded = chunk_input(observation)
                if context is not None and chunk_fn_takes_context:
                    chunk = chunk_fn(decoded, horizon, context)
                else:
                    chunk = chunk_fn(decoded, horizon)
                return bridge.encode(chunk)

            predict_chunk_neutral = _predict_chunk_neutral

        def batch_input(
            corner: Corner,
        ) -> Callable[[Any, list[Mapping[str, Any]]], tuple[object, int] | None]:
            if isinstance(corner, SplitCorner):
                return lambda preprocessed, context: (preprocessed, len(context))

            def fused(
                observations: Any, _context: list[Mapping[str, Any]]
            ) -> tuple[object, int] | None:
                if not observations:
                    return None
                rows = cast("list[Value]", observations)
                return bridge.tree_stack([observe(o) for o in rows]), len(rows)

            return fused

        space_of = weakly(self, self._action_space)
        raw_predict_batch = self._raw_predict_batch
        predict_batch_neutral: (
            Callable[[Any, list[Mapping[str, Any]]], list[Value]] | None
        ) = None
        if raw_predict_batch is not None:
            batch_fn = _forward_of(raw_predict_batch)
            batch_fused = batch_input(raw_predict_batch)
            batch_fn_takes_context = accepts_context(batch_fn, 1)

            def _predict_batch_neutral(
                observations: Any, context: list[Mapping[str, Any]]
            ) -> list[Value]:
                fused = batch_fused(observations, context)
                if fused is None:
                    return []
                batch, rows = fused
                actions = (
                    batch_fn(batch, context)
                    if batch_fn_takes_context
                    else batch_fn(batch)
                )
                parts = split_lanes(bridge, actions, rows, space_of, context)
                return [bridge.encode(a) for a in parts]

            predict_batch_neutral = _predict_batch_neutral

        parts: list[ModelBase[Any, Any]] = [
            part
            for part in vars(self).values()
            if isinstance(part, ModelBase) and part is not self
        ]
        concurrency = self._resolve_concurrency(inner_models=bool(parts))
        overlaps = concurrency is not None and concurrency.limit > 1
        if overlaps:
            predict_batch_neutral = self._call_gate.gated(
                self._overlapping_predicts(cast("Concurrency", concurrency), observe)
            )

        raw_predict_chunk_batch = self._raw_predict_chunk_batch
        predict_chunk_batch_neutral: (
            Callable[[Any, int, list[Mapping[str, Any]]], list[Value]] | None
        ) = None
        if raw_predict_chunk_batch is not None:
            chunk_batch_fn = _forward_of(raw_predict_chunk_batch)
            chunk_batch_fused = batch_input(raw_predict_chunk_batch)
            chunk_batch_fn_takes_context = accepts_context(chunk_batch_fn, 2)

            def _predict_chunk_batch_neutral(
                observations: Any,
                horizon: int,
                context: list[Mapping[str, Any]],
            ) -> list[Value]:
                fused = chunk_batch_fused(observations, context)
                if fused is None:
                    return []
                batch, rows = fused
                chunks = (
                    chunk_batch_fn(batch, horizon, context)
                    if chunk_batch_fn_takes_context
                    else chunk_batch_fn(batch, horizon)
                )
                parts = split_lanes(
                    bridge, chunks, rows, space_of, context, chunks=True
                )
                return [bridge.encode(c) for c in parts]

            predict_chunk_batch_neutral = _predict_chunk_batch_neutral

        defines = next(c for c in type(self).__mro__ if "reset_options" in c.__dict__)
        reset_options = cast(
            "Callable[[Mapping[str, Any]], object] | None",
            self._call_gate.gated(weakly(self, self.reset_options))
            if defines is not ModelBase
            else None,
        )
        worker: PyModel = load_native("PyModel")(
            predict_fn=predict_neutral,
            reset_options_fn=reset_options,
            configure_fn=configure,
            on_episode_end=self._on_episode_end,
            predict_chunk_fn=predict_chunk_neutral,
            predict_batch_fn=predict_batch_neutral,
            predict_chunk_batch_fn=predict_chunk_batch_neutral,
            allow_fusion=self._loaded_allow_fusion,
            stacks_batches=not overlaps and bridge.stacks,
            native_chunk=self._native_chunk(),
            execution_horizon=self._loaded_execution_horizon,
            timing_execution=self._timing_execution(),
            spec_fn=said,
            replaces=previous,
            on_route_drop=self._drop_env_entries,
            name=self._error_name(),
            **preprocess_fns,
        )
        inners = [(id(part), part._install_worker()) for part in parts]
        if inners:
            worker.set_inner_models(inners)
        self._native_worker, self._native_worker_spec = worker, spec
        return worker

    @removed_keyword("prefetch_lead", PREFETCH_LEAD)
    @misplaced_keyword("replan_every", CLOCK_SETTINGS["replan_every"])
    @misplaced_keyword("latency", CLOCK_SETTINGS["latency"])
    def run(
        self,
        env_or_address: LocalEnvTarget,
        *,
        seeds: Sequence[int] | None = None,
        episodes: int | None = None,
        max_episode_steps: int | None = None,
        max_episode_seconds: float | None = None,
        hooks: HooksArg = None,
        instruction: str | None = None,
        close_env: bool = False,
        trust_entrypoints: bool | None = None,
        clock: Clock | None = None,
        trial_index_base: int = 0,
        view: ViewArg = None,
        duration: float | str | timedelta | None = None,
        mode: Literal["command", "shadow"] | None = None,
        priority: Literal["scripted", "model", "operator"] | None = None,
        resume: Literal["manual", "auto"] | None = None,
    ) -> RunResult:
        """Drive this model against an env, or a robot on the wall clock, and return its :class:`RunResult`.

        ``env_or_address`` is an address, an :class:`~rlmesh.EnvServer`, a
        :class:`~rlmesh.SandboxEnv`, an :class:`~rlmesh.EnvFactory` or an env object, served in this
        process for the run. An open ``RemoteEnv`` is refused, since it holds its env. The model and
        your env stay usable afterwards; ``close_env`` closes the env.

        ``clock`` is ``Clock.stepped()`` by default: the env waits for the model.
        ``Clock.stepped(replan_every=8)`` plays 8 actions of each chunk before it asks again.
        ``latency=2`` charges 2 ticks to each chunk after an episode's first: it is computed from the
        observation 2 ticks before and starts with its third action, so the result does not compare to
        a run without latency. Both take ticks, or a time (``"100ms"``) when the env declares its
        tick rate.

        **On a robot.** ``Clock.wall()`` drives one robot, at its address
        (``session/robot``), until ``duration`` passes. The robot keeps its own
        time, so a late action is a dropped one. Experimental.

        - The model's :class:`~rlmesh.adapters.ModelSpec` binds to the robot's
          parts by role. The run commands only the parts the spec's outputs
          name, so two runs can drive two parts of one robot.
          :attr:`RunResult.advisories <rlmesh.RunResult.advisories>` lists the
          part behind each role. A model with ``spec=NO_ADAPTER`` drives every
          commandable part with the values it answers.
        - Two arms under one model are one robot, with a part for each such
          as ``left_arm`` and ``right_arm``, which the spec tells apart by
          ``part=LEFT_ARM`` and ``part=RIGHT_ARM``. One model cannot drive two
          robot programs at once.
        - What the spec and the robot say of a value must agree: its ``unit``,
          a gripper's ``polarity`` and ``range``, the order of joints
          (``labels``), a pose's ``frame`` and ``reference``. What only one of
          them says is refused before the run takes the robot, with the lines
          to add to the spec. So is a spec whose ``unit``, ``scale``,
          ``range`` and ``threshold`` together do not give what each one says,
          with the lines that say it once.
        - A value with a ``unit`` is converted by it alone. Its ``range`` is
          not mapped onto the robot's limits.
        - What nothing can check is in :attr:`RunResult.advisories
          <rlmesh.RunResult.advisories>` and in the log, with what to do about
          it: where a joint's zero is, which way it turns, which point of the
          arm a pose moves, that each action of a delta chunk is one step, and
          which commanded parts declare no limits.
        - A first target goes out at once, however far it is from where the
          part is.
        - The model's rate is ``Clock.wall(tick_hz=)``, else ``tick_hz`` in the
          spec's :class:`~rlmesh.adapters.Timing`. A run with neither is
          refused, and so is one where the two differ, unless the spec allows
          ``"change_rate"``: at twice the rate the robot goes through its
          actions twice as fast.
        - ``duration`` is a time: seconds, or ``"90s"``. Unset, the run goes on
          until a hook raises :class:`~rlmesh.StopRun` or it is interrupted.
        - ``mode`` is ``"command"`` (the default) or ``"shadow"``, which
          predicts and checks the actions, and never takes the robot or sends
          it a command, armed or not.
        - ``priority`` is ``"scripted"``, ``"model"`` (the default) or
          ``"operator"``: a run takes the parts it drives from one of a lower
          class, which then stops commanding all of its own. A person at the
          controls is a model at ``"operator"`` whose ``predict`` reads their
          device. A run whose parts someone of its class or a higher one holds
          is refused.
        - Ending an operator's run gives the parts back, and the model's run
          moves the robot again at once. A run that failed gives nothing back:
          the model's run stays stopped, unless its ``resume`` is ``"auto"``,
          which takes the robot again once it is free. A run whose parts
          someone else took meanwhile ends.
        - Ctrl-C, SIGTERM or SIGHUP ends every run on ``Clock.wall()`` in the
          program and gives their parts back at once, even while ``predict``
          hangs. A second one ends the program.
        - A run waits for a robot that is not armed, that an e-stop holds, or
          that left, and warns once saying what for. Arming the robot sets any
          run that is still up moving.

        The result has no episodes. It holds :attr:`RunResult.wall
        <rlmesh.RunResult.wall>`: a duration, counters, and what the run waited
        for if it never predicted. Each clock refuses the other's settings by
        name.

        **Episodes.** The result holds exactly ``episodes`` of them, by default one, or one per seed.
        On a vector env the budget counts episodes started; a lane the env starts beyond it is not
        scored. ``max_episode_steps`` and ``max_episode_seconds`` truncate an episode, and without a
        cap one is truncated at 100,000 steps. An env that resets itself takes no seeds, no caps and no
        ``trial_index_base``, and fails at that limit.

        Episode ``i`` has the trial ordinal ``trial_index_base + i``, which an env that declares
        ``trial_index`` in :attr:`EnvFactory.reset_options <rlmesh.EnvFactory.reset_options>` gets
        with its reset: the same base walks the same states.

        ``hooks`` is a :class:`~rlmesh.RunHooks` or a list of them. ``instruction`` replaces the text
        input of a model with a spec. ``view`` shows the run live, the first lane of a vector env.
        ``trust_entrypoints`` holds for this run only.
        """
        from .._control import _signals  # pyright: ignore[reportPrivateUsage]
        from ._eval import Interrupted, NativeRunContext, as_hooks
        from ._facade import EnvTarget, FacadeHookRelay, result_from_native
        from ._view import ViewerDriver, resolve_view

        self._call_gate.check_open("run()")
        self._require_device_support()
        context = NativeRunContext(
            trust=bool(
                self._trust_entrypoints
                if trust_entrypoints is None
                else trust_entrypoints
            )
        )
        resolved_view = resolve_view(view)
        viewer = ViewerDriver(resolved_view) if resolved_view is not None else None
        relay = FacadeHookRelay(as_hooks(hooks), context, viewer)
        target = EnvTarget(
            self,
            env_or_address,
            context,
            trust=trust_entrypoints,
            instruction=instruction,
        )
        self._workflow_edition()
        failed = True
        try:
            report = self._install_worker().run_facade(
                target,
                relay,
                dict(
                    episodes=episodes,
                    seeds=list(seeds) if seeds is not None else None,
                    max_episode_steps=max_episode_steps,
                    max_episode_seconds=max_episode_seconds,
                    clock=clock,
                    trial_index_base=trial_index_base,
                    close_env=close_env,
                    duration=duration,
                    mode=mode,
                    priority=priority,
                    resume=resume,
                    refuse=_signals.look_before_a_run,
                ),
            )
            failed = False
            return result_from_native(report)
        except KeyboardInterrupt as exc:
            if isinstance(exc, Interrupted):
                raise
            raise Interrupted(relay.result) from exc
        except Exception as exc:
            target.explain(exc)
            raise
        finally:
            if viewer is not None:
                viewer.close(hold=not failed)

    @removed_keyword("prefetch_lead", PREFETCH_LEAD)
    @misplaced_keyword("replan_every", CLOCK_SETTINGS["replan_every"])
    @misplaced_keyword("latency", CLOCK_SETTINGS["latency"])
    def run_routes(
        self,
        envs: Sequence[LocalEnvTarget],
        *,
        episodes: int | None = None,
        seeds: Sequence[int] | None = None,
        base_seed: int | None = None,
        seed_key: str | None = None,
        max_episode_steps: int | None = None,
        max_episode_seconds: float | None = None,
        clock: Clock | None = None,
        trial_index_base: int = 0,
        close_env: bool = False,
    ) -> list[RunResult | Exception]:
        """Drive this model against every env in ``envs`` at once, one route each (Experimental).

        The list is in ``envs`` order: a :class:`RunResult`, or the exception of a route that failed
        while the others went on; :meth:`RunResult.merge` joins them. The routes start together, once
        all have connected or 180 s after the first did, and an env still coming up is dialed for up to
        60 s.

        ``episodes`` (one per route by default) or ``seeds`` is the total, split over the routes, each
        with the next block of trial ordinals. ``base_seed`` derives each seed from the base,
        ``seed_key`` (by default the env's id) and the trial, so it pairs across models and route
        counts. The other keywords are those of :meth:`run`.

        A served model batches across the routes. A model in this process drives one route at a time:
        serve it to share it. Ctrl-C stops every route and raises ``KeyboardInterrupt``. An env, model
        or hook must not call ``run_routes`` itself; from another thread that is not refused.
        """
        targets = list(envs)
        if episodes is not None and seeds is not None and len(seeds) != episodes:
            raise ValueError(
                f"episodes={episodes} does not match len(seeds)={len(seeds)}: pass one "
                "seed per episode, or only one of the two"
            )
        total = (
            episodes
            if episodes is not None
            else len(seeds)
            if seeds is not None
            else len(targets)
        )
        share, extra = divmod(total, max(len(targets), 1))
        routes: list[tuple[LocalEnvTarget, dict[str, Any]]] = []
        first = 0
        for index, env in enumerate(targets):
            count = share + (index < extra)
            routes.append(
                (
                    env,
                    dict(
                        episodes=count,
                        seeds=list(seeds[first : first + count])
                        if seeds is not None
                        else None,
                        base_seed=base_seed,
                        seed_key=seed_key,
                        max_episode_steps=max_episode_steps,
                        max_episode_seconds=max_episode_seconds,
                        clock=clock,
                        trial_index_base=trial_index_base + first,
                        close_env=close_env,
                    ),
                )
            )
            first += count
        results, interrupt = self._run_routes(routes)
        if interrupt is not None:
            raise interrupt
        return cast("list[RunResult | Exception]", results)

    def _run_routes(
        self,
        routes: Sequence[tuple[LocalEnvTarget, dict[str, Any]]],
    ) -> tuple[list[RunResult | BaseException], BaseException | None]:
        """On Ctrl-C a route cut short holds the interrupt, which also comes back beside the results."""
        from ._eval import NativeRunContext
        from ._facade import EnvTarget, result_from_native

        self._call_gate.check_open("run_routes()")
        self._require_device_support()
        self._workflow_edition()
        targets = [
            EnvTarget(self, env, NativeRunContext(trust=bool(self._trust_entrypoints)))
            for env, _ in routes
        ]
        native_routes: list[tuple[object, dict[str, Any]]] = [
            (target, options)
            for target, (_, options) in zip(targets, routes, strict=True)
        ]
        # Each route's target swaps the model's run state on its own thread;
        # the state from before the call stays.
        previous = self._trust_entrypoints, self._run_instruction, self._native_run
        try:
            reports, interrupt = self._install_worker().run_routes_facade(native_routes)
        finally:
            self._trust_entrypoints, self._run_instruction, self._native_run = previous
        for target, report in zip(targets, reports, strict=True):
            if isinstance(report, Exception):
                target.explain(report)
        return [
            report
            if isinstance(report, BaseException)
            else result_from_native(cast("dict[str, Any]", report))
            for report in reports
        ], interrupt

    def _serve_here(self, env_obj: object, workflow_edition: str) -> EnvServer:
        """Checks spec against tags first, so a mismatch is an ``AdapterResolutionError``."""
        from .._load_native import load_native
        from ._connect import serve_local

        if (
            not hasattr(env_obj, "single_observation_space")
            and self._served_address is None
            and not self._samples_randomly
        ):
            from ._connect import local_contract
            from ._resolve import resolve_adapter

            resolve_adapter(
                self.spec,
                local_contract(env_obj),
                trust_entrypoints=self._trust_entrypoints,
            )
        return serve_local(
            env_obj,
            f"{load_native('run_session')()}/env",
            workflow_edition,
        )

    session = model_session

    @misplaced_keyword("clock", BIND_HAS_NO_CLOCK)
    @misplaced_keyword("latency", BIND_HAS_NO_CLOCK)
    def bind(
        self,
        target: LocalEnvTarget,
        *,
        hooks: HooksArg = None,
        view: ViewArg = None,
        replan_every: int | None = None,
        close_env: bool = False,
    ) -> Binding[ObsT, ActT]:
        """Bind this model to one env and step it by hand; see :class:`Binding`.

        ``target`` is what :meth:`run` takes, but no vector env. ``replan_every`` plays that many
        actions of each chunk before it asks the model again. ``close_env`` closes a local env with the
        binding; the model stays open.
        """
        from ._binding import Binding
        from ._eval import as_hooks
        from ._facade import EnvTarget
        from ._view import resolve_view

        self._call_gate.check_open("bind()")
        self._require_device_support()
        view = resolve_view(view)
        self._workflow_edition()
        target_adapter = EnvTarget(self, target, binding=True)
        native = self._install_worker().bind_facade(
            target_adapter,
            replan_every,
            close_env,
        )
        try:
            return Binding._create(  # pyright: ignore[reportPrivateUsage]
                native=native,
                bridge=self._bridge,
                hooks=as_hooks(hooks),
                view=view,
                target=target_adapter,
            )
        except BaseException:
            with contextlib.suppress(BaseException):
                native.close()
            raise

    def serve(
        self,
        address: str,
        *,
        name: str | None = None,
        options: ServeOptions | None = None,
        batching: BatchOptions | None = None,
    ) -> None:
        """Serve this model at a local address until closed or interrupted (blocking).

        It listens at ``address`` (``"127.0.0.1:7447"``, ``":0"`` for a free port) under ``name``.
        ``Model("127.0.0.1:7447/policy")`` reaches it from this machine. From another one a driver needs
        the address with its key, a credential: ``rlmesh host-identity new --address HOST:PORT
        --participant NAME`` prints it, and the identity to serve under in ``RLMESH_HOST_IDENTITY``.
        Nothing is printed here, so give a port rather than ``":0"``. ``batching`` puts the predicts
        of several drivers together.

        ``options`` or ``RLMESH_PAIR_PROTECTION`` sets the protection: by default encrypted, and
        integrity only on a loopback address. With ``RLMESH_READY_FILE`` set, that file exists while
        the model answers.
        """
        self._call_gate.check_open("serve()")
        self._require_device_support()
        self._workflow_edition()
        if not name:
            from .._client._endpoint import redact_address

            shown = redact_address(address)
            removed(
                f"Model.serve({shown!r}) without a name",
                "a model serves under a name: "
                f"model.serve({shown!r}, name='policy') is reached at "
                "'<host:port>/policy'",
            )
        worker = self._install_worker()
        token = self._call_gate.register_serve(worker.stop_serving)
        serving_models[id(self)] = self
        try:
            from .._describe import handshake_envelope

            envelope = handshake_envelope(self)
            batch = batching if batching is not None else BatchOptions()
            worker.serve(
                address,
                name,
                options,
                envelope,
                max_batch_size=batch.max_batch_size,
                batch_window_ms=batch.batch_window_ms,
                batch_byte_budget=batch.batch_byte_budget,
                max_in_flight_batches=batch.max_in_flight_batches,
                batch_records=batch.batch_records,
                workflow_edition=self._class_workflow_edition(),
            )
        except BaseException:
            self._call_gate.deregister_serve(token)
            with contextlib.suppress(Exception):
                self.close()
            raise
        self._call_gate.deregister_serve(token)
        self.close()

    def _workflow_edition(self) -> str:
        from .._editions import resolve_workflow_edition

        return resolve_workflow_edition(self._class_workflow_edition())

    def _edition_origin(self) -> object:
        if self._authored_policy is self:
            return type(self)
        if self._authored_policy is not None:
            return type(self._authored_policy)
        return self._edition_source

    def _error_name(self) -> str:
        origin = self._edition_origin()
        name = getattr(origin, "__qualname__", None)
        return name if isinstance(name, str) else type(self).__qualname__

    def _class_workflow_edition(self) -> str | None:
        from .._editions import edition_declared_by

        policy = self._authored_policy
        source = self._edition_source if policy is None else policy
        own = self.__dict__.get("edition")
        if own not in (None, self.__dict__.get("_copied_edition")):
            return edition_declared_by(self)
        return edition_declared_by(source) or edition_declared_by(type(self))

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


def _refuse_load_keywords(
    cls: type[ModelBase[Any, Any]], kwargs: Mapping[str, Any]
) -> None:
    """Name ``from_config`` when ``MyModel(x=...)`` passes keywords only ``load`` takes."""
    if getattr(cls, "load") is getattr(ModelBase, "load"):  # noqa: B009
        return

    def accepts(fn: Callable[..., object], name: str) -> bool:
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return True
        return name in params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
        )

    unexpected = [name for name in kwargs if not accepts(cls.__init__, name)]
    if not unexpected or not all(accepts(cls.load, name) for name in unexpected):
        return
    given = ", ".join(f"{name}=..." for name in sorted(unexpected))
    raise TypeError(
        f"{cls.__name__}() does not take {', '.join(sorted(unexpected))}: "
        f"load() parameters reach a model through {cls.__name__}.from_config({given}), "
        f"which validates them and runs load() with them once"
    )


def as_model(model: object) -> ModelBase[Any, Any]:
    if isinstance(model, ModelBase):
        return cast("ModelBase[Any, Any]", model)
    if isinstance(model, type) and issubclass(model, ModelBase):
        return cast("ModelBase[Any, Any]", model())
    raise TypeError(
        "rlmesh.run() takes a Model; wrap a predict callable or "
        "policy object in the framework Model whose arrays it expects -- "
        "rlmesh.numpy.Model(fn), rlmesh.torch.Model(fn), rlmesh.jax.Model(fn) -- or "
        "rlmesh.Model(fn) for raw RLMesh values."
    )


@removed_keyword("prefetch_lead", PREFETCH_LEAD)
@misplaced_keyword("replan_every", CLOCK_SETTINGS["replan_every"])
@misplaced_keyword("latency", CLOCK_SETTINGS["latency"])
def run(
    model: object,
    env: EnvTarget,
    *,
    seeds: Sequence[int] | None = None,
    episodes: int | None = None,
    max_episode_steps: int | None = None,
    max_episode_seconds: float | None = None,
    hooks: HooksArg = None,
    instruction: str | None = None,
    close_env: bool = False,
    trust_entrypoints: bool | None = None,
    clock: Clock | None = None,
    view: ViewArg = None,
    trial_index_base: int = 0,
    duration: float | str | timedelta | None = None,
    mode: Literal["command", "shadow"] | None = None,
    priority: Literal["scripted", "model", "operator"] | None = None,
    resume: Literal["manual", "auto"] | None = None,
) -> RunResult:
    """Drive ``model`` against ``env`` and return a :class:`RunResult`; see :meth:`Model.run`.

    ``model`` is a ``Model``, a ``Model`` subclass, which is built and closed here, or
    :data:`rlmesh.RANDOM_SAMPLE`. Wrap a bare callable in the ``Model`` whose arrays it expects,
    such as ``rlmesh.numpy.Model(fn)``.
    """
    from ._eval import RANDOM_SAMPLE

    if _is_sandbox_model(model):
        removed(
            "rlmesh.run(SandboxModel(...), env)",
            "SandboxModel(...).run(env), with the sandbox on a session",
        )
    if model is RANDOM_SAMPLE:
        from .._native import Model

        model = Model(RANDOM_SAMPLE)
    local = as_model(model)
    try:
        return local.run(
            cast("LocalEnvTarget", env),
            seeds=seeds,
            episodes=episodes,
            max_episode_steps=max_episode_steps,
            max_episode_seconds=max_episode_seconds,
            hooks=hooks,
            instruction=instruction,
            close_env=close_env,
            trust_entrypoints=trust_entrypoints,
            clock=clock,
            trial_index_base=trial_index_base,
            view=view,
            duration=duration,
            mode=mode,
            priority=priority,
            resume=resume,
        )
    finally:
        if local is not model:
            local.close()


__all__ = ["LifecycleCallback", "ModelBase", "PredictFn", "run"]
