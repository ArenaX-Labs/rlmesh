"""Shared Python model wrapper: construct from any source, eval against an env, serve."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import inspect
import os
import threading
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

from .._load_native import load_native
from .._upgrade import PREFETCH_LEAD, model_session, removed, removed_keyword
from .._value_conversion import ValueBridge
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
    Split,
    _forward_of,  # pyright: ignore[reportPrivateUsage]
    _normalize_chunk,  # pyright: ignore[reportPrivateUsage]
    _refusing_coroutines,  # pyright: ignore[reportPrivateUsage]
    _synthesize_corners,  # pyright: ignore[reportPrivateUsage]
    _with_episode_state,  # pyright: ignore[reportPrivateUsage]
    accepts_context,
    overlapping_predicts,
)
from ._episodes import EpisodeStore
from ._instruction import text_placements, tree_set
from ._serving import (
    _serving_models,  # pyright: ignore[reportPrivateUsage]
)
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
#: An episode-end / close hook; ``on_episode_end`` may take the ended episode's id.
LifecycleCallback = Callable[..., None]
PredictFn = Callable[[ObsT], ActT]


def _split(preprocess: Callable[[Any], Any], corner: Corner | None) -> Corner | None:
    return None if corner is None else Split(preprocess, corner)


#: Stands for a subclass that is its own policy, which it may not hold.
_ITSELF = object()

#: The four predict corners, ordered general -> specific.
_CORNERS = ("predict", "predict_chunk", "predict_batch", "predict_chunk_batch")
PREDICT_CORNERS = _CORNERS
_ModelT = TypeVar("_ModelT", bound="ModelBase[Any, Any]")

_NATIVE_CHUNK_WITHOUT_CORNER = (
    "native_chunk declares how long ONE action chunk is, but this model "
    "defines no predict_chunk() / predict_chunk_batch(). Add a chunk "
    "corner, or drop native_chunk."
)


def _served_handle(model: object) -> bool:
    """Whether ``model`` is a served handle (a ``SandboxModel``).

    A served handle binds itself via its own ``.session``; a local
    :class:`ModelBase` (or a subclass class) is normalized through
    :func:`as_model` instead.
    """
    return (
        callable(getattr(model, "session", None))
        and not isinstance(model, type)
        and not isinstance(model, ModelBase)
    )


@dataclasses.dataclass(frozen=True)
class BatchOptions:
    """How a served model coalesces predicts from every session it answers in.

    Experimental. Requests that arrive close together go to the model as one
    grouped predict, one fused forward for a model that fuses. The model still
    runs one forward at a time: batching raises fill, not concurrency. A batch
    closes at ``max_batch_size`` groups (one route's rows each) or
    ``batch_byte_budget`` observation bytes, or as soon as every route the
    model has resolved has a request in it; while the model is idle it also
    closes at the latest ``batch_window_ms`` after its first request, and while
    a forward runs it stays open until that forward ends and then up to
    ``batch_window_ms`` more, for the routes it answered. A model that cannot
    fuse (``allow_fusion = False``, or no batched corner) is never batched.

    ``max_batch_size=1`` turns batching off. ``max_in_flight_batches=2`` lets
    the next batch assemble while one runs; 1 assembles only while the model is
    idle. ``batch_records`` appends one JSON line per batch, with batch size,
    queue wait, forward timing and outcome fields.

    A field left ``None`` takes the native default, Rust's
    ``BatchOptions::default()``.
    """

    max_batch_size: int | None = None
    batch_window_ms: int | None = None
    batch_byte_budget: int | None = None
    max_in_flight_batches: int | None = None
    batch_records: str | os.PathLike[str] | None = None


class ModelBase(Generic[ObsT, ActT]):
    """A model: a policy you serve or drive against an env.

    Construct one two ways:

    * **Wrap** a predict callable -- ``Model(lambda obs: ...)``.
    * **Subclass** ``Model`` and override ``predict`` (and optionally ``load`` for
      weight loading, ``on_episode_end``/``close`` lifecycle hooks, and the ``spec`` class
      attribute), then instantiate it -- ``class P(Model): ...`` then ``P()``, which
      runs ``load()`` with its defaults once ``P.__init__`` returns, or
      ``P.from_config(checkpoint=...)`` to pass ``load`` its parameters.

    ``run(env, seeds=...)`` drives the model against an env and returns a typed
    :class:`RunResult` -- it resolves the adapter from the env's published tags and
    this model's spec, so ``predict`` works in the model's own input/output format
    with no per-env glue. ``serve()`` hosts the model as an endpoint for the runtime
    to dial.

    Args:
        source: A predict callable. Omit it when subclassing (``predict`` is the
            source then).
        spec: Optional :class:`rlmesh.adapters.ModelSpec`; makes this an *adapted*
            model. Pass :data:`rlmesh.NO_ADAPTER` to explicitly skip adapter
            resolution. Overrides the ``spec`` class attribute when both are set.
        on_episode_end / on_close: Optional lifecycle callbacks (they override a
            subclass's ``on_episode_end``/``close`` methods, and a wrapped policy's
            ``reset``/``close``). There is no episode-*begin* hook: per-episode
            state is lazy-seeded on first predict, so a stateful model clears its
            state at episode *end* via ``on_episode_end``. This fires
            identically on the local ``run(env)``/``session`` loop and the served
            wire path (driven there by the explicit ``ResetAdapter``), so local and
            served behave the same.
        trust_entrypoints: Allow ``module:callable`` custom-input entrypoints in a
            spec to be imported during adapter resolution.
        suites / post_quantum_integrity: For a model served elsewhere
            (``Model("lab:7447/openpi")``): the crypto suites its connection's
            handshake may run (``None`` follows ``RLMESH_PAIR_SUITES``, else classical
            only), and ``True`` to dial even when every one has a post-quantum key
            exchange while integrity-only payloads are accepted. A connection this
            process already holds to the model is shared only by models with the same
            suites, least protection and override. Refused for any other source.

    Example::

        from rlmesh.numpy import Model

        result = Model(lambda observation: 0).run("127.0.0.1:5555", seeds=[0])
        print(result.mean_reward)
    """

    _bridge: ClassVar[ValueBridge]
    #: The model's content: a ``ModelSpec``, ``NO_ADAPTER``, or ``None``. Set it as a
    #: class attribute when subclassing; the ``spec=`` kwarg overrides it per instance.
    spec: object | None = None
    #: Declared construction parameters for ``load``; keywords are validated against it
    #: before ``load(**config)`` runs. See :mod:`rlmesh.params`.
    params: ClassVar[ParamSpec | None] = None
    #: The workflow edition this model was authored against; ``None`` runs at the oldest
    #: edition this build knows; nothing at deploy time overrides it. See :doc:`/editions/index`.
    edition: ClassVar[str | None] = None
    #: Another name for :attr:`edition`; one class setting both to different editions is an error.
    workflow_edition: ClassVar[str | None] = None
    #: Compute device for model inputs (torch/jax only). Set it in :meth:`load`; rlmesh moves
    #: every obs tensor leaf onto it before :meth:`predict`. ``None`` leaves obs as decoded.
    device: object | None = None
    #: Whether grouped predicts may concatenate lanes from different envs into one
    #: :meth:`predict_batch` / :meth:`predict_chunk_batch` call. Set ``False`` when the batched
    #: forward assumes same-route, fixed-size batches.
    allow_fusion: bool = True
    #: This model's native chunk length K, read once after ``load()``. ``None`` leaves it
    #: undeclared; declaring it makes the runtime refuse a ``replan_every`` (or a declared
    #: ``execution_horizon``) above K and fail a predict whose chunk is not exactly K long.
    native_chunk: int | None = None
    #: How many :meth:`predict` calls may run at once, for a model that waits on I/O (an
    #: LLM or a remote API) rather than computing. An ``async def predict`` overlaps up to
    #: 32 by default; a plain ``predict`` runs one at a time unless this is set, and then
    #: runs on that many threads, so it must be safe to call from several at once. Calls
    #: for one episode never overlap, so its ``context.state`` needs no lock. A model with
    #: ``predict_batch`` or ``predict_chunk_batch`` batches instead and cannot set it, nor
    #: can one that calls inner models. The instance (in ``__init__`` or ``load()``) or a
    #: wrapped policy may set it too. An async model keeps its event-loop thread, and the
    #: clients bound to that loop, until :meth:`close` or until the model itself is gone.
    concurrency: int | None = None

    #: A checkpoint may set this in load(); Rust selects and validates it.
    execution_horizon: int | None = None
    _preprocesses: bool = False

    def _overlap(
        self,
        predict: Corner | None,
        predict_chunk: Corner | None,
        predict_batch: Corner | None,
        predict_chunk_batch: Corner | None,
        explicit: object,
    ) -> Corner | None:
        """Set up overlapping predicts; returns ``predict`` as a blocking call."""
        owner = type(self).__name__ if type(self) is not ModelBase else "Model"
        for name, corner in (
            ("predict_chunk", predict_chunk),
            ("predict_batch", predict_batch),
            ("predict_chunk_batch", predict_chunk_batch),
        ):
            if corner is not None and is_async(corner):
                raise TypeError(f"{owner}.{name} cannot be async: only predict can")
        #: ``concurrency=``, which wins over the instance, policy and class attributes.
        self._explicit_concurrency = check_limit(explicit, owner=owner)
        declared = (
            self._explicit_concurrency
            if self._explicit_concurrency is not None
            else check_limit(type(self).concurrency, owner=owner)
        )
        self._has_batch_corner = (
            predict_batch is not None or predict_chunk_batch is not None
        )
        #: Runs overlapping predicts; ``None`` for a model that predicts one at a time.
        self._predict_concurrency: Concurrency | None = None
        #: The authored predict, before episode state and the call gate.
        self._row_predict: Corner | None = predict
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
        """Refuse a preprocess stage no forward would receive, or one that cannot run alone."""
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
        if not isinstance(corner, Split):
            return self._call_gate.gated(corner)
        preprocess = corner.preprocess
        calls = self._call_gate
        lock = self._preprocess_lock

        def gated_preprocess(observation: object) -> object:
            if calls.closed:
                raise RuntimeError(CLOSED_TEXT)
            with lock:
                return preprocess(observation)

        return Split(gated_preprocess, cast("Corner", calls.gated(corner.forward)))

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
        """The overlap a built model runs with, from every place it may be declared."""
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
        """``concurrency``, whose threads end with this model if nobody closes it."""
        weakref.finalize(self, concurrency.abandon).atexit = False
        return concurrency

    def _take_served_address(self, address: str) -> Callable[[object], object]:
        """Take ``address`` as a served model's; the predict stand-in it returns refuses."""
        from .._client._endpoint import redact_address
        from .._rlmesh import is_v2_address, parse_address

        shown = redact_address(address)
        if not is_v2_address(address):
            raise ValueError(
                f"Model({shown!r}): a served model is reached by its participant "
                "address (e.g. 'lab:7447/openpi'); 0.2 no longer dials a v1 model "
                "endpoint"
            )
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
        """Return this model's full metadata envelope (see :func:`rlmesh.describe`)."""
        from .._describe import describe

        return describe(cls, kind="model")

    @classmethod
    def from_config(cls: type[_ModelT], **config: Any) -> _ModelT:
        """Build this model with ``load(**config)``: the configured constructor.

        ``MyModel()`` loads with ``load``'s own defaults; ``from_config`` is the
        same construction with keywords -- every keyword configures :meth:`load`
        and is validated first against the signature and the declared
        :attr:`params` (unknown names, missing required ones, and out-of-domain
        values raise :class:`~rlmesh.params.ParamError`). The instance is built
        without the automatic load, then ``load(**resolved)`` runs exactly once;
        a served model's binding takes the identical path, so a configuration
        that works locally serves the same. Only an authored subclass qualifies:
        a framework base class with no predict corner of its own is refused
        (wrap an existing policy with ``Model(predict, spec=...)`` instead).
        """
        if all(getattr(cls, name) is getattr(ModelBase, name) for name in _CORNERS):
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
        suites: Sequence[str] | None = None,
        post_quantum_integrity: bool | None = None,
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
        suites: Sequence[str] | None = None,
        post_quantum_integrity: bool | None = None,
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
        suites: Sequence[str] | None = None,
        post_quantum_integrity: bool | None = None,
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
        suites: Sequence[str] | None = None,
        post_quantum_integrity: bool | None = None,
    ) -> None:
        """Build the model from ``source`` (see the class docstring for the modes).

        The overloads are the typed face of the permissive runtime contract: a
        *predict callable* flows its annotated observation/action types onto the
        model's generic parameters (``Model(predict)`` with
        ``def predict(obs: X) -> Y`` is a ``Model[X, Y]``), while a class source
        (instantiated by :func:`coerce_model`), a duck-typed policy object, or an
        unannotated callable falls back to the framework's default value types.
        """
        # One call gate: every corner and hook call on this model runs through
        # it one at a time.
        self._call_gate = ModelCalls()
        #: One preprocess at a time, whichever run, bind or serve calls it.
        self._preprocess_lock = threading.Lock()
        self._bridge.ensure_available()

        def _overridden(method_name: str) -> Corner | None:
            if getattr(type(self), method_name) is getattr(ModelBase, method_name):
                return None
            return cast("Corner", weakly(self, getattr(self, method_name)))

        corners = {name: _overridden(name) for name in _CORNERS}
        #: A served model's participant address (``Model("lab:7447/openpi")``).
        self._served_address: str | None = None
        #: The random baseline (``Model(RANDOM_SAMPLE)``): samples the env's action space.
        self._samples_randomly = False
        from ._coerce import RANDOM_SAMPLE

        if source is RANDOM_SAMPLE:
            self._samples_randomly = True
            source = _random_only
        if isinstance(source, str):
            source = self._take_served_address(source)
        elif suites is not None or post_quantum_integrity is not None:
            raise TypeError(
                "suites and post_quantum_integrity choose how a model served elsewhere "
                "is dialled: pass them with the model's address, Model('host:port/name', ...)"
            )
        #: The pair policy a served model is dialled under.
        self._served_suites = None if suites is None else list(suites)
        self._served_post_quantum_integrity = post_quantum_integrity
        #: Whether this subclass loads in ``__init__``; the served path suppresses it.
        autoload = False

        if source is None and any(fn is not None for fn in corners.values()):
            autoload = not _suppress_autoload.get()
            resolved_spec = spec if spec is not None else type(self).spec
            coerced_on_episode_end: LifecycleCallback | None = weakly(
                self, self.on_episode_end
            )
            # An authored close() is the public close itself; wiring it as
            # a hook would fire it twice via super().close().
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
            # A Model builds its own worker; wrapping one as another's
            # source would double-construct.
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

        raw_predict = self._overlap(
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
        #: A bare predict callable, whose own attribute is its edition declaration.
        self._edition_source: object = source if policy is None else None
        #: The close hook: ``on_close=``, else a wrapped policy's own ``close``.
        self._on_close = on_close if on_close is not None else coerced_on_close
        #: The episode-end edge: drop the store entry, then fire the model's own hook.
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
        #: The spec the cached worker was built with: a run checks and adapts by it alone.
        self._native_worker_spec: object = None
        #: Per-run state the cached native worker reads at call time.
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
                self._finish_load()

    @property
    def _authored_policy(self) -> object | None:
        """What was authored: this subclass, the wrapped policy, or ``None`` for a callable."""
        return self if self._wrapped_policy is _ITSELF else self._wrapped_policy

    def _finish_load(self) -> None:
        """Read the policy's declarations once, after ``load()``, and cache them.

        ``native_chunk`` (a checkpoint may set it in ``load()``) is refused here
        when the model has no chunk corner (``TypeError``, as a class-level K is)
        or when it is below 1 (``ValueError``); ``allow_fusion`` is read with it.
        A wrapping ``Model(policy)`` reads the policy's and reports them as its
        own attributes; a wrapped bare callable keeps the defaults.
        """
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
            load_native("resolve_execution_horizon")(None, loaded, None, native_chunk)
        self._loaded_execution_horizon = loaded
        self._loaded_allow_fusion = allow_fusion
        if policy is not self and policy is not None:
            self.native_chunk = native_chunk
            self.execution_horizon = loaded
            self.allow_fusion = allow_fusion
            declared = self._class_workflow_edition()
            setattr(self, "edition", declared)  # noqa: B010
            setattr(self, "workflow_edition", declared)  # noqa: B010

    def _timing_execution(self) -> object:
        """The cadence this model's spec declares (``timing.execution``), as given.

        Rust decides a run's or bind's cadence from it, the horizon ``load()``
        chose and the native chunk, and refuses a bad one by name.
        """
        from ..adapters import ModelSpec

        return self.spec.timing.execution if isinstance(self.spec, ModelSpec) else None

    def _native_chunk(self) -> int | None:
        """The native chunk K, read once after ``load()`` (see :meth:`_finish_load`)."""
        return self._loaded_native_chunk

    def _payload_to_device(self, value: object) -> object:
        """Move every framework tensor leaf of an input onto :attr:`device`.

        A no-op when ``device`` is None or this model's framework has no device
        (numpy / raw Value); non-tensor leaves pass through. Read at predict time so
        a ``device`` set in :meth:`load` (which runs after the served worker is built)
        is honored.
        """
        return self._bridge.to_device(value, self.device)

    def _require_device_support(self) -> None:
        """Reject a ``device`` set on a framework with no device (mirrors EnvServer)."""
        if self.device is not None and not self._bridge.supports_device():
            raise ValueError(
                "device=... requires a torch/jax model; this model's framework "
                "(numpy / raw Value) has no device."
            )

    def load(self, **kwargs: Any) -> None:
        """Load weights into ``self`` (``from_pretrained`` etc.); heavy imports here.

        Optional subclass hook; a no-op by default. Runs exactly once per
        instance, before any predict: with its own defaults from ``MyModel()``,
        or with the keywords :meth:`from_config` / a served binding resolved
        against the signature and :attr:`params`. Its parameters are not
        constructor keywords: ``MyModel(variant="b")`` is refused, naming
        ``MyModel.from_config(variant="b")``.

        It runs once construction completes: a subclass's own ``__init__``
        runs to its end first, wherever it calls ``super().__init__()`` (or if
        it never does), so ``load`` sees every attribute ``__init__`` set.
        """

    def predict(self, observation: ObsT) -> ActT:
        """Map one observation to an action (or an action chunk per ``spec``).

        Override when subclassing ``Model``, as a plain method or as
        ``async def predict``, which lets predicts overlap (see ``concurrency``).
        A model built by wrapping a predict
        callable, or a served one (``Model("host:port/name")``), predicts here
        only as another model's part: held as an attribute of a model a run,
        bind or serve drives (``self.inner = inner``), ``self.inner.predict(obs)``
        in that model's ``predict`` answers the episode it is answering. Its
        observation is in the env's format, so the calling model is spec-less.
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

        ``episode`` holds the ``episode_id``, its ``seed`` and its
        ``trial_index``. A run asks before each reset it sends, and the env's
        ``reset(options=...)`` receives them (the runtime's own reserved keys
        win a clash). A reset of several lanes gets each key as a per-lane
        list. An env that autoresets (``NEXT_STEP``) restarts its lanes itself,
        with no reset to carry them. The default adds none.
        """
        return None

    def predict_chunk(self, observation: ObsT) -> ActT:
        """Optional: map one observation to a CHUNK of actions (leading axis = chunk).

        Override this alongside :meth:`predict` when the policy emits an action
        chunk in one forward pass (ACT, diffusion, flow, VLA action heads). Return
        your model's **native** chunk; the runtime owns the replay -- it executes the
        first ``execution_horizon`` actions one per step without re-calling the model,
        then re-plans. Defining this method *is* the chunk capability: a single-action
        model leaves it unimplemented and the runtime re-plans every step.

        Most policies ignore the execution horizon -- their chunk length is fixed by
        the trained weights, and the runtime simply uses a prefix of the native chunk.
        An autoregressive decoder that can stop early may add an optional
        ``execution_horizon: int = 1`` parameter -- as a second positional parameter
        or keyword-only (keep the default, so it stays a compatible override of this
        one-arg base); the runtime fills it with how many actions it will execute,
        so the head can decode exactly that many instead of its full natural length.
        The default raises.
        """
        raise NotImplementedError(
            "this model does not emit action chunks; override predict_chunk() to "
            "return a chunk (leading axis = chunk), or use predict() per step."
        )

    def predict_batch(self, observations: ObsT) -> ActT:
        """Optional: one batched forward over all N vectorized lanes.

        Override (alongside :meth:`predict`) to run a single forward pass for a
        vectorized route instead of one call per lane. The runtime fuses the N
        per-lane observations into one *batched* observation -- every leaf gains a
        leading batch axis, so a Dict observation arrives as ``{key: array[N, ...]}``
        (a NumPy/Torch/JAX array per leaf, stacked for this model's framework), not a
        list of N dicts. Return the batched action the same way: one value whose
        leaves carry the leading batch axis (e.g. ``array[N, action_dim]``); the
        runtime splits it back per lane. Text cannot stack, so a text leaf arrives
        as a ``list`` of N strings and is returned as one. The engine prefers this corner for a
        vectorized route. The default raises; without it, a model with a spec or with
        overlapping predicts gets one lane per :meth:`predict` call, and any other model
        without :meth:`predict_chunk_batch` gets the whole batch in :meth:`predict`.

        (The dependency-free ``rlmesh.Model`` over raw ``Value`` trees can't fuse
        opaque tensors, so it instead receives the per-lane ``list`` and returns one.)
        """
        raise NotImplementedError(
            "this model does not define predict_batch(): on a vector env, a model with "
            "a spec or with overlapping predicts (async, or concurrency above 1) gets "
            "one lane per predict() call, and any other model without "
            "predict_chunk_batch() gets the whole batch in predict() and returns one "
            "action per lane"
        )

    def predict_chunk_batch(self, observations: ObsT) -> ActT:
        """Optional: one batched forward returning an action CHUNK per lane.

        The batched counterpart of :meth:`predict_chunk`: receives the fused batched
        observation (leaves ``[N, ...]``; see :meth:`predict_batch`) and returns the
        batched native chunk -- leaves ``[N, chunk, ...]`` (batch axis first, then the
        per-lane chunk axis). The runtime splits the batch axis back per lane, executes
        a prefix (``execution_horizon``) of each, then re-plans. The engine prefers it
        for a vectorized chunked route. Like :meth:`predict_chunk`, an autoregressive
        decoder may add an optional ``execution_horizon: int = 1`` second parameter to
        decode exactly that many. The default raises.
        """
        raise NotImplementedError(
            "this model does not define a batched predict_chunk_batch(); use "
            "predict_chunk() (per lane) or predict_batch()."
        )

    def preprocess(self, observation: ObsT) -> object:
        """Optional: the CPU half of :meth:`predict` / :meth:`predict_chunk`, run apart from it.

        Receives the observation :meth:`predict` would (after the adapter) and
        returns whatever your forward takes; :meth:`predict` and
        :meth:`predict_chunk` then receive that value in place of the
        observation. Use it for preprocessing (tokenizing, image transforms)
        so the runtime can run it while another call is in its forward.

        It runs outside the model's lock, on its own thread: at most one batch
        is in ``preprocess`` while one is in its forward, and batches reach the
        forward in the order they were preprocessed. A thread overlaps the forward
        only while the forward releases Python's interpreter lock, which
        PyTorch, JAX and NumPy kernels do. It must not read or change
        per-episode model state, and it cannot be ``async``. An error here
        fails the call as an error in :meth:`predict` would. A model with
        ``concurrency`` or an ``async def predict`` cannot define it.
        A run's results do not depend on whether a model defines it.

        On a route without a ``spec`` (``NO_ADAPTER``, or none declared) the
        runtime calls it right before the forward, inside the same call.
        """
        raise NotImplementedError("this model defines no preprocess stage")

    def preprocess_batch(self, observations: ObsT) -> object:
        """Optional: the CPU half of :meth:`predict_batch` / :meth:`predict_chunk_batch`.

        Receives the fused batched observation :meth:`predict_batch` would
        (leaves ``[N, ...]``) and returns whatever your batched forward takes;
        :meth:`predict_batch` and :meth:`predict_chunk_batch` then receive that
        value in place of the batch, and still return one action (or chunk)
        per row. It runs like :meth:`preprocess`: outside the model's lock, one
        batch at a time, while the batch before it is in its forward, under the
        same rules.
        """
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
                    self._finish_load()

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
        """Optional: called when an episode ends (no-op by default).

        The only per-episode boundary both the local loop and the served wire path
        signal, so a stateful model clears its state here. ``episode_id`` is the
        episode that just ended -- declare it when the model keeps state keyed by
        id (several episodes interleave through one served model);
        ``def on_episode_end(self)`` remains a valid override when it does not.
        """

    def close(self) -> None:
        """Release this model's resources: the explicit end of its life.

        Never called by ``run()`` or a session close -- a model instance is
        borrowed there and stays usable -- nor when a model is dropped unclosed:
        its memory goes with the last reference to it, and its close hook does
        not run. Override it to unload weights; on a wrapped policy the base
        fires the ``on_close`` callback (or the policy's own ``close``). Serving
        calls it when the server stops.

        Terminal and idempotent: it stops a ``serve`` still running on the model
        (requests it already received finish, and that ``serve`` returns),
        waits for in-flight corner calls, then fires the close hook once. Every
        later corner call, ``run``, ``session`` or ``serve`` -- and ``predict``,
        ``step`` and ``run`` on a session opened before -- raises
        ``RuntimeError``; a session closed afterwards fires no
        ``on_episode_end``.
        """
        if self._call_gate.closing_here():
            return
        self._close_with(None)

    def _overlapping_predicts(
        self, concurrency: Concurrency, observe: Callable[[Value], Any]
    ) -> Callable[[list[Value], list[Mapping[str, Any]]], list[Value]]:
        """A batched corner that runs one :meth:`predict` per row, overlapping.

        A row whose predict raised returns its exception in its place. On a
        spec-less model the native worker fails only that row's request; on a
        spec'd model the first such row fails the whole call.
        """
        return overlapping_predicts(
            cast("Corner", self._row_predict),
            self._bridge,
            self._episode_store,
            concurrency,
            observe,
        )

    def _close_with(self, authored: Callable[[], object] | None) -> None:
        """The one terminal close; ``authored`` is a subclass's own close body."""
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
        """Build and return the native model worker, once per :attr:`spec` (the serve path).

        A spec'd model's adapter resolves per env at ``resolve_adapter`` (the
        served endpoint receives the env contract there): ``configure`` resolves
        it from the env's contract and the native worker applies it around the
        raw predict. A spec-less / ``NO_ADAPTER`` model serves its own predict.

        Built lazily on the first serve, run or bind, not in ``__init__``: a
        model only called directly (``predict``) never needs the native worker.
        """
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
                suites=self._served_suites,
                post_quantum_integrity=self._served_post_quantum_integrity,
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
            """The spec as JSON, for a run on a robot to check; ``None`` without one."""
            return spec_text(spec) if isinstance(spec, ModelSpec) else None

        def configure(env_contract: object) -> object:
            """Resolve the served route: a native plan plus neutral host holes.

            The Rust engine drives the result (it owns the per-episode frame
            buffers and adapter application); a spec-less / ``NO_ADAPTER``
            model returns ``None``. Trust is read at resolve time (not
            captured at worker build), so a ``run()``'s per-call
            ``trust_entrypoints`` override stays scoped to that run even
            though the worker itself is cached.
            """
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
            """The engine's assembled model input, in the framework, on device.

            A run's ``instruction=`` lands in every text leaf here, per lane,
            in the leaf's declared shape (the Session loop does the same).
            """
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
            """The neutral preprocess of a split corner: its input observed, then preprocessed."""
            if not isinstance(corner, Split):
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
            """The call a neutral wrapper makes, and what it applies to its input first."""
            if isinstance(corner, Split):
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
            """The fused batch a batched wrapper passes on, with its row count."""
            if isinstance(corner, Split):
                return lambda preprocessed, context: (preprocessed, len(context))

            def fused(
                observations: Any, _context: list[Mapping[str, Any]]
            ) -> tuple[object, int] | None:
                if not observations:
                    return None
                rows = cast("list[Value]", observations)
                return bridge.tree_stack([observe(o) for o in rows]), len(rows)

            return fused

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
                # `context` is row-aligned with `observations`; a
                # fused batch may span independent episodes.
                actions = (
                    batch_fn(batch, context)
                    if batch_fn_takes_context
                    else batch_fn(batch)
                )
                parts = bridge.tree_unstack(actions, rows)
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
                parts = bridge.tree_unstack(chunks, rows, chunks=True)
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
            on_close=None,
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
        suites: Sequence[str] | None = None,
        post_quantum_integrity: bool | None = None,
        duration: float | str | timedelta | None = None,
        mode: Literal["command", "shadow"] | None = None,
        priority: Literal["scripted", "model", "operator"] | None = None,
        resume: Literal["manual", "auto"] | None = None,
    ) -> RunResult:
        """Drive this model against an env on the native runtime loop, or a robot on the wall clock.

        One loop for every env shape: a single env and a vectorized
        (``num_envs > 1``) one run through the same native runtime the served
        path uses -- the route resolves at connect (adapter, per-episode frame
        buffers), the engine dispatches the most specific predict corner
        (:meth:`predict_batch` / :meth:`predict_chunk_batch` for a vectorized
        route), and the run follows ``clock``, a :class:`~rlmesh.Clock`.
        ``None`` is ``Clock.stepped()``: the world waits for the model, which
        replans at its own cadence with no latency.
        ``Clock.stepped(replan_every=8)`` runs 8 actions of each predicted
        chunk before replanning (needs :meth:`predict_chunk`), and
        ``latency=2`` charges each chunk after an episode's first 2 ticks: it
        is computed from the observation 2 ticks before it takes effect,
        predicted while the chunk before it still plays, so the result is not
        comparable to a run without one. Either takes ticks or a time
        (``"100ms"``) when the env declares its tick rate. A lane whose episode
        ends mid-chunk drops its own buffered actions and the chunk in
        inference, and no other lane's. ``Clock.wall()`` drives a robot
        instead; see below. :attr:`RunResult.clock <rlmesh.RunResult.clock>`
        says what the clock resolved to.

        ``env_or_address`` is a bare address string the loop dials, an object
        with an ``address`` (:class:`~rlmesh.EnvServer`; an open ``RemoteEnv``
        is refused, as it holds its env's lease, while a
        :class:`~rlmesh.SandboxEnv` lends its container to the run and attaches
        again after), or a local env object -- served
        in this process for
        the duration of the run, in a session on a served model's own host,
        which that model reaches wherever it runs (tag it via
        :func:`rlmesh.adapters.tag` for a spec'd model). Both the model and a
        caller's env are borrowed: the run releases what it created (the
        in-process server, a factory-built env, the runtime session) and leaves
        them usable, on success, failure, or interrupt alike; ``close_env``
        opts a caller's env into shutdown, and :meth:`close` is the model's own
        release.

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

        ``episodes`` is the exact number of episodes the result holds: one by
        default, the length of ``seeds`` when only seeds are given (one reset
        seed per episode), and the two must agree when both are; ``0`` returns
        an empty result. On a vectorized env the budget bounds episode
        *starts*, so the scored set is fixed by the budget alone -- a lane the
        env rolls past it (``NEXT_STEP`` autoreset steps the whole vector in
        lockstep, so that lane cannot be paused) runs unscored: never counted,
        reported, or seen by ``hooks``. ``max_episode_steps`` /
        ``max_episode_seconds`` truncate an episode at a step / wall-clock cap,
        and a non-terminating env is bounded regardless: without an explicit
        cap the runtime truncates any episode at 100,000 steps (an
        autoresetting vector env owns its episodes, so there an episode that
        reaches it fails the run instead). Explicit
        seeds and caps need the runtime to own resets, so they are refused
        before any episode starts on an autoresetting vector env (drive it
        with ``episodes``; on a driver-reset vector env seeds are consumed one
        per episode start, in any count). Every episode walks a trial
        ordinal, ``trial_index_base + i`` for episode ``i``: the runtime
        delivers it as ``reset(options={"trial_index": ...})`` to an env that
        declared the key in :attr:`EnvFactory.reset_options
        <rlmesh.EnvFactory.reset_options>` (an env that did not never sees
        it) and reports it on :attr:`EpisodeResult.trial
        <rlmesh.EpisodeResult.trial>`, so a local eval walks the same states
        across runs given the same base (a non-zero base needs the
        runtime to own resets, like ``seeds``). A per-call
        ``trust_entrypoints`` override applies to this run only. On the
        result, each episode's ``predict_ms`` / ``step_ms`` are that episode's
        own per-step means (the runtime times every predict and env step it
        issues; see :class:`~rlmesh.StepEvent` for how chunk replay and
        a clock's latency are charged), and ``RunResult.telemetry`` carries the run-wide
        aggregate -- every measured op/metric series with count and avg/p50/p95/p99
        (``print(result.format_telemetry())`` for a table) -- so a slow run can
        be attributed to the model forward, the env step, serialization, or
        queueing without a profiler.

        ``hooks`` observes the loop: a :class:`~rlmesh.RunHooks` (or a list of
        them, each called in order) receives the
        runtime's own events -- episode starts, every step as a
        :class:`~rlmesh.StepEvent` with the terminal flags the runtime knows at
        that step, and episode ends -- in the same per-episode order as a
        :class:`~rlmesh.Binding`, with
        :meth:`RunHooks.on_run_start <rlmesh.RunHooks.on_run_start>` receiving a
        :class:`~rlmesh.RunContext` for role reads and frame discovery. Hooks
        never change the result: it is the runtime's report either way, and
        the :class:`~rlmesh.EpisodeResult` handed to ``on_episode_end`` is the
        same record the result holds. On a vectorized env episodes
        interleave. ``instruction`` overrides the text input of a spec'd model
        in its declared shape, exactly as on the session loop.

        ``view`` watches the run live (``True``, a backend name, or a
        :class:`~rlmesh.View`), the first lane of a vectorized env: skipping
        truncates the episodes in flight and the run goes on, and quitting
        truncates them and returns the partial result.

        ``suites`` and ``post_quantum_integrity``, for an env reached by address,
        choose the crypto suites the run's dial may run (``None`` follows
        ``RLMESH_PAIR_SUITES``, else classical only), and dial even when every one
        has a post-quantum key exchange while integrity-only payloads are accepted.
        """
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
                    suites=None if suites is None else list(suites),
                    post_quantum_integrity=post_quantum_integrity,
                    duration=duration,
                    mode=mode,
                    priority=priority,
                    resume=resume,
                ),
            )
            failed = False
            return result_from_native(report)
        except KeyboardInterrupt as exc:
            if isinstance(exc, Interrupted):
                raise
            raise Interrupted(relay.result) from exc
        finally:
            if viewer is not None:
                viewer.close(hold=not failed)

    @removed_keyword("prefetch_lead", PREFETCH_LEAD)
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
        """Drive this model against every env in ``envs`` at once, one route each.

        Experimental. Each env target is what :meth:`run` takes (an address,
        an :class:`~rlmesh.EnvServer`, a :class:`~rlmesh.SandboxEnv` or
        :class:`~rlmesh.SandboxVectorEnv`, a local env), and each route runs
        as :meth:`run` would. The routes start together once all of them have
        connected (or 180 s after the first did), an env that is still coming
        up is dialed again for up to 60 s, and a route that fails holds its
        exception in its place while the others run to completion. The list
        is in ``envs`` order: a :class:`RunResult` per route that finished, or
        the exception of one that failed; :meth:`RunResult.merge` joins them.

        ``episodes`` (one per route by default) or ``seeds`` is the run's
        total, split over the routes in order as evenly as it goes; each route
        walks the next block of trial ordinals from ``trial_index_base``, so
        the routes together run the episodes one route would. ``base_seed``
        derives each episode's reset seed from the base, ``seed_key`` (the
        env's id by default) and its trial ordinal, so the same base pairs
        across models and route counts. The other keywords apply to every
        route, as on :meth:`run`.

        A served model (``Model(address)``, :class:`~rlmesh.SandboxModel`)
        answers every route from one process and batches across them on its
        own side. A model running in this process drives one route at a time:
        serve it to share it.

        Ctrl-C (or a route's own ``KeyboardInterrupt``) stops every route and
        raises ``KeyboardInterrupt`` once the routes have wound down. A route's
        env, model or hooks cannot call ``run_routes`` themselves; the refusal
        sees only the route's own thread, so a model callback run on another
        thread is not refused and must not call it either.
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
        """:meth:`run_routes` with each route's own options.

        Each option dict holds ``episodes``, ``seeds``, ``base_seed``,
        ``seed_key``, ``max_episode_steps``, ``max_episode_seconds``,
        ``clock``, ``trial_index_base`` and ``close_env`` for its env;
        ``rlmesh eval run`` drives a plan's workloads through it. On Ctrl-C a
        route cut short holds the ``KeyboardInterrupt`` in its place, and the
        interrupt comes back beside the results rather than raised, so the
        caller can keep the routes that finished before raising it.
        """
        from ._eval import NativeRunContext
        from ._facade import EnvTarget, result_from_native

        self._call_gate.check_open("run_routes()")
        self._require_device_support()
        self._workflow_edition()
        native_routes: list[tuple[object, dict[str, Any]]] = [
            (
                EnvTarget(
                    self,
                    env,
                    NativeRunContext(trust=bool(self._trust_entrypoints)),
                ),
                options,
            )
            for env, options in routes
        ]
        # Each route's target swaps the model's run state on its own thread;
        # the state from before the call stays.
        previous = self._trust_entrypoints, self._run_instruction, self._native_run
        try:
            reports, interrupt = self._install_worker().run_routes_facade(native_routes)
        finally:
            self._trust_entrypoints, self._run_instruction, self._native_run = previous
        return [
            report
            if isinstance(report, BaseException)
            else result_from_native(cast("dict[str, Any]", report))
            for report in reports
        ], interrupt

    def _serve_here(self, env_obj: object, workflow_edition: str) -> EnvServer:
        """Serve the local env ``env_obj`` in this process for one run or binding.

        Served in this process and called directly by the run's driver, which
        reaches a served model on a connection of its own. A local single env's spec/tags pairing is pre-flighted
        here, so a mismatch surfaces as the typed ``AdapterResolutionError``
        (a vector env's local spaces are batched while tags describe one lane,
        so its check stays at the route resolve).
        """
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

    def bind(
        self,
        target: LocalEnvTarget,
        *,
        hooks: HooksArg = None,
        view: ViewArg = None,
        replan_every: int | None = None,
        close_env: bool = False,
        suites: Sequence[str] | None = None,
        post_quantum_integrity: bool | None = None,
    ) -> Binding[ObsT, ActT]:
        """Bind this model to one env and return a :class:`Binding` to step by hand.

        The manual counterpart of :meth:`run`, on the same loop: ``reset`` starts
        an episode and ``step()`` steps it under this model's action (or
        ``step(action)`` under yours). ``target`` is an env object, an
        :class:`~rlmesh.EnvFactory`, an :class:`~rlmesh.EnvServer` or a session
        address (see :meth:`run`); a local env is served in this process for the
        binding's life, and a vector env is refused (a binding drives one lane).
        ``replan_every`` (> 1) replays that many actions of each chunk this
        model predicts before asking it again; ``None`` is the model's own
        cadence. ``hooks`` and ``view`` see each reset and step as a
        run's would. Closing the binding never closes this model; ``close_env``
        opts a local env into closing with it. ``suites`` and
        ``post_quantum_integrity`` choose, for an env reached by address, the
        crypto suites the binding's dial may run, as on :meth:`run`.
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
            None if suites is None else list(suites),
            post_quantum_integrity,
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
        """Serve this model at a local address (blocking).

        The model listens on this machine at ``address`` (``"127.0.0.1:7447"``,
        ``":7447"``, ``":0"`` for a port the system picks) under ``name``, and
        answers every driver that dials it, each on a connection of its own,
        until closed or interrupted. A driver on this machine reaches it as
        ``Model("127.0.0.1:7447/policy")``, which finds the server's key; a
        driver elsewhere needs the full address the server prints, key
        included. A model is never invited into an env's session.

        Predicts from every driver are coalesced into one grouped predict as
        ``batching`` says (:class:`BatchOptions`' defaults when ``None``).

        A spec'd model resolves its adapter per env from the env contract each
        route's resolve delivers, then applies it around predict; a spec-less /
        ``NO_ADAPTER`` model serves its own predict directly.

        With ``RLMESH_READY_FILE`` set, the model writes that file once it can
        answer and removes it when it stops.

        Drivers authenticate with the address's key; no endpoint token is
        checked, and ``RLMESH_MODEL_ENDPOINT_TOKEN`` is not read. Their requests
        and its answers are protected as ``options`` says
        (``ServeOptions(protection="encrypted")`` keeps observations and actions
        from anyone on the network), else as ``RLMESH_PAIR_PROTECTION`` says,
        else integrity only on a loopback address and encrypted on any other.

        The model's workflow edition (:attr:`edition`, else the oldest edition
        this build knows) reaches drivers in its describe answer.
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
        # close() stops this serve; the serve then returns and its own close
        # below is that one.
        token = self._call_gate.register_serve(worker.stop_serving)
        _serving_models[id(self)] = self
        try:
            from ..serve import (
                _handshake_describe,  # pyright: ignore[reportPrivateUsage]
            )

            envelope = _handshake_describe(self, "model", None)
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

    def _run_local(
        self,
        env_address: str,
        *,
        replan_every: int | None = None,
        latency: int = 0,
    ) -> dict[str, Any]:
        """Native worker loop against a remote env, for one episode.

        The native default budget, as for :meth:`run` with ``episodes=None``;
        :meth:`_run_local_for_episodes` takes an explicit count.

        Returns the runtime report as ``{"episodes", "telemetry"}``: one
        ``EpisodeResult``-shaped dict per completed episode, plus the session
        metric aggregate (``TelemetryRow``-shaped dicts). Drives vectorized (``num_envs > 1``) envs through the
        native engine: the route resolves at connect (adapter + batched
        predict corners), and the run follows ``Clock.stepped(replan_every=,
        latency=)`` in ticks (see :meth:`run`); ``replan_every=None`` is the
        model's own cadence.
        """
        return self._install_worker().run_local(env_address, replan_every, latency)

    def _run_local_for_episodes(
        self,
        env_address: str,
        *,
        episodes: int,
        replan_every: int | None = None,
        seeds: list[int] | None = None,
        max_episode_steps: int | None = None,
        max_episode_seconds: float | None = None,
        close_env: bool = False,
        trial_index_base: int = 0,
        latency: int = 0,
        hooks: object | None = None,
    ) -> dict[str, Any]:
        """Native worker loop against a remote env for a fixed episode count.

        Returns the report; see :meth:`_run_local` for the shape and what
        ``replan_every`` / ``latency`` do. ``seeds`` / the episode caps /
        ``trial_index_base`` mirror :meth:`run` (explicit seeds, caps, and a
        non-zero base need runtime-owned resets, i.e. autoreset disabled).
        """
        return self._install_worker().run_local_for_episodes(
            env_address,
            episodes,
            replan_every,
            seeds,
            max_episode_steps,
            max_episode_seconds,
            close_env,
            trial_index_base,
            latency,
            hooks,
        )

    def _workflow_edition(self) -> str:
        """The edition this model runs at; an edition this build does not know raises."""
        from .._editions import resolve_workflow_edition

        return resolve_workflow_edition(self._class_workflow_edition())

    def _edition_origin(self) -> object:
        """Where this model's edition is declared: the type or callable it was authored as.

        A subclass's own type; for a wrapping ``Model(policy)``, the wrapped
        policy type (``describe`` reads the same one); for a bare callable,
        the callable.
        """
        if self._authored_policy is self:
            return type(self)
        if self._authored_policy is not None:
            return type(self._authored_policy)
        return self._edition_source

    def _error_name(self) -> str:
        """What errors call this model: the type or callable it was authored as."""
        origin = self._edition_origin()
        name = getattr(origin, "__qualname__", None)
        return name if isinstance(name, str) else type(self).__qualname__

    def _class_workflow_edition(self) -> str | None:
        """The type-level edition declaration this model carries (see :meth:`_edition_origin`)."""
        from .._editions import edition_declared_by

        return edition_declared_by(self._edition_origin())

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


def _refuse_load_keywords(
    cls: type[ModelBase[Any, Any]], kwargs: Mapping[str, Any]
) -> None:
    """Name ``from_config`` when ``MyModel(x=...)`` passes keywords only ``load`` takes.

    The constructor would refuse them anyway, with Python's bare "unexpected
    keyword argument"; this says where load parameters go instead.
    """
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
    """Normalize a model source to a built :class:`ModelBase` instance.

    A ``Model`` instance is used as-is; a ``Model`` subclass *class* is instantiated
    once. Anything else is refused: the library never picks a framework for a bare
    predict callable or policy object, so the caller wraps it in the ``Model`` whose
    arrays it expects. (A served ``SandboxModel`` handle binds via
    its own ``.session`` and never reaches here.)
    """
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
    suites: Sequence[str] | None = None,
    post_quantum_integrity: bool | None = None,
    duration: float | str | timedelta | None = None,
    mode: Literal["command", "shadow"] | None = None,
    priority: Literal["scripted", "model", "operator"] | None = None,
    resume: Literal["manual", "auto"] | None = None,
) -> RunResult:
    """Drive ``model`` against ``env`` to completion and return a :class:`RunResult`.

    ``model`` is a :class:`Model` instance or subclass class (see
    :meth:`Model.run` for the parameters), or :data:`rlmesh.RANDOM_SAMPLE` for a
    random baseline that samples the env's action space. A bare predict
    callable or policy object is refused: wrap it in the framework ``Model``
    whose arrays it expects (``rlmesh.numpy.Model(fn)``), the library never
    picks one. A model instance is borrowed and stays usable afterwards; a
    model built here from a subclass class is closed when the call returns.
    """
    from ._eval import RANDOM_SAMPLE

    if _served_handle(model):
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
            suites=suites,
            post_quantum_integrity=post_quantum_integrity,
            duration=duration,
            mode=mode,
            priority=priority,
            resume=resume,
        )
    finally:
        # A model built here is this call's own; an instance is the caller's
        # and stays open.
        if local is not model:
            local.close()


__all__ = ["LifecycleCallback", "ModelBase", "PredictFn", "run"]
