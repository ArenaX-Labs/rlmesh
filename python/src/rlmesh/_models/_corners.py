"""Predict corners: what each one accepts, and deriving the ones a model leaves out."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Coroutine, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

from .._value_conversion import (
    ValueBridge,
    are_actions,
    holds_lanes,
    identity_bridge,
    part_space,
    tuple_spaces,
)

if TYPE_CHECKING:
    from ..types import Value
    from ._concurrency import Concurrency
    from ._episodes import EpisodeStore

Corner = Callable[..., object]
#: The space of the action a corner answers for these contexts; ``None`` when it is not known.
ActionSpace = Callable[["Sequence[Any] | None"], object]


class Split:
    """A corner whose ``preprocess`` runs outside the model's lock, while another batch is in its forward."""

    __slots__ = ("forward", "preprocess")

    def __init__(self, preprocess: Callable[[Any], Any], forward: Corner) -> None:
        self.preprocess = preprocess
        self.forward = forward

    def __call__(self, observation: object, *rest: object) -> object:
        return self.forward(self.preprocess(observation), *rest)


def _forward_of(fn: Corner) -> Corner:
    return fn.forward if isinstance(fn, Split) else fn


def accepts_context(fn: Corner, base_arity: int) -> bool:
    """Whether ``fn`` takes a trailing ``context``; by name, so another optional parameter is not taken for it."""
    try:
        params = list(inspect.signature(_forward_of(fn)).parameters.values())
    except (TypeError, ValueError):
        return False
    if any(p.kind is p.VAR_POSITIONAL for p in params):
        return True
    positional = [
        p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    return len(positional) > base_arity and positional[base_arity].name == "context"


def _with_episode_state(  # pyright: ignore[reportUnusedFunction]
    store: EpisodeStore,
    fn: Corner | None,
    *,
    arity: Literal[1, 2],
    batched: bool,
) -> Corner | None:
    """A corner that declares no ``context`` comes back as it is and costs no store entry."""
    if fn is None or not accepts_context(fn, arity):
        return fn
    corner = fn

    def enrich(context: Any) -> Any:
        if batched:
            return [store.context(row) for row in context]
        return store.context(context)

    if arity == 1:

        def with_state(observation: object, context: object = None) -> object:
            if context is None:
                return corner(observation)
            return corner(observation, enrich(context))

        return with_state

    def with_state_chunk(
        observation: object, horizon: object, context: object = None
    ) -> object:
        if context is None:
            return corner(observation, horizon)
        return corner(observation, horizon, enrich(context))

    return with_state_chunk


def _refusing_coroutines(predict: Corner, owner: str) -> Corner:  # pyright: ignore[reportUnusedFunction]
    """``predict``, refusing the coroutine a sync wrapper around an async predict returns."""

    @functools.wraps(predict)
    def checked(*args: Any) -> Any:
        action = predict(*args)
        if inspect.iscoroutine(action):
            action.close()
            raise TypeError(
                f"{owner}.predict returned a coroutine: define it as `async def predict`, "
                "and drop any sync wrapper that hides it"
            )
        return action

    return checked


def split_lanes(
    bridge: ValueBridge,
    value: object,
    n: int,
    space_of: ActionSpace,
    contexts: Sequence[Any] | None,
    *,
    chunks: bool = False,
) -> list[object]:
    """A batched corner's answer, one item for each of its ``n`` lanes."""
    nested = isinstance(value, (dict, list, tuple))
    space = space_of(contexts) if nested else None
    return bridge.tree_unstack(value, n, chunks=chunks, space=space)


def _debatch(
    bridge: ValueBridge,
    batched_fn: Corner,
    space_of: ActionSpace,
    *,
    arity: Literal[1, 2],
) -> Corner:
    """A single-lane corner from a batched one; the lane's context goes down as a list of one."""
    takes_context = accepts_context(batched_fn, arity)
    if isinstance(batched_fn, Split):
        return _debatch_split(
            bridge, batched_fn, space_of, arity=arity, takes_context=takes_context
        )

    def lone(answer: object, context: object) -> object:
        contexts = None if context is None else [context]
        return split_lanes(bridge, answer, 1, space_of, contexts, chunks=arity == 2)[0]

    if arity == 1:

        def derived_predict(observation: object, context: object = None) -> object:
            fused = bridge.tree_stack([observation])
            args = (
                (fused, [context])
                if takes_context and context is not None
                else (fused,)
            )
            return lone(batched_fn(*args), context)

        return derived_predict

    def derived_predict_chunk(
        observation: object, horizon: object, context: object = None
    ) -> object:
        fused = bridge.tree_stack([observation])
        args = (
            (fused, horizon, [context])
            if takes_context and context is not None
            else (fused, horizon)
        )
        return lone(batched_fn(*args), context)

    return derived_predict_chunk


def _debatch_split(
    bridge: ValueBridge,
    batched: Split,
    space_of: ActionSpace,
    *,
    arity: Literal[1, 2],
    takes_context: bool,
) -> Split:
    preprocess_batch = batched.preprocess
    forward = batched.forward

    def preprocess_one(observation: object) -> object:
        return preprocess_batch(bridge.tree_stack([observation]))

    def lone(answer: object, context: object) -> object:
        contexts = None if context is None else [context]
        return split_lanes(bridge, answer, 1, space_of, contexts, chunks=arity == 2)[0]

    if arity == 1:

        def forward_one(preprocessed: object, context: object = None) -> object:
            args = (
                (preprocessed, [context])
                if takes_context and context is not None
                else (preprocessed,)
            )
            return lone(forward(*args), context)

        return Split(preprocess_one, forward_one)

    def forward_chunk_one(
        preprocessed: object, horizon: object, context: object = None
    ) -> object:
        args = (
            (preprocessed, horizon, [context])
            if takes_context and context is not None
            else (preprocessed, horizon)
        )
        return lone(forward(*args), context)

    return Split(preprocess_one, forward_chunk_one)


def _first_frame(chunk: object, space: Any = None) -> object:
    """The first action of a chunk, by the rule of the engine's ``split_chunk``."""
    if isinstance(chunk, Mapping):
        items = cast("Mapping[Any, Any]", chunk)
        return {k: _first_frame(v, part_space(space, k)) for k, v in items.items()}
    if isinstance(chunk, (list, tuple)):
        seq = cast("Sequence[object]", chunk)
        if seq and _is_tuple_space(space):
            tuples = isinstance(chunk, list) and all(
                isinstance(item, tuple) for item in seq
            )
            if tuples and are_actions(seq, space):
                return seq[0]
            if not holds_lanes(seq, len(seq), space):
                parts = zip(seq, tuple_spaces(space, len(seq)), strict=True)
                return tuple(_first_of_part(part, child) for part, child in parts)
        if isinstance(chunk, tuple) and not _is_tuple_space(space):
            return seq
        return _first_of(seq, len(seq))
    if getattr(chunk, "ndim", 0) >= 1:
        array = cast("Any", chunk)
        return _first_of(array, array.shape[0])
    return chunk


def _first_of(chunk: Any, length: int) -> object:
    if length == 0:
        raise ValueError(
            "predict_chunk returned an empty chunk; return at least one action"
        )
    return chunk[0]


def _is_tuple_space(space: Any) -> bool:
    return space is not None and space.kind == "tuple"


def _first_of_part(part: object, space: Any) -> object:
    """A part that has one action's shape is no chunk, and stands."""
    if space.kind not in ("dict", "tuple"):
        if _shape(part) == tuple(space.shape):
            return part
        if isinstance(part, tuple):
            return _first_of(part, len(cast("tuple[object, ...]", part)))
    return _first_frame(part, space)


def _shape(value: object) -> tuple[int, ...]:
    if isinstance(value, (list, tuple)):
        items = cast("Sequence[object]", value)
        return (len(items), *(_shape(items[0]) if items else ()))
    return tuple(getattr(value, "shape", ()))


def _chunk_len(chunk: object, *, batched: bool) -> int | None:
    """Frames in one chunk (``batched``: per lane, axis 1), ``None`` if unmeasurable."""
    if isinstance(chunk, Mapping):
        for value in cast("Mapping[Any, Any]", chunk).values():
            if (n := _chunk_len(value, batched=batched)) is not None:
                return n
        return None
    if batched:
        shape = getattr(chunk, "shape", None)
        return int(shape[1]) if shape is not None and len(shape) >= 2 else None
    if isinstance(chunk, list):
        return len(cast("Any", chunk))
    if isinstance(chunk, tuple):
        return None
    if getattr(chunk, "ndim", 0) >= 1:
        return int(cast("Any", chunk).shape[0])
    return None


def _batched_first_frames(chunk: object, n: int, space: object) -> object:
    """The first action of each lane in a batched chunk, whose arrays are ``[n, horizon, ...]``."""
    if isinstance(chunk, Mapping):
        items = cast("Mapping[Any, Any]", chunk)
        return {
            key: _batched_first_frames(value, n, part_space(space, key))
            for key, value in items.items()
        }
    if isinstance(chunk, (list, tuple)):
        seq = cast("Sequence[object]", chunk)
        if holds_lanes(seq, n, space, chunks=True):
            return [_first_frame(lane, space) for lane in seq]
        frames = [
            _batched_first_frames(value, n, part)
            for value, part in zip(seq, tuple_spaces(space, len(seq)), strict=True)
        ]
        return tuple(frames) if isinstance(chunk, tuple) else frames
    return cast("Any", chunk)[:, 0] if getattr(chunk, "ndim", 0) >= 2 else chunk


def _rows(observation: object) -> int:
    """The lanes of a fused observation."""
    while isinstance(observation, (Mapping, tuple)) and observation:
        items = cast("Mapping[Any, object] | tuple[object, ...]", observation)
        observation = next(
            iter(items.values() if isinstance(items, Mapping) else items)
        )
    try:
        return len(cast("Any", observation))
    except TypeError:
        return 1


def _lanes_of(
    chunk: object, observation: object, context: object, space_of: ActionSpace
) -> tuple[int, object, bool]:
    """The lanes of a batched chunk, the space of an action, and whether it is a list of lanes."""
    if not isinstance(chunk, (Mapping, list, tuple)):
        return 0, None, False
    contexts = cast("Sequence[Any] | None", context)
    rows = _rows(observation) if contexts is None else len(contexts)
    space = space_of(contexts)
    lanes = not isinstance(chunk, Mapping) and holds_lanes(
        cast("Sequence[object]", chunk), rows, space, chunks=True
    )
    return rows, space, lanes


def _dechunk(
    chunk_fn: Corner,
    *,
    batched: bool,
    native_chunk: Callable[[], int | None],
    space_of: ActionSpace = lambda _: None,
) -> Corner:
    """A single-action corner from a chunk one: ask for one action and take the first."""
    takes_context = accepts_context(chunk_fn, 2)
    if isinstance(chunk_fn, Split):
        return Split(
            chunk_fn.preprocess,
            _dechunk(
                chunk_fn.forward,
                batched=batched,
                native_chunk=native_chunk,
                space_of=space_of,
            ),
        )

    def derived(observation: object, context: object = None) -> object:
        args = (
            (observation, 1, context)
            if context is not None and takes_context
            else (observation, 1)
        )
        chunk = chunk_fn(*args)
        rows, space, lanes = (
            _lanes_of(chunk, observation, context, space_of)
            if batched
            else (0, None, False)
        )
        declared = native_chunk()
        if declared is not None:
            got = (
                _chunk_len(cast("Sequence[object]", chunk)[0], batched=False)
                if lanes
                else _chunk_len(chunk, batched=batched)
            )
            if got is not None and got != declared:
                raise ValueError(
                    f"the model declares native_chunk={declared} but its chunk corner "
                    f"returned {got} actions where the run asked for 1: return the whole "
                    "chunk, of which the run plays what it needs, or drop the declaration"
                )
        if not batched:
            nested = isinstance(chunk, (Mapping, list, tuple))
            contexts = None if context is None else [context]
            return _first_frame(chunk, space_of(contexts) if nested else None)
        return _batched_first_frames(chunk, rows, space)

    return derived


def _horizon_mode(fn: Corner) -> Literal["positional", "keyword"] | None:
    """How a chunk corner takes the execution horizon; ``None`` when it takes none. ``context`` never is it."""
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return None
    positional = sum(
        p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.name != "context"
        for p in params
    )
    if positional >= 2 or any(p.kind == p.VAR_POSITIONAL for p in params):
        return "positional"
    if any(p.kind == p.KEYWORD_ONLY and p.name == "execution_horizon" for p in params):
        return "keyword"
    return None


def _normalize_chunk(fn: Corner | None) -> Corner | None:  # pyright: ignore[reportUnusedFunction]
    """A chunk corner as ``(observation, horizon)``, whichever signature its author wrote."""
    if fn is None:
        return None
    mode = _horizon_mode(fn)
    if mode == "positional":
        return fn
    chunk_fn = fn
    by_keyword = mode == "keyword"

    if accepts_context(chunk_fn, 1):
        # No horizon but a context: the context takes the horizon's arity slot.
        def normalized_with_context(
            observation: object, execution_horizon: object, context: object = None
        ) -> object:
            if by_keyword:
                return chunk_fn(
                    observation, context, execution_horizon=execution_horizon
                )
            return chunk_fn(observation, context)

        return normalized_with_context

    def normalized(observation: object, execution_horizon: object) -> object:
        if by_keyword:
            return chunk_fn(observation, execution_horizon=execution_horizon)
        return chunk_fn(observation)

    return normalized


def _synthesize_corners(  # pyright: ignore[reportUnusedFunction]
    bridge: ValueBridge,
    predict: Corner | None,
    predict_chunk: Corner | None,
    predict_batch: Corner | None,
    predict_chunk_batch: Corner | None,
    native_chunk: Callable[[], int | None] = lambda: None,
    space_of: ActionSpace = lambda _: None,
) -> tuple[Corner | None, Corner | None, Corner | None, Corner | None]:
    """Derive the missing corners from the more general ones; a chunk corner is never made up.

    ``predict`` comes from ``predict_batch`` before ``predict_chunk``, whose other actions it would discard.
    """
    p, pc, pb, pcb = predict, predict_chunk, predict_batch, predict_chunk_batch
    can_dechunk = bridge.name != identity_bridge.name

    if pcb is not None:
        if pc is None:
            pc = _debatch(bridge, pcb, space_of, arity=2)
        if pb is None and can_dechunk:
            pb = _dechunk(
                pcb, batched=True, native_chunk=native_chunk, space_of=space_of
            )
    if p is None:
        if pb is not None:
            p = _debatch(bridge, pb, space_of, arity=1)
        elif pc is not None and can_dechunk:
            p = _dechunk(
                pc, batched=False, native_chunk=native_chunk, space_of=space_of
            )
    return p, pc, pb, pcb


def overlapping_predicts(
    predict: Corner,
    bridge: ValueBridge,
    episodes: EpisodeStore,
    concurrency: Concurrency,
    observe: Callable[[Value], Any],
) -> Callable[[list[Value], list[Mapping[str, Any]]], list[Value]]:
    takes_context = accepts_context(predict, 1)

    def args(row: tuple[Any, Any] | Exception) -> tuple[Any, ...]:
        if isinstance(row, Exception):
            raise row
        observation, context = row
        return (observation, context) if context is not None else (observation,)

    async def awaited(row: tuple[Any, Any] | Exception) -> Value:
        coroutine = cast("Coroutine[Any, Any, object]", predict(*args(row)))
        return bridge.encode(await coroutine)

    def called(row: tuple[Any, Any] | Exception) -> Value:
        return bridge.encode(predict(*args(row)))

    call: Callable[[Any], Any] = awaited if concurrency.asynchronous else called

    def predict_rows(
        observations: list[Value], context: list[Mapping[str, Any]]
    ) -> list[Value]:
        def row(index: int, observation: Value) -> tuple[Any, Any] | Exception:
            try:
                return (
                    observe(observation),
                    episodes.context(context[index])
                    if takes_context and index < len(context)
                    else None,
                )
            except Exception as error:
                return error

        return concurrency.map(call, [row(*item) for item in enumerate(observations)])

    return predict_rows
