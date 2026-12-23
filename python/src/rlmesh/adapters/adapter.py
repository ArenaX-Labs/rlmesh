"""The runtime adapter that applies a resolved plan to observations and actions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Generic, TypeVar, cast, final

from .._value_conversion import ValueBridge, from_value, to_value
from ..numpy import NumpyArray, ensure_available
from ..types import Value
from .specs import ObsTransform, RotationTransform

if TYPE_CHECKING:
    from .._rlmesh import AdapterPlan, Advisory

ActionT = TypeVar("ActionT")

RawObs = Mapping[str, Any] | NumpyArray

Placement = tuple[str | int, ...]

# As ``OBS_ROOT_KEY`` in the native core.
_OBS_ROOT_KEY = "<obs>"


def render_placement(segments: Placement) -> str:
    """Render a tree position as the native ``NodePath`` does.

    Keys are not escaped, so one with a ``.`` or ``[`` renders like the nested path it
    spells; :meth:`Adapter.serve_route` refuses such a collision.
    """
    if not segments:
        return "<root>"
    out = ""
    for position, segment in enumerate(segments):
        if isinstance(segment, int):
            out += f"[{segment}]"
        else:
            out += ("." if position > 0 else "") + segment
    return out


def _numpy_value_bridge() -> ValueBridge:
    from ..numpy import _numpy_bridge  # pyright: ignore[reportPrivateUsage]

    return _numpy_bridge


def _serve_custom(
    transform: ObsTransform, bridge: ValueBridge
) -> Callable[[Value], Value]:
    def call(observation: Value) -> Value:
        return bridge.encode(transform(cast("Any", bridge.decode(observation))))

    return call


@dataclass(frozen=True)
class ObsEncShim:
    """Repacks ``[offset, offset + width)`` of a state leaf from base to custom.

    ``segments`` is the leaf's path in the input tree, empty for a bare leaf.
    """

    segments: tuple[str | int, ...]
    base: str
    width: int
    name: str
    dtype: str
    from_base: RotationTransform
    offset: int
    native_width: int


@dataclass(frozen=True)
class ActEncShim:
    """Repacks a slice of the model's action from custom back to its base, before the native conversion."""

    offset: int
    base: str
    width: int
    name: str
    to_base: RotationTransform


def _tree_get(tree: Any, segments: Placement) -> Any:
    node = tree
    for segment in segments:
        node = node[segment]
    return node


def _tree_contains(tree: Any, segments: Placement) -> bool:
    node = tree
    for segment in segments:
        if isinstance(segment, int):
            if not isinstance(node, (list, tuple)):
                return False
            if segment >= len(cast("Sequence[object]", node)):
                return False
        elif not isinstance(node, Mapping) or segment not in node:
            return False
        node = node[segment]
    return True


def _tree_set(tree: Any, segments: Placement, value: Any) -> Any:
    """Return ``tree`` with the value at ``segments`` replaced.

    An empty placeholder takes whichever container its segment needs.
    """
    if not segments:
        return value
    head, rest = segments[0], segments[1:]
    if isinstance(head, int):
        if isinstance(tree, Mapping) and not tree:
            tree = []
        if not isinstance(tree, (list, tuple)):
            raise ValueError(
                f"payload placement conflict: expected a list to place index [{head}]"
            )
        items = list(cast("Sequence[Any]", tree))
        if head >= len(items):
            items.extend({} for _ in range(head + 1 - len(items)))
        items[head] = _tree_set(items[head], rest, value)
        return items
    if isinstance(tree, (list, tuple)) and not tree:
        tree = {}
    if not isinstance(tree, Mapping):
        raise ValueError(
            f"payload placement conflict: expected a mapping to place key {head!r}"
        )
    node = dict(cast("Mapping[Any, Any]", tree))
    node[head] = _tree_set(node.get(head, {}), rest, value)
    return node


class AdapterBase(ABC, Generic[ActionT]):
    """Base class for env-to-model adapters.

    :func:`rlmesh.adapters.resolve` builds the spec-driven one (:class:`Adapter`).
    Subclass this for a pairing specs cannot express, and use it wherever an adapter
    is taken. It may hold state across steps, which :meth:`reset` clears at an
    episode boundary.
    """

    @abstractmethod
    def transform_obs(self, raw_obs: RawObs) -> Any:
        """Convert a raw env observation into the model input payload.

        ``raw_obs`` is a mapping for a Dict space, or the bare value for any other.
        """

    @abstractmethod
    def transform_action(self, raw_action: object) -> ActionT:
        """Convert a model action output into the env action."""

    def reset(self) -> None:
        """Clear episode-scoped state at an episode boundary."""

    def observe(self, raw_obs: RawObs) -> None:
        """Advance episode-scoped state for a step that predicted nothing.

        Called for each env step whose action came from a replayed chunk, so a frame
        history still sees consecutive steps.
        """

    def explain(self) -> str:
        """Return a human-readable summary of the adapter."""
        return f"{type(self).__name__} (custom adapter)"

    def wrap_predict(
        self, predict_fn: Callable[[Any], object]
    ) -> Callable[[Any], ActionT]:
        """Wrap a model predict function with both transforms.

        ``predict_fn`` receives what :meth:`transform_obs` returns. The callable this
        returns takes a raw env observation and gives an env-ready action, one per step,
        for :class:`rlmesh.numpy.Model`.
        """

        def predict(raw_obs: Any) -> ActionT:
            raw_action = predict_fn(self.transform_obs(raw_obs))
            return self.transform_action(raw_action)

        return predict


@final
class Adapter(AdapterBase[NumpyArray]):
    """A resolved env-to-model adapter; build one with :func:`resolve`."""

    def __init__(
        self,
        plan: AdapterPlan,
        customs: Mapping[Placement, ObsTransform],
        obs_enc_shims: tuple[ObsEncShim, ...] = (),
        action_enc_shims: tuple[ActEncShim, ...] = (),
    ) -> None:
        self._plan = plan
        self._customs = dict(customs)
        self._history_keys = tuple(plan.history_keys())
        self._obs_enc_shims = obs_enc_shims
        self._action_enc_shims = action_enc_shims

    def transform_obs_value(
        self,
        raw_obs: RawObs,
        *,
        input_bridge: ValueBridge | None = None,
        custom_bridge: ValueBridge | None = None,
    ) -> Value:
        """Convert a raw env observation into a canonical Value-tree payload.

        Only the observation keys the plan reads are encoded, so a key nobody uses never
        stops a step. Custom inputs still see the whole raw observation.
        """
        obs: Mapping[str, Any] = (
            raw_obs if isinstance(raw_obs, Mapping) else {_OBS_ROOT_KEY: raw_obs}
        )
        selected = {
            key: obs[key] for key in self._plan.referenced_obs_keys() if key in obs
        }
        payload = cast(
            "Value", self._plan.transform_obs(to_value(selected, input_bridge))
        )
        payload = self._repack_obs(payload)
        for segments, transform in self._customs.items():
            value = to_value(transform(obs), custom_bridge)
            payload = _tree_set(payload, segments, value)
        return payload

    def transform_obs(self, raw_obs: RawObs) -> Any:
        """Convert a raw env observation into the model input payload.

        The payload has the shape of the model's input: a dict, a list for a tuple, or a
        bare value for a single leaf.
        """
        bridge = _numpy_value_bridge()
        return from_value(
            self.transform_obs_value(
                raw_obs, input_bridge=bridge, custom_bridge=bridge
            ),
            bridge,
        )

    def _apply_obs_enc(self, shim: ObsEncShim, value: Any) -> NumpyArray:
        import numpy as np

        placement = render_placement(shim.segments)
        leaf = cast("NumpyArray", np.asarray(value))
        if leaf.ndim != 1 or int(leaf.size) != shim.native_width:
            raise ValueError(
                f"custom encoding {shim.name!r} for {placement!r} expected a flat "
                f"width-{shim.native_width} state, got shape {leaf.shape}"
            )
        stop = shim.offset + shim.width
        base = cast("NumpyArray", leaf[shim.offset : stop])
        out = cast("NumpyArray", np.asarray(shim.from_base(base)))
        # Refused, not flattened: that could reorder the elements.
        if out.ndim != 1 or int(out.size) != shim.width:
            raise ValueError(
                f"custom encoding {shim.name!r} for {placement!r} must "
                f"return a flat width-{shim.width} vector, from_base returned "
                f"shape {out.shape}"
            )
        # A copy: the caller holds the payload.
        repacked = cast("NumpyArray", leaf.astype(np.dtype(shim.dtype)))
        repacked[shim.offset : stop] = out
        return repacked

    def observe(
        self, raw_obs: RawObs, *, input_bridge: ValueBridge | None = None
    ) -> None:
        """Advance the frame windows for a step that predicted nothing.

        Runs no custom transform. The step is counted, so a part reading the previous
        action finds the one executed here. Without ``input_bridge`` the observation is
        read as NumPy.
        """
        if not self._history_keys:
            return
        obs: Mapping[str, Any] = (
            raw_obs if isinstance(raw_obs, Mapping) else {_OBS_ROOT_KEY: raw_obs}
        )
        selected = {
            key: obs[key] for key in self._plan.referenced_obs_keys() if key in obs
        }
        bridge = input_bridge if input_bridge is not None else _numpy_value_bridge()
        self._plan.transform_history(to_value(selected, bridge))

    def history_windows(self) -> tuple[tuple[str, int, int], ...]:
        """``(placement, span, frame_bytes)`` per frame window, per live episode.

        ``span`` is how many *consecutive* frames are held to reach the oldest one (7 for
        ``stack=4, stride=2``). ``frame_bytes`` is ``0`` when the env's camera size is
        unknown.
        """
        return tuple(self._plan.history_windows())

    def history_keys(self) -> tuple[str, ...]:
        """Canonical placements of the inputs that hold per-episode history.

        Empty means :meth:`observe` does nothing and may be skipped.
        """
        return self._history_keys

    def reset(self) -> None:
        """Clear the frame-history windows at an episode boundary.

        Only for the local loop of a single env: a served model keeps its own windows.
        """
        self._plan.reset_history()

    def _apply_action_enc(self, raw_action: object) -> object:
        if not self._action_enc_shims:
            return raw_action
        import numpy as np

        if isinstance(raw_action, Mapping):
            raise TypeError(
                "a CustomEncoding on an action component requires the model to "
                "emit a flat array action, not a mapping"
            )
        # A copy: the array is the caller's.
        action = cast("NumpyArray", np.array(raw_action, dtype=np.float64))
        if action.ndim != 1:
            raise ValueError(
                "a CustomEncoding on an action component requires a 1-D action "
                f"vector, got shape {action.shape}"
            )
        for shim in self._action_enc_shims:
            stop = shim.offset + shim.width
            segment = cast("NumpyArray", action[shim.offset : stop])
            converted = cast("NumpyArray", np.asarray(shim.to_base(segment)))
            if converted.ndim != 1 or int(converted.size) != shim.width:
                raise ValueError(
                    f"custom encoding {shim.name!r} must return a flat width-"
                    f"{shim.width} vector, to_base returned shape {converted.shape}"
                )
            action[shim.offset : stop] = converted
        return action

    def transform_action_value(
        self,
        raw_action: object,
        *,
        action_bridge: ValueBridge | None = None,
    ) -> Value:
        """Convert a model action vector into a canonical env action value."""
        if self._action_enc_shims:
            ensure_available()
            numpy_bridge = _numpy_value_bridge()
            raw_action = self._apply_action_enc(
                from_value(to_value(raw_action, action_bridge), numpy_bridge)
            )
            action_value = to_value(raw_action, numpy_bridge)
        else:
            action_value = to_value(raw_action, action_bridge)
        return cast("Value", self._plan.transform_action(action_value))

    def transform_action(self, raw_action: object) -> NumpyArray:
        """Convert a model action vector into the env action vector."""
        bridge = _numpy_value_bridge()
        return cast(
            "NumpyArray",
            from_value(
                self.transform_action_value(raw_action, action_bridge=bridge),
                bridge,
            ),
        )

    def serve_route(self, bridge: ValueBridge) -> dict[str, object]:
        """Return the native plan and the Python holes the served engine calls."""
        # The engine finds these by ``NodePath::to_string()``.
        customs = {
            render_placement(segments): _serve_custom(transform, bridge)
            for segments, transform in self._customs.items()
        }
        if len(customs) != len(self._customs):
            rendered = sorted(render_placement(s) for s in self._customs)
            colliding = sorted({r for r in rendered if rendered.count(r) > 1})
            raise ValueError(
                "custom input placements render to colliding route keys "
                f"{colliding}; the served engine routes by the rendered path, so "
                "Dict keys containing '.' or '[' must not shadow another custom "
                "input's placement -- rename the colliding keys"
            )
        return {
            "plan": self._plan,
            "customs": customs,
            "obs_encodings": self._repack_obs if self._obs_enc_shims else None,
            "action_encodings": (
                self._repack_action if self._action_enc_shims else None
            ),
        }

    def _repack_obs(self, payload: Value) -> Value:
        numpy_bridge = _numpy_value_bridge()
        result: Value = payload
        for shim in self._obs_enc_shims:
            if _tree_contains(result, shim.segments):
                repacked = to_value(
                    self._apply_obs_enc(
                        shim, from_value(_tree_get(result, shim.segments), numpy_bridge)
                    ),
                    numpy_bridge,
                )
                result = _tree_set(result, shim.segments, repacked)
        return result

    def _repack_action(self, action: Value) -> Value:
        numpy_bridge = _numpy_value_bridge()
        raw = self._apply_action_enc(from_value(action, numpy_bridge))
        return to_value(raw, numpy_bridge)

    def explain(self) -> str:
        """Return a human-readable summary of the resolved transformations."""
        native = self._plan.describe()
        if not self._obs_enc_shims and not self._action_enc_shims:
            return native
        lines = [native, "host-side encodings:"]
        for shim in self._obs_enc_shims:
            placement = render_placement(shim.segments)
            stop = shim.offset + shim.width
            lines.append(
                f"  obs    {placement!r}[{shim.offset}:{stop}]: "
                f"{shim.base} -> {shim.name}"
            )
        for shim in self._action_enc_shims:
            stop = shim.offset + shim.width
            lines.append(f"  action [{shim.offset}:{stop}]: {shim.name} -> {shim.base}")
        return "\n".join(lines)

    def advisories(self) -> list[Advisory]:
        """Per-env data-loss and fabrication notes for this resolved adapter.

        ``severity`` is ``"caution"`` where the adapter made up or replaced data the model
        sees (a camera bound under another role, a zero-filled frame), and ``"info"`` for
        the rest. ``str(note)`` is the message.
        """
        return list(self._plan.advisories())


__all__ = ["Adapter", "AdapterBase"]
