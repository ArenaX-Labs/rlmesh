"""Resolve env tags and a model spec into an adapter, on the native core."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

from .._entrypoint import resolve_entrypoint
from .._rlmesh import ROTATION_DIMS, adapters_resolve
from .adapter import ActEncShim, Adapter, ObsEncShim
from .constants import ENV_METADATA_KEY
from .helpers import render_placement
from .specs import (
    Action,
    Actuator,
    Concat,
    ConcatPart,
    Custom,
    CustomEncoding,
    EnvTags,
    Image,
    InputNode,
    ModelSpec,
    ObsTransform,
    RotationTransform,
    State,
    Text,
)
from .specs.action_serialization import action_to_dict
from .specs.custom_encoding import LOCAL_ARM
from .specs.model import timing_to_dict
from .specs.model_serialization import model_input_to_dict

if TYPE_CHECKING:
    from collections.abc import Iterator

    from .._rlmesh import AdapterPlan
    from ..specs import EnvContract


class AdapterResolutionError(ValueError):
    """Raised when env tags and a model spec cannot be reconciled."""


_PROBES: dict[str, list[float]] = {
    "quat_xyzw": [0.0, 0.0, 0.0, 1.0],
    "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
    "axis_angle": [0.1, -0.2, 0.3],
    "euler_xyz": [0.1, -0.2, 0.3],
    "rot6d": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    "rot6d_rowmajor": [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
}


def _is_leaf(node: object) -> bool:
    return isinstance(node, (Image, State, Concat, Text, Custom))


def _walk_tree(
    node: InputNode,
    *,
    on_leaf: Callable[[tuple[str | int, ...], object], Any],
    on_dict: Callable[[dict[str, Any]], Any],
    on_tuple: Callable[[list[Any]], Any],
    segments: tuple[str | int, ...] = (),
) -> Any:
    def recurse(node: InputNode, segments: tuple[str | int, ...]) -> Any:
        if _is_leaf(node):
            return on_leaf(segments, node)
        if isinstance(node, Mapping):
            return on_dict(
                {key: recurse(child, (*segments, key)) for key, child in node.items()}
            )
        if isinstance(node, tuple):
            return on_tuple(
                [recurse(child, (*segments, index)) for index, child in enumerate(node)]
            )
        raise TypeError(f"unexpected input tree node {type(node).__name__}")

    return recurse(node, segments)


def _iter_leaves(
    node: InputNode, segments: tuple[str | int, ...] = ()
) -> Iterator[tuple[tuple[str | int, ...], object]]:
    if _is_leaf(node):
        yield segments, node
    elif isinstance(node, Mapping):
        for key, child in node.items():
            yield from _iter_leaves(child, (*segments, key))
    elif isinstance(node, tuple):
        for index, child in enumerate(node):
            yield from _iter_leaves(child, (*segments, index))
    else:
        raise TypeError(f"unexpected input tree node {type(node).__name__}")


def _map_leaves(node: InputNode, transform: Any) -> InputNode:
    return cast(
        InputNode,
        _walk_tree(
            node,
            on_leaf=transform,
            on_dict=lambda children: children,
            on_tuple=lambda children: tuple(children),
        ),
    )


def _check_native_encoding(encoding: object, where: str) -> None:
    if isinstance(encoding, str) and encoding not in ROTATION_DIMS:
        raise AdapterResolutionError(
            f"{where} has unknown rotation encoding {encoding!r}; expected one "
            f"of {sorted(ROTATION_DIMS)} or a CustomEncoding"
        )


def _resolve_encoding_arm(
    arm: RotationTransform | str, *, label: str
) -> RotationTransform:
    """Refuse an arm that is a string: only the process that holds the callable can run it."""
    if not isinstance(arm, str):
        return arm
    if arm == LOCAL_ARM:
        raise AdapterResolutionError(
            f"{label}: this custom encoding was read back from a serialized spec; "
            "its in-process transform did not travel, so it cannot be run -- "
            "resolve the original spec (holding the callable) locally"
        )
    raise AdapterResolutionError(
        f"{label}: entrypoint custom-encoding execution is not supported yet; a "
        "custom encoding is a validation/describe schema, not a portable runtime "
        "-- use an in-process callable to run it locally"
    )


def _shadow_state(
    segments: tuple[str | int, ...],
    leaf: State | Concat,
    obs_shims: list[ObsEncShim],
    shim_parts: list[int],
) -> State | Concat:
    """Replace custom-encoded parts by their base, noting one shim and part index each."""
    placement = render_placement(segments)
    parts: tuple[ConcatPart, ...] = leaf.parts if isinstance(leaf, Concat) else (leaf,)
    shadows: list[ConcatPart] = []
    custom = False
    for index, part in enumerate(parts):
        encoding = part.encoding if isinstance(part, State) else None
        _check_native_encoding(encoding, f"state input {placement!r}")
        if not isinstance(encoding, CustomEncoding):
            shadows.append(part)
            continue
        custom = True
        part = cast(State, part)
        if part.index is not None or part.dim not in (None, encoding.width):
            raise AdapterResolutionError(
                f"state input {placement!r}: a CustomEncoding part keeps its base "
                f"width; drop index and set dim={encoding.width} or omit it"
            )
        if part.optional:
            raise AdapterResolutionError(
                f"state input {placement!r}: a CustomEncoding part cannot be optional"
            )
        if encoding.from_base is None:
            raise AdapterResolutionError(
                f"state input {placement!r}: an observation CustomEncoding needs from_base"
            )
        obs_shims.append(
            ObsEncShim(
                segments=segments,
                base=encoding.base,
                width=encoding.width,
                name=encoding.name,
                dtype=leaf.dtype,
                from_base=_resolve_encoding_arm(
                    encoding.from_base, label=f"state input {placement!r}"
                ),
                offset=0,
                native_width=encoding.width,
            )
        )
        shim_parts.append(index)
        shadows.append(replace(part, encoding=encoding.base))
    if not custom:
        return leaf
    # The shim writes into the flat leaf; padding comes after it, these two change it.
    if leaf.reshape is not None:
        raise AdapterResolutionError(
            f"state input {placement!r}: reshape runs before the host-side "
            "encoding shim and would break it; drop it"
        )
    if leaf.container != "array":
        raise AdapterResolutionError(
            f"state input {placement!r}: a CustomEncoding requires container='array'"
        )
    if isinstance(leaf, Concat):
        return Concat(
            *shadows,
            pad_to=leaf.pad_to,
            dtype=leaf.dtype,
            reshape=leaf.reshape,
            container=leaf.container,
            clip=leaf.clip,
        )
    return cast(State, shadows[0])


def _address_obs_shims(
    plan: AdapterPlan, obs_shims: list[ObsEncShim], shim_parts: list[int]
) -> tuple[ObsEncShim, ...]:
    """Give each shim its offset inside the resolved state leaf.

    The widths of the parts before it depend on the env, so they come from the plan.
    """
    layouts = {
        tuple(segments): (widths, width)
        for segments, widths, width in plan.state_layouts()
    }
    addressed: list[ObsEncShim] = []
    for shim, part in zip(obs_shims, shim_parts, strict=True):
        placement = render_placement(shim.segments)
        layout = layouts.get(shim.segments)
        if layout is None:
            raise AdapterResolutionError(
                f"state input {placement!r}: the resolved part widths are not all "
                f"known, so custom encoding {shim.name!r} cannot address its "
                "slice; declare dim on each part"
            )
        widths, native_width = layout
        if widths[part] != shim.width:
            raise AdapterResolutionError(
                f"state input {placement!r}: custom encoding {shim.name!r} needs a "
                f"width-{shim.width} {shim.base} slice but the part resolved to "
                f"{widths[part]} dims"
            )
        addressed.append(
            replace(shim, offset=sum(widths[:part]), native_width=native_width)
        )
    return tuple(addressed)


def _shadow_action(action: Action, act_shims: list[ActEncShim]) -> Action:
    shadow_components: list[Actuator] = []
    offset = 0
    for component in action.components:
        _check_native_encoding(component.encoding, f"actuator {component.role!r}")
        if isinstance(component.encoding, CustomEncoding):
            encoding = component.encoding
            if component.binary:
                raise AdapterResolutionError(
                    f"actuator {component.role!r}: a CustomEncoding cannot be binary"
                )
            if encoding.to_base is None:
                raise AdapterResolutionError(
                    f"actuator {component.role!r}: an action CustomEncoding needs to_base"
                )
            act_shims.append(
                ActEncShim(
                    offset=offset,
                    base=encoding.base,
                    width=component.dim,
                    name=encoding.name,
                    to_base=_resolve_encoding_arm(
                        encoding.to_base, label=f"actuator {component.role!r}"
                    ),
                )
            )
            shadow_components.append(replace(component, encoding=encoding.base))
        else:
            shadow_components.append(component)
        offset += component.dim
    return Action(*shadow_components, clip=action.clip)


def _custom_encodings(model_spec: ModelSpec) -> Iterator[CustomEncoding]:
    for _segments, leaf in _iter_leaves(model_spec.input):
        if isinstance(leaf, State) and isinstance(leaf.encoding, CustomEncoding):
            yield leaf.encoding
        elif isinstance(leaf, Concat):
            for part in leaf.parts:
                if isinstance(part, State) and isinstance(
                    part.encoding, CustomEncoding
                ):
                    yield part.encoding
    for component in model_spec.output.components:
        if isinstance(component.encoding, CustomEncoding):
            yield component.encoding


def _check_inverses(model_spec: ModelSpec) -> None:
    """Round-trip each two-armed encoding on a probe: a mispaired one skews silently.

    NumPy is optional, so it is imported only when there is something to check.
    """
    checkable: list[CustomEncoding] = []
    seen: list[CustomEncoding] = []
    for encoding in _custom_encodings(model_spec):
        if encoding in seen:
            continue
        seen.append(encoding)
        if (
            encoding.is_entrypoint
            or encoding.from_base is None
            or encoding.to_base is None
        ):
            continue
        if _PROBES.get(encoding.base) is None:
            continue
        checkable.append(encoding)
    if not checkable:
        return
    import numpy as np

    for encoding in checkable:
        probe = _PROBES[encoding.base]
        from_base = cast("RotationTransform", encoding.from_base)
        to_base = cast("RotationTransform", encoding.to_base)
        base = np.asarray(probe, dtype=np.float64)
        try:
            custom = np.asarray(from_base(base), dtype=np.float64)
            roundtrip = np.asarray(to_base(custom), dtype=np.float64)
        except Exception as exc:
            raise AdapterResolutionError(
                f"CustomEncoding {encoding.name!r} raised during the inverse "
                f"self-check: {exc}"
            ) from exc
        if roundtrip.shape != base.shape or not np.allclose(roundtrip, base, atol=1e-5):
            raise AdapterResolutionError(
                f"CustomEncoding {encoding.name!r} arms are not inverses: "
                f"to_base(from_base({probe})) = {roundtrip.tolist()}, expected "
                f"{probe}; pass resolve(..., check_inverse=False) to skip"
            )


def _substitute_encodings(
    model_spec: ModelSpec,
) -> tuple[ModelSpec, list[ObsEncShim], list[int], tuple[ActEncShim, ...]]:
    """Let the native core see only encodings it knows; the shims repack the rest."""
    obs_shims: list[ObsEncShim] = []
    shim_parts: list[int] = []
    act_shims: list[ActEncShim] = []

    def shadow_leaf(segments: tuple[str | int, ...], leaf: object) -> object:
        if isinstance(leaf, (State, Concat)):
            return _shadow_state(segments, leaf, obs_shims, shim_parts)
        return leaf

    shadow_input = _map_leaves(model_spec.input, shadow_leaf)
    shadow_action = _shadow_action(model_spec.output, act_shims)
    shadow = ModelSpec(
        input=shadow_input,
        output=shadow_action,
        allow=model_spec.allow,
        timing=model_spec.timing,
    )
    return shadow, obs_shims, shim_parts, tuple(act_shims)


def spec_text(model_spec: ModelSpec) -> str:
    """The spec as JSON for a reader of what it says of its values, running no code of it.

    A custom encoding is its native base, and a custom input a placeholder.
    """
    shadow, *_ = _substitute_encodings(model_spec)

    def readable(segments: tuple[str | int, ...], leaf: object) -> Any:
        if isinstance(leaf, Custom):
            return {"type": "custom", "transform": f"host:{render_placement(segments)}"}
        return model_input_to_dict(cast(InputNode, leaf))

    said = {
        "input": _walk_tree(
            shadow.input,
            on_leaf=readable,
            on_dict=lambda children: children,
            on_tuple=lambda children: children,
        ),
        "output": action_to_dict(shadow.output),
        "allow": list(shadow.allow),
        "timing": timing_to_dict(shadow.timing),
    }
    return json.dumps(said)


def _model_wire(
    model_spec: ModelSpec, *, trust_entrypoints: bool
) -> tuple[dict[str, Any], dict[tuple[str | int, ...], ObsTransform]]:
    """Split a spec into its JSON and the callables that stay here.

    Code never crosses to the native core: a callable is a ``host:<placement>``
    placeholder there, and an entrypoint is imported here once it is trusted.
    """
    customs: dict[tuple[str | int, ...], ObsTransform] = {}

    def wire_leaf(segments: tuple[str | int, ...], leaf: object) -> Any:
        if isinstance(leaf, Custom):
            if leaf.transform is not None:
                customs[segments] = leaf.transform
                wire_transform = f"host:{render_placement(segments)}"
            else:
                entrypoint = cast(str, leaf.entrypoint)
                if not trust_entrypoints:
                    raise AdapterResolutionError(
                        f"custom input at {render_placement(segments)!r} references "
                        f"entrypoint {entrypoint!r}; pass "
                        "resolve(..., trust_entrypoints=True) to allow importing it"
                    )
                try:
                    customs[segments] = cast(
                        ObsTransform,
                        resolve_entrypoint(entrypoint, label="custom input transform"),
                    )
                except (ImportError, AttributeError) as exc:
                    raise AdapterResolutionError(
                        f"custom input at {render_placement(segments)!r} could not "
                        f"resolve entrypoint {entrypoint!r}: {exc}"
                    ) from exc
                wire_transform = entrypoint
            return {"type": "custom", "transform": wire_transform}
        return model_input_to_dict(cast(InputNode, leaf))

    wire_input = _walk_tree(
        model_spec.input,
        on_leaf=wire_leaf,
        on_dict=lambda children: children,
        on_tuple=lambda children: children,
    )
    wire: dict[str, Any] = {
        "input": wire_input,
        "output": action_to_dict(model_spec.output),
    }
    if model_spec.allow:
        wire["allow"] = list(model_spec.allow)
    timing = timing_to_dict(model_spec.timing)
    if timing:
        wire["timing"] = timing
    return wire, customs


def resolve(
    env_tags: EnvTags,
    observation_space: object,
    action_space: object,
    model_spec: ModelSpec,
    *,
    trust_entrypoints: bool = False,
    check_inverse: bool = True,
) -> Adapter:
    """Derive an :class:`Adapter` for an env/model pair.

    Args:
        env_tags: The environment's observation/action tags.
        observation_space: The environment's observation space, from gymnasium
            or ``rlmesh.spaces``.
        action_space: The environment's action space.
        model_spec: The model's declared input/output format.
        trust_entrypoints: Import the ``module:callable`` strings of custom
            inputs. Leave False for a spec from an untrusted source.
        check_inverse: Round-trip each two-armed
            :class:`~rlmesh.adapters.CustomEncoding` on a probe. Set False for
            one that is not invertible on purpose.

    Returns:
        The adapter for observations and actions.

    Raises:
        AdapterResolutionError: If a model input or action component has no
            usable counterpart in the env tags and spaces.
    """
    try:
        env_tags_json = json.dumps(env_tags.to_dict())
    except ValueError as exc:
        raise AdapterResolutionError(str(exc)) from None
    return _resolve_with_env_json(
        env_tags_json,
        observation_space,
        action_space,
        model_spec,
        trust_entrypoints=trust_entrypoints,
        check_inverse=check_inverse,
    )


def _resolve_with_env_json(
    env_tags_json: str,
    observation_space: object,
    action_space: object,
    model_spec: ModelSpec,
    *,
    trust_entrypoints: bool,
    check_inverse: bool,
) -> Adapter:
    """A peer's tags go in as they came: the native reader tolerates kinds this build does not know."""
    if check_inverse:
        _check_inverses(model_spec)
    shadow, obs_shims, shim_parts, act_shims = _substitute_encodings(model_spec)
    wire, customs = _model_wire(shadow, trust_entrypoints=trust_entrypoints)
    try:
        plan = adapters_resolve(
            env_tags_json,
            observation_space,
            action_space,
            json.dumps(wire),
        )
    except ValueError as exc:
        raise AdapterResolutionError(str(exc)) from None
    return Adapter(
        plan,
        customs,
        _address_obs_shims(plan, obs_shims, shim_parts),
        act_shims,
    )


def resolve_from_contract(
    contract: EnvContract,
    model_spec: ModelSpec,
    *,
    trust_entrypoints: bool = False,
    check_inverse: bool = True,
) -> Adapter:
    """Derive an :class:`Adapter` from an env contract and a model spec.

    Reads the tags an env served with :func:`rlmesh.adapters.tag` publishes, and its
    spaces, then resolves as :func:`resolve` does.

    Args:
        contract: The environment contract (e.g. ``remote_env.env_contract``).
        model_spec: The model's declared input/output format.
        trust_entrypoints: See :func:`resolve`.
        check_inverse: See :func:`resolve`.

    Raises:
        AdapterResolutionError: If the contract carries no tags, or
            resolution fails.
    """
    metadata = cast("dict[str, Any] | None", contract.metadata) or {}
    # Not ``EnvTags.from_metadata``: it refuses the unknown kinds of a newer peer.
    env_tags_raw = metadata.get(ENV_METADATA_KEY)
    if env_tags_raw is None:
        raise AdapterResolutionError(
            "env contract carries no adapter tags under "
            f"{ENV_METADATA_KEY!r}; serve the env with rlmesh.adapters.tag(...)"
        )
    if not isinstance(env_tags_raw, Mapping):
        raise AdapterResolutionError(
            f"metadata key {ENV_METADATA_KEY!r} must hold a mapping"
        )
    try:
        env_tags_json = json.dumps(env_tags_raw, allow_nan=False)
    except (ValueError, TypeError) as exc:
        # ValueError: NaN or inf. TypeError: a value that is not JSON.
        raise AdapterResolutionError(
            f"env contract tags are not serializable JSON: {exc}"
        ) from None
    return _resolve_with_env_json(
        env_tags_json,
        contract.observation_space,
        contract.action_space,
        model_spec,
        trust_entrypoints=trust_entrypoints,
        check_inverse=check_inverse,
    )


__all__ = ["resolve", "resolve_from_contract"]
