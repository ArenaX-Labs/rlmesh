"""Resolve env tags and a model spec into an adapter, on the native core."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

from .._entrypoint import resolve_entrypoint
from .._rlmesh import ROTATION_DIMS, adapters_resolve
from .adapter import ActEncShim, Adapter, ObsEncShim, Placement
from .constants import ENV_METADATA_KEY
from .helpers import render_placement
from .specs import (
    Action,
    Concat,
    ConcatPart,
    Custom,
    CustomEncoding,
    EnvTags,
    InputNode,
    ModelLeaf,
    ModelSpec,
    ObsTransform,
    RotationTransform,
    State,
)
from .specs.action_serialization import action_to_dict
from .specs.custom_encoding import LOCAL_ARM
from .specs.model import timing_to_dict
from .specs.model_serialization import is_model_leaf, model_leaf_to_dict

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


def _wire(
    model_spec: ModelSpec, custom: Callable[[Placement, Custom], str]
) -> dict[str, Any]:
    """The spec as wire data, each custom input under the name ``custom`` gives it."""

    def wire(node: InputNode, segments: Placement) -> Any:
        if isinstance(node, Custom):
            return {"type": "custom", "transform": custom(segments, node)}
        if is_model_leaf(node):
            return model_leaf_to_dict(cast(ModelLeaf, node))
        if isinstance(node, Mapping):
            return {key: wire(child, (*segments, key)) for key, child in node.items()}
        if isinstance(node, tuple):
            return [wire(child, (*segments, i)) for i, child in enumerate(node)]
        raise TypeError(f"unexpected input tree node {type(node).__name__}")

    return {
        "input": wire(model_spec.input, ()),
        "output": action_to_dict(model_spec.output),
        "allow": list(model_spec.allow),
        "timing": timing_to_dict(model_spec.timing),
    }


def _iter_leaves(
    node: InputNode, segments: Placement = ()
) -> Iterator[tuple[Placement, ModelLeaf]]:
    if is_model_leaf(node):
        yield segments, cast(ModelLeaf, node)
    elif isinstance(node, Mapping):
        for key, child in node.items():
            yield from _iter_leaves(child, (*segments, key))
    elif isinstance(node, tuple):
        for index, child in enumerate(node):
            yield from _iter_leaves(child, (*segments, index))
    else:
        raise TypeError(f"unexpected input tree node {type(node).__name__}")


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


def _obs_shims(
    segments: Placement, leaf: State | Concat
) -> Iterator[tuple[ObsEncShim, int]]:
    """A shim for each custom-encoded part, and which part it is."""
    placement = render_placement(segments)
    parts: tuple[ConcatPart, ...] = leaf.parts if isinstance(leaf, Concat) else (leaf,)
    custom = False
    for index, part in enumerate(parts):
        if not isinstance(part, State):
            continue
        encoding = part.encoding
        _check_native_encoding(encoding, f"state input {placement!r}")
        if not isinstance(encoding, CustomEncoding):
            continue
        custom = True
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
        shim = ObsEncShim(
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
        yield shim, index
    if not custom:
        return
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


def _address_obs_shims(
    plan: AdapterPlan, obs_shims: list[tuple[ObsEncShim, int]]
) -> tuple[ObsEncShim, ...]:
    """Give each shim its offset inside the resolved state leaf.

    The widths of the parts before it depend on the env, so they come from the plan.
    """
    layouts = {
        tuple(segments): (widths, width)
        for segments, widths, width in plan.state_layouts()
    }
    addressed: list[ObsEncShim] = []
    for shim, part in obs_shims:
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


def _action_shims(action: Action) -> Iterator[ActEncShim]:
    offset = 0
    for component in action.components:
        encoding = component.encoding
        _check_native_encoding(encoding, f"actuator {component.role!r}")
        if isinstance(encoding, CustomEncoding):
            if component.binary:
                raise AdapterResolutionError(
                    f"actuator {component.role!r}: a CustomEncoding cannot be binary"
                )
            if encoding.to_base is None:
                raise AdapterResolutionError(
                    f"actuator {component.role!r}: an action CustomEncoding needs to_base"
                )
            yield ActEncShim(
                offset=offset,
                base=encoding.base,
                width=component.dim,
                name=encoding.name,
                to_base=_resolve_encoding_arm(
                    encoding.to_base, label=f"actuator {component.role!r}"
                ),
            )
        offset += component.dim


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


def _shims(
    model_spec: ModelSpec,
) -> tuple[list[tuple[ObsEncShim, int]], tuple[ActEncShim, ...]]:
    """The repacks of a spec's custom encodings: the native core reads each as its base."""
    observation = [
        shim
        for segments, leaf in _iter_leaves(model_spec.input)
        if isinstance(leaf, (State, Concat))
        for shim in _obs_shims(segments, leaf)
    ]
    return observation, tuple(_action_shims(model_spec.output))


def spec_text(model_spec: ModelSpec) -> str:
    """The spec as JSON for a reader of what it says of its values, running no code of it.

    A custom encoding is its native base there, and a custom input a placeholder.
    """

    def on_base(wire: Any) -> Any:
        if isinstance(wire, list):
            return [on_base(item) for item in cast("list[Any]", wire)]
        if not isinstance(wire, dict):
            return wire
        said = {k: on_base(v) for k, v in cast("dict[str, Any]", wire).items()}
        encoding = said.get("encoding")
        if isinstance(encoding, dict):
            # An input may be named "encoding" too; its "base" is then no name.
            base = cast("dict[str, Any]", encoding).get("base")
            if isinstance(base, str):
                said["encoding"] = base
        return said

    _shims(model_spec)
    wire = _wire(model_spec, lambda segments, _: f"host:{render_placement(segments)}")
    return json.dumps(on_base(wire))


def _model_wire(
    model_spec: ModelSpec, *, trust_entrypoints: bool
) -> tuple[dict[str, Any], dict[Placement, ObsTransform]]:
    """Split a spec into its JSON and the callables that stay here.

    Code never crosses to the native core: a callable is a ``host:<placement>``
    placeholder there, and an entrypoint is imported here once it is trusted.
    """
    customs: dict[Placement, ObsTransform] = {}

    def custom(segments: Placement, leaf: Custom) -> str:
        placement = render_placement(segments)
        if leaf.transform is not None:
            customs[segments] = leaf.transform
            return f"host:{placement}"
        entrypoint = cast(str, leaf.entrypoint)
        if not trust_entrypoints:
            raise AdapterResolutionError(
                f"custom input at {placement!r} references "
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
                f"custom input at {placement!r} could not "
                f"resolve entrypoint {entrypoint!r}: {exc}"
            ) from exc
        return entrypoint

    return _wire(model_spec, custom), customs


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
    obs_shims, act_shims = _shims(model_spec)
    wire, customs = _model_wire(model_spec, trust_entrypoints=trust_entrypoints)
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
        _address_obs_shims(plan, obs_shims),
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
