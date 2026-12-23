from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

from .._value_conversion import from_value

if TYPE_CHECKING:
    from .._value_conversion import ValueBridge
    from ..adapters import Action

__all__ = ["Reader", "env_image_roles", "resolve_read_adapter"]


class Reader:
    """Reads an env's observations by role: ``{role: value}``, built by a run context's ``read``.

    A bare role keeps the env's own encoding; an :class:`~rlmesh.adapters.Image` or
    :class:`~rlmesh.adapters.State` converts. Values are in the env's framework.
    """

    def __init__(
        self, adapter: Any, roles: tuple[str, ...], bridge: ValueBridge
    ) -> None:
        self._adapter = adapter
        self._roles = roles
        self._bridge = bridge

    @property
    def roles(self) -> tuple[str, ...]:
        """The roles this reader extracts, in declaration order."""
        return self._roles

    def __call__(self, observation: object) -> dict[str, Any]:
        """``{role: value}`` of one observation, which it does not change."""
        value = self._adapter.transform_obs_value(
            observation, input_bridge=self._bridge, custom_bridge=self._bridge
        )
        return cast("dict[str, Any]", from_value(value, self._bridge))


def _obs_tag_node(node: Any, role: str) -> Any:
    from ..adapters import ImageTag, Split, StateTag, TextTag

    if isinstance(node, Mapping):
        children: Any = cast("Any", node).values()
    elif isinstance(node, tuple):
        children = cast("Any", node)
    else:
        if isinstance(node, (ImageTag, StateTag, TextTag)):
            return node if node.role == role else None
        if isinstance(node, Split):
            return node if any(f.role == role for f in node.fields) else None
        return None
    for child in children:
        found = _obs_tag_node(child, role)
        if found is not None:
            return found
    return None


def _read_leaf(item: object, env_tags: Any) -> tuple[str, Any]:
    from ..adapters import (
        AdapterResolutionError,
        Image,
        ImageTag,
        Split,
        State,
        StateTag,
        Text,
        TextTag,
    )

    if isinstance(item, str):
        node = _obs_tag_node(env_tags.observation, item)
        if isinstance(node, ImageTag):
            # A bare image role keeps the env's declared layout so a chw
            # frame is not transposed to hwc.
            return item, Image(item, layout=node.layout)
        if isinstance(node, (StateTag, Split)):
            return item, State(item)
        if isinstance(node, TextTag):
            return item, Text(item)
        raise AdapterResolutionError(
            f"the env declares no observation role {item!r} to read; pass an "
            f"explicit leaf (e.g. State({item!r})) or use a role the env tags"
        )
    role = getattr(item, "role", None)
    if not isinstance(role, str):
        raise TypeError(
            "a read item must be a role string or a single-role model-input leaf "
            f"(Image/State/Text); got {type(item).__name__}"
        )
    return role, item


def env_image_roles(contract: Any) -> list[str]:
    from ..adapters import EnvTags

    env_tags = EnvTags.from_metadata(getattr(contract, "metadata", None) or {})
    if env_tags is None:
        return []
    return list(env_tags.observation_roles.images)


def _read_only_action(action: Action) -> Action:
    """The env's action without its clips, which a model's spec may not carry and a read does not need."""
    components = tuple(
        replace(c, clip=False) if c.clip else c for c in action.components
    )
    return type(action)(*components, clip=None)


def resolve_read_adapter(
    contract: Any, items: tuple[object, ...], trust: bool
) -> tuple[Any, tuple[str, ...]]:
    """The env's own action rides along, since a spec needs an output; nothing is written on a read."""
    from ..adapters import (
        AdapterResolutionError,
        EnvTags,
        ModelSpec,
        resolve_from_contract,
    )

    if contract is None:
        raise AdapterResolutionError(
            "reading by role needs an env contract, but the env exposes none"
        )
    env_tags = EnvTags.from_metadata(getattr(contract, "metadata", None) or {})
    if env_tags is None:
        raise AdapterResolutionError(
            "the env publishes no adapter tags, so there are no roles to read; "
            "serve it with rlmesh.adapters.tag(...)"
        )
    pairs = [_read_leaf(item, env_tags) for item in items]
    roles = tuple(role for role, _ in pairs)
    if len(set(roles)) != len(roles):
        raise AdapterResolutionError(f"a role is read more than once: {list(roles)}")
    spec = ModelSpec(
        input={role: leaf for role, leaf in pairs},
        output=_read_only_action(env_tags.action),
    )
    return resolve_from_contract(contract, spec, trust_entrypoints=trust), roles
