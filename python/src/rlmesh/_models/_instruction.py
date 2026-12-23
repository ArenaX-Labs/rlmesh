from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple, cast

from ._adapter_mode import NO_ADAPTER

__all__ = ["TextPlacement", "text_placements", "tree_set"]


class TextPlacement(NamedTuple):
    """``as_list``: the leaf declares ``container='list'`` and takes ``[instruction]``."""

    segments: tuple[str | int, ...]
    as_list: bool


def text_placements(spec: object | None) -> tuple[TextPlacement, ...]:
    if spec is None or spec is NO_ADAPTER:
        return ()
    from ..adapters import Text

    input_tree = getattr(spec, "input", None)
    if input_tree is None:
        return ()
    placements: list[TextPlacement] = []

    def walk(node: Any, segments: tuple[str | int, ...]) -> None:
        if isinstance(node, Text):
            placements.append(TextPlacement(segments, node.container == "list"))
        elif isinstance(node, Mapping):
            for key, child in cast("Mapping[str, Any]", node).items():
                walk(child, (*segments, key))
        elif isinstance(node, tuple):
            for index, child in enumerate(cast("tuple[Any, ...]", node)):
                walk(child, (*segments, index))

    walk(input_tree, ())
    return tuple(placements)


def tree_set(tree: Any, segments: tuple[str | int, ...], value: Any) -> Any:
    """``tree`` with ``value`` at ``segments``; rebuilds the path it touches, so the env's observation stays as it is."""
    if not segments:
        return value
    head, rest = segments[0], segments[1:]
    if isinstance(head, int):
        items: list[Any] = list(cast("Sequence[Any]", tree))
        items[head] = tree_set(items[head], rest, value)
        return tuple(items) if isinstance(tree, tuple) else items
    node: dict[str, Any] = (
        dict(cast("Mapping[str, Any]", tree)) if isinstance(tree, Mapping) else {}
    )
    node[head] = tree_set(node.get(head, {}), rest, value)
    return node
