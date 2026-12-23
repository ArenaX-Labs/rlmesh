"""Dict round-trip for action layouts; the Rust codec validates."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields
from typing import Any

from ._codec import fields_from_wire, fields_to_wire
from .action import Action, Actuator


def action_to_dict(action: Action) -> dict[str, Any]:
    """Return the JSON-compatible dict form of an action layout."""
    return {
        "components": [fields_to_wire(component) for component in action.components],
        **fields_to_wire(action, ("clip",)),
    }


def action_from_dict(data: Mapping[str, Any]) -> Action:
    """Build an action layout from canonical (Rust-validated) dict form."""
    components = (
        Actuator(**fields_from_wire(item, fields(Actuator)))
        for item in data["components"]
    )
    clip = data.get("clip")
    return Action(*components, clip=None if clip is None else tuple(clip))


__all__ = ["action_from_dict", "action_to_dict"]
