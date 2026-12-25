"""Attach env tags to an environment."""

from __future__ import annotations

import json
import warnings
from collections.abc import Mapping
from typing import Any, TypeVar, cast

from .._rlmesh import adapters_join_check
from .resolver import AdapterResolutionError
from .specs import EnvTags
from .specs._codec import warn_unknown_words

EnvT = TypeVar("EnvT")


def tag(env: EnvT, tags: EnvTags, *, validate: bool = True) -> EnvT:
    """Publish ``tags`` in ``env.metadata`` and return the env.

    With ``validate=True`` the tags are checked against the env's spaces, raising
    :class:`AdapterResolutionError` where a role or width does not fit.
    """
    try:
        fragment = tags.to_metadata()
    except ValueError as exc:
        raise AdapterResolutionError(str(exc)) from None
    warn_unknown_words(tags, stacklevel=2)
    if validate:
        check_tags(env, tags)
    existing = getattr(env, "metadata", None)
    merged: dict[str, Any] = (
        dict(cast("Mapping[str, Any]", existing))
        if isinstance(existing, Mapping)
        else {}
    )
    merged.update(fragment)
    # Assigning shadows the class-level ``metadata`` with an instance attribute.
    env.metadata = merged  # type: ignore[attr-defined]
    return env


def check_tags(env: object, tags: EnvTags) -> None:
    """Raise unless ``tags`` fit the env's single-lane spaces."""
    is_vector = any(
        hasattr(env, name)
        for name in ("num_envs", "single_observation_space", "single_action_space")
    )
    prefix = "single_" if is_vector else ""
    observation_space = getattr(env, f"{prefix}observation_space", None)
    action_space = getattr(env, f"{prefix}action_space", None)
    if observation_space is None or action_space is None:
        raise AdapterResolutionError(
            "cannot validate tags: env exposes no observation_space/"
            "action_space; pass validate=False to tag without checking"
        )
    try:
        advisories = adapters_join_check(
            json.dumps(tags.to_dict()), observation_space, action_space
        )
    except ValueError as exc:
        raise AdapterResolutionError(str(exc)) from None
    for note in advisories:
        warnings.warn(str(note), stacklevel=3)


__all__ = ["tag"]
