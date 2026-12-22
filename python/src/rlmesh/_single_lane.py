"""Serve a one-lane vectorized env as the scalar env it is."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast

_AUTORESET_KEY = "autoreset_mode"


def _mode_name(mode: object) -> str:
    return str(getattr(mode, "name", mode)).upper()


def _check_autoreset_mode(mode: object) -> None:
    """Hold a present ``autoreset_mode`` to the rule every served env follows."""
    if mode is None:
        raise ValueError(
            'metadata["autoreset_mode"] is present but None; set it to a gymnasium '
            'AutoresetMode enum or one of "NextStep"/"SameStep"/"Disabled", or omit '
            "the key entirely to default to DISABLED"
        )
    if _mode_name(mode) == "SAME_STEP" or getattr(mode, "value", mode) == "SameStep":
        raise ValueError(
            "a one-lane vector env with SAME_STEP autoreset returns the next "
            "episode's first observation in place of the terminal one; "
            "construct it with NEXT_STEP autoreset"
        )
    value = getattr(mode, "value", mode)
    if not isinstance(value, str):
        raise ValueError(
            'metadata["autoreset_mode"] must be a gymnasium AutoresetMode enum or one '
            f'of "NextStep"/"SameStep"/"Disabled", got {mode!r}'
        )
    if value not in ("NextStep", "Disabled"):
        raise ValueError(
            f'unrecognized metadata["autoreset_mode"] {value!r}; expected a gymnasium '
            'AutoresetMode enum or one of "NextStep"/"SameStep"/"Disabled"'
        )


class SingleLaneEnv:
    """A scalar view of a vectorized env with ``num_envs == 1``.

    Every leaf loses (observations, info) or gains (actions) its leading batch
    axis. The runtime owns resets: after an episode ends it calls ``reset()``,
    which also clears a NEXT_STEP env's pending autoreset, so the lane is never
    reset twice.
    """

    def __init__(self, env: Any):
        metadata: dict[str, Any] = dict(getattr(env, "metadata", None) or {})
        if _AUTORESET_KEY in metadata:
            _check_autoreset_mode(metadata[_AUTORESET_KEY])
        self.env = env
        self.observation_space = env.single_observation_space
        self.action_space = env.single_action_space
        self.metadata = {k: v for k, v in metadata.items() if k != _AUTORESET_KEY}

    def __getattr__(self, name: str) -> Any:
        # Hide the vector shape, or the server would detect a vector again.
        if name == "num_envs" or name.startswith("single_"):
            raise AttributeError(name)
        return getattr(self.env, name)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        obs, info = self.env.reset(seed=seed, options=options)
        return _lane0(self.observation_space, obs), _info0(info)

    def step(self, action: Any):
        obs, reward, terminated, truncated, info = self.env.step(
            _batch1(self.action_space, action)
        )
        return (
            _lane0(self.observation_space, obs),
            float(reward[0]),
            bool(terminated[0]),
            bool(truncated[0]),
            _info0(info),
        )

    def render(self) -> Any:
        rendered = self.env.render()
        # One frame of the whole vector is its one lane's.
        return rendered[0] if _per_lane(rendered) else rendered

    def close(self) -> None:
        self.env.close()


def _per_lane(rendered: Any) -> bool:
    if isinstance(rendered, list | tuple):
        items = cast("Sequence[Any]", rendered)
        first = items[0] if items else None
        if first is None or hasattr(first, "shape"):
            return True
    match _shape(rendered):
        case (_, _, _, _):
            return True
        case (1, _, channels):
            return channels not in (3, 4)
        case _:
            return False


def _shape(value: Any) -> tuple[int, ...]:
    if hasattr(value, "shape"):
        return tuple(value.shape)
    if isinstance(value, list | tuple):
        items = cast("Sequence[Any]", value)
        return (len(items), *(_shape(items[0]) if items else ()))
    return ()


def _lane0(space: Any, value: Any) -> Any:
    children = _children(space)
    if isinstance(children, Mapping):
        return {key: _lane0(sub, value[key]) for key, sub in children.items()}
    if isinstance(children, Sequence):
        return tuple(
            _lane0(sub, part) for sub, part in zip(children, value, strict=True)
        )
    return value[0]


def _batch1(space: Any, value: Any) -> Any:
    children = _children(space)
    if isinstance(children, Mapping):
        return {key: _batch1(sub, value[key]) for key, sub in children.items()}
    if isinstance(children, Sequence):
        return tuple(
            _batch1(sub, part) for sub, part in zip(children, value, strict=True)
        )
    return value[None] if hasattr(value, "shape") else [value]


def _children(space: Any) -> Mapping[str, Any] | Sequence[Any] | None:
    return cast(
        "Mapping[str, Any] | Sequence[Any] | None", getattr(space, "spaces", None)
    )


def _info0(info: Mapping[str, Any]) -> dict[str, Any]:
    lane: dict[str, Any] = {}
    for key, value in info.items():
        if key.startswith("_"):
            continue
        mask = info.get(f"_{key}")
        if mask is not None and not mask[0]:
            continue
        if isinstance(value, Mapping):
            lane[key] = _info0(cast("Mapping[str, Any]", value))
        elif (
            not isinstance(value, (str, bytes))
            and hasattr(value, "__len__")
            and len(value) == 1
        ):
            lane[key] = value[0]
        else:
            lane[key] = value
    return lane
