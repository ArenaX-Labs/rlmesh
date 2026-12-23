from __future__ import annotations

import functools
import inspect
import itertools
import math
import numbers
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar, cast, final

from rlmesh.types import EnvLike

if TYPE_CHECKING:
    from ._value_conversion import ValueBridge
    from .adapters import EnvTags
    from .params import ParamSpec

_MAX_TAG_BRANCHES = 8
_MAX_CHUNK = 1024


class EnvFactory(ABC):
    """Builds environments: set ``tags`` and implement ``make``.

    One subclass per observation and action contract. ``make`` returns one env or a vectorized
    batch; the task and ``num_envs`` are its parameters. ``tags = None`` is an env without an
    adapter contract.

    An optional ``enumerate_variants()`` classmethod lists the factory's named environments as
    :class:`~rlmesh.Variant`, each with the ``params`` that tell it apart. Import heavy packages
    inside the methods, so that :func:`rlmesh.describe` works without a GPU.

    The outcome of an episode is read from the ``info`` of its last step: the first of
    ``is_success``, ``success`` and ``task_success`` that holds a bool, a number or an array of
    one. Without one it is unknown, never inferred from ``terminated``, and counts as a failure once any episode
    reported one.
    """

    tags: ClassVar[EnvTags | None] = None
    #: Declared parameters of ``make``.
    params: ClassVar[ParamSpec | None] = None
    #: The ``params`` that select the contract. Each needs ``choices``, at most 8 combinations in all.
    tag_params: ClassVar[tuple[str, ...]] = ()
    #: Reset options the env takes; ``"trial_index"`` is the only one (:func:`rlmesh.trial_index`).
    reset_options: ClassVar[tuple[str, ...]] = ()
    #: The two ``make`` params ``(height, width)`` that set the camera resolution.
    render_params: ClassVar[tuple[str, ...]] = ()
    #: ``True`` when the env has no horizon: a run without ``max_episode_steps`` is refused.
    requires_episode_cap: ClassVar[bool] = False
    #: Steps per second of the world the env simulates. Without it a run's clock takes ticks only, no
    #: times such as ``replan_every="100ms"``.
    tick_hz: ClassVar[float | None] = None
    #: How many upcoming actions, 1 to 1024, the env wants at once: a run hands each chunk to its
    #: ``plan(actions)`` and replans on a multiple of it.
    chunk: ClassVar[int | None] = None
    #: The workflow edition the env was written for; ``None`` is the oldest this build knows.
    edition: ClassVar[str | None] = None
    #: Another name for :attr:`edition`; setting both to different editions is an error.
    workflow_edition: ClassVar[str | None] = None
    _bridge: ClassVar[ValueBridge | None] = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        from ._editions import declared_on

        declared_on(cls)
        _check_tag_params(cls)
        _check_render_params(cls)
        _check_tick_hz(cls)
        _check_chunk(cls)
        user_make = cls.__dict__.get("make")
        if user_make is None or getattr(user_make, "_rlmesh_tag_stamped", False):
            return

        @functools.wraps(user_make)
        def make(self: EnvFactory, *args: Any, **make_kwargs: Any) -> EnvLike[Any, Any]:
            cls = type(self)
            branch = (
                _tag_binding(cls, user_make, self, args, make_kwargs)
                if cls.tag_params
                else None
            )
            env = user_make(self, *args, **make_kwargs)
            tags = cls.tags if branch is None else cls.tags_for(**branch)
            if tags is not None:
                from .adapters import tag

                # A vectorized make() has batched spaces, which per-lane tags do not fit.
                env = tag(env, tags, validate=False)
            fragment: dict[str, object] = {}
            if branch is not None:
                from .adapters.constants import ENV_BRANCH_METADATA_KEY

                fragment[ENV_BRANCH_METADATA_KEY] = branch
            if cls.reset_options:
                from ._rlmesh import ENV_RESET_OPTIONS_KEY

                fragment[ENV_RESET_OPTIONS_KEY] = list(cls.reset_options)
            if cls.render_params:
                from ._rlmesh import ENV_RENDER_PARAMS_KEY

                fragment[ENV_RENDER_PARAMS_KEY] = list(cls.render_params)
            if cls.requires_episode_cap:
                from ._rlmesh import ENV_REQUIRES_EPISODE_CAP_KEY

                fragment[ENV_REQUIRES_EPISODE_CAP_KEY] = True
            if cls.tick_hz is not None:
                from ._rlmesh import ENV_TICK_HZ_KEY

                fragment[ENV_TICK_HZ_KEY] = float(cls.tick_hz)
            if cls.chunk is not None:
                from ._rlmesh import ENV_CHUNK_KEY

                fragment[ENV_CHUNK_KEY] = int(cls.chunk)
            if fragment:
                _stamp_metadata(env, fragment)
            if cls._bridge is not None and getattr(env, "_bridge", None) is None:
                try:
                    env._bridge = cls._bridge  # type: ignore[attr-defined]
                except AttributeError:
                    pass
            return env

        make._rlmesh_tag_stamped = True  # type: ignore[attr-defined]
        cls.make = make  # type: ignore[method-assign]

    @classmethod
    def tags_for(cls, **params: Any) -> EnvTags | None:
        """The :class:`~rlmesh.adapters.EnvTags` for one value of each of ``tag_params``.

        Override it when they select different contracts. For ``make``'s own defaults it must return
        ``tags``.
        """
        return cls.tags

    def prepare(self) -> None:  # noqa: B027
        """Optional: setup before ``make()``, such as a download.

        It can run several times, also in several lane processes at once: skip what is already there.
        """

    @classmethod
    def describe(cls) -> dict[str, Any]:
        """This factory's metadata; see :func:`rlmesh.describe`."""
        from ._describe import describe

        return describe(cls, kind="env")

    @abstractmethod
    def make(self, **kwargs: Any) -> EnvLike[Any, Any]:
        """Return a plain env; the factory's ``tags`` are added to its ``metadata``."""
        raise NotImplementedError

    def close(self) -> None:  # noqa: B027
        """Optional: release resources."""

    @final
    def serve(
        self,
        address: str,
        *,
        num_envs: int = 1,
        vectorization_mode: str | None = None,
        framework: str | None = None,
        device: object | None = None,
        **make_kwargs: Any,
    ) -> None:
        """Serve this env at ``address`` (blocking).

        The named keywords are those of :func:`rlmesh.serve.serve_env`; every other goes to ``make``, so
        a ``make`` parameter of the same name cannot be given here.
        """
        from .serve import serve_env

        serve_env(
            self,
            address,
            num_envs=num_envs,
            vectorization_mode=vectorization_mode,
            framework=framework,
            device=device,
            **make_kwargs,
        )


def trial_index(
    options: Mapping[str, Any] | None, *, lane: int | None = None
) -> int | None:
    """The ``trial_index`` reset option, or ``None`` when absent.

    The ordinal of the episode a ``reset`` starts, so that an env can walk a fixed list of initial
    states in order. Only an env that declares ``"trial_index"`` in
    :attr:`EnvFactory.reset_options` gets it::

        def reset(self, *, seed=None, options=None):
            trial = rlmesh.trial_index(options)
            state = self.init_states[(trial or 0) % len(self.init_states)]

    A reset of several lanes carries one ordinal per lane.

    Args:
        options: The ``options`` that ``reset`` received, or ``None``.
        lane: The position among the lanes this reset covers, not the env index.

    Raises:
        ValueError: The option holds several lanes and ``lane`` is missing or outside them.
    """
    value = options.get("trial_index") if options is not None else None
    if value is None:
        return None
    values: Sequence[object]
    if isinstance(value, (list, tuple)):
        values = cast("Sequence[object]", value)
        if lane is None:
            raise ValueError(
                f"trial_index carries one ordinal per lane ({len(values)} lanes); "
                "pass lane= to read one, e.g. rlmesh.trial_index(options, lane=0)"
            )
    else:
        values = [value]
        lane = 0 if lane is None else lane
    if not 0 <= lane < len(values):
        raise ValueError(
            f"lane={lane} is outside the {len(values)} lane(s) trial_index covers"
        )
    return _as_ordinal(values[lane])


def _as_ordinal(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, float) and value.is_integer() and -(2**63) <= value < 2**63:
        return int(value)
    return None


def _stamp_metadata(env: object, fragment: Mapping[str, object]) -> None:
    existing = getattr(env, "metadata", None)
    merged: dict[str, object] = (
        dict(cast("Mapping[str, object]", existing))
        if isinstance(existing, Mapping)
        else {}
    )
    merged.update(fragment)
    env.metadata = merged  # type: ignore[attr-defined]


def _discriminant(cls: type[EnvFactory], name: str) -> Any:
    spec = cls.params
    for param in spec.params if spec is not None else ():
        if param.name == name:
            return param
    return None


def _tag_binding(
    cls: type[EnvFactory],
    user_make: Any,
    instance: EnvFactory,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    from .params import ParamError

    bound = inspect.signature(user_make).bind(instance, *args, **kwargs)
    bound.apply_defaults()
    binding: dict[str, Any] = {}
    for name in cls.tag_params:
        value = bound.arguments[name]
        choices = _discriminant(cls, name).choices
        if value not in choices:
            raise ParamError(
                f"{cls.__name__}.make() got {name}={value!r}, which is not one of "
                f"the contract discriminant's choices {list(choices)!r}"
            )
        binding[name] = value
    return binding


def _tag_branches(cls: type[EnvFactory]) -> list[dict[str, Any]]:
    signature = inspect.signature(cls.make).parameters
    choices = {name: tuple(_discriminant(cls, name).choices) for name in cls.tag_params}
    defaults = {name: signature[name].default for name in cls.tag_params}
    branches = [
        dict(zip(choices, values, strict=True))
        for values in itertools.product(*choices.values())
    ]
    branches.sort(key=lambda binding: binding != defaults)
    return branches


def _check_chunk(cls: type[EnvFactory]) -> None:
    chunk = cast("object", cls.chunk)
    if chunk is None:
        return
    if (
        isinstance(chunk, bool)
        or not isinstance(chunk, int)
        or not 1 <= chunk <= _MAX_CHUNK
    ):
        raise TypeError(
            f"{cls.__name__}.chunk must be a whole number of actions from 1 to "
            f"{_MAX_CHUNK}, got {chunk!r}"
        )


def _check_tick_hz(cls: type[EnvFactory]) -> None:
    rate = cast("object", cls.tick_hz)
    if rate is None:
        return
    if (
        isinstance(rate, bool)
        or not isinstance(rate, (int, float))
        or not math.isfinite(rate)
        or rate <= 0
    ):
        raise TypeError(
            f"{cls.__name__}.tick_hz must be a positive number of steps per second, "
            f"got {rate!r}"
        )


def _check_render_params(cls: type[EnvFactory]) -> None:
    dial = cast("tuple[object, ...]", cls.render_params)
    if not dial:
        return
    if (
        len(dial) != 2
        or len(set(dial)) != 2
        or not all(isinstance(n, str) and n for n in dial)
    ):
        raise TypeError(
            f"{cls.__name__}.render_params must name two distinct make params, "
            f"(height, width); got {dial!r}"
        )
    parameters = inspect.signature(cls.make).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return
    missing = [name for name in dial if name not in parameters]
    if missing:
        raise TypeError(
            f"{cls.__name__}.render_params names {missing}, which make() does not take"
        )


def render_binding(source: object, size: tuple[int, int] | None) -> dict[str, int]:
    dial = cast("tuple[str, ...]", getattr(source, "render_params", ()) or ())
    if size is None or len(dial) != 2:
        return {}
    return {dial[0]: int(size[0]), dial[1]: int(size[1])}


def _check_tag_params(cls: type[EnvFactory]) -> None:
    overrides_tags_for = cls.tags_for.__func__ is not EnvFactory.tags_for.__func__  # type: ignore[attr-defined]
    if not cls.tag_params:
        if overrides_tags_for:
            raise TypeError(
                f"{cls.__name__} overrides tags_for() but declares no tag_params, "
                "so nothing would ever call it; declare the discriminants "
                "(tag_params = ('action_type',)) or drop the override"
            )
        return

    signature = inspect.signature(cls.make).parameters
    for name in cls.tag_params:
        param = _discriminant(cls, name)
        if param is None:
            raise TypeError(
                f"{cls.__name__}.tag_params names {name!r}, which is not declared "
                "in params; a contract discriminant must be a declared Param"
            )
        if not param.choices:
            raise TypeError(
                f"{cls.__name__}.tag_params names {name!r}, whose Param declares "
                "no choices; a contract discriminant must be enumerable so the "
                "branch table is finite"
            )
        default = (
            signature[name].default if name in signature else inspect.Parameter.empty
        )
        if default is inspect.Parameter.empty or default not in param.choices:
            raise TypeError(
                f"{cls.__name__}.make() must give the contract discriminant "
                f"{name!r} a signature default drawn from its choices "
                f"{list(param.choices)!r}; the default branch is the contract a "
                "reader with no branch information sees"
            )

    branches = _tag_branches(cls)
    if len(branches) > _MAX_TAG_BRANCHES:
        raise TypeError(
            f"{cls.__name__}.tag_params declares {len(branches)} contract branches, "
            f"over the limit of {_MAX_TAG_BRANCHES}; discriminants are contract "
            "axes, not shape dials -- move the free knobs back to plain params"
        )

    from .adapters import EnvTags

    tags: list[Any] = [cls.tags_for(**binding) for binding in branches]
    for binding, branch_tags in zip(branches, tags, strict=True):
        if branch_tags is not None and not isinstance(branch_tags, EnvTags):
            raise TypeError(
                f"{cls.__name__}.tags_for({_kwargs_repr(binding)}) returned "
                f"{type(branch_tags).__name__}, not EnvTags or None"
            )
    if any(t is None for t in tags) and any(t is not None for t in tags):
        raise TypeError(
            f"{cls.__name__}.tags_for() returns EnvTags on some branches and None "
            "on others; a factory is adapted or generic, not both -- a "
            "branch-blind reader cannot tell which one it got"
        )
    if tags[0] != cls.tags:
        raise TypeError(
            f"{cls.__name__}.tags disagrees with tags_for({_kwargs_repr(branches[0])}), "
            "its default branch; they are the same contract read two ways, so set "
            "tags to what the default branch returns"
        )


def _kwargs_repr(binding: Mapping[str, Any]) -> str:
    return ", ".join(f"{name}={value!r}" for name, value in binding.items())
