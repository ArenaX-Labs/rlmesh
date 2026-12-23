from __future__ import annotations

import importlib
import importlib.util
import itertools
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, cast

from rlmesh._authoring import _stamp_metadata  # pyright: ignore[reportPrivateUsage]
from rlmesh._entrypoint import resolve_entrypoint

from .gym_support import (
    call_hf_make_env,
    import_gym_modules,
    load_callable,
    make_gym_environment,
)
from .spec_resolution import (
    expect_num_envs,
    expect_str,
    expect_str_list,
    expect_vectorization_mode,
    mapping_to_kwargs,
    optional_any_mapping,
    optional_mapping,
    optional_str,
    select_mapping_item,
    select_task_item,
)

if TYPE_CHECKING:
    from rlmesh.numpy import NumpyValue
    from rlmesh.params import ParamSpec

_HF_ENV_MODULE_COUNTER = itertools.count()


def load_env_from_spec(spec: Mapping[str, object]) -> object:
    kind = expect_str(spec.get("kind"), "bootstrap spec.kind")
    if kind == "gym":
        return load_gym_env(spec)
    if kind == "hf":
        return load_hf_env(spec)
    if kind == "factory":
        return load_factory_env(spec)
    raise ValueError(f"unsupported bootstrap kind: {kind}")


def declared_edition(spec: Mapping[str, object]) -> str | None:
    if spec.get("kind") != "factory":
        return None
    entrypoint = expect_str(spec.get("entrypoint"), "bootstrap spec.entrypoint")
    factory = resolve_entrypoint(entrypoint, label="env entrypoint")
    from .._editions import edition_declared_by

    return edition_declared_by(factory)


def load_factory_env(spec: Mapping[str, object]) -> object:
    import_packages(expect_str_list(spec.get("imports"), "bootstrap imports"))
    entrypoint = expect_str(spec.get("entrypoint"), "bootstrap spec.entrypoint")
    kwargs = mapping_to_kwargs(spec.get("kwargs"), "bootstrap spec.kwargs")
    num_envs = expect_num_envs(spec.get("num_envs"), "bootstrap spec.num_envs")
    vectorization_mode = expect_vectorization_mode(
        spec.get("vectorization_mode"), "bootstrap spec.vectorization_mode"
    )
    factory = resolve_entrypoint(entrypoint, label="env entrypoint")
    return construct_authored_env(
        factory,
        num_envs=num_envs,
        vectorization_mode=vectorization_mode,
        **kwargs,
    )


def load_gym_env(spec: Mapping[str, object]) -> object:
    """Only an unknown id tries the next gym module; an env that fails to build raises as it is."""
    import_packages(expect_str_list(spec.get("imports"), "bootstrap imports"))

    env_id = expect_str(spec.get("env_id"), "bootstrap spec.env_id")
    kwargs = mapping_to_kwargs(spec.get("kwargs"), "bootstrap spec.kwargs")
    num_envs = expect_num_envs(spec.get("num_envs"), "bootstrap spec.num_envs")
    vectorization_mode = expect_vectorization_mode(
        spec.get("vectorization_mode"), "bootstrap spec.vectorization_mode"
    )

    errors: list[tuple[str, Exception]] = []
    for gym_module in import_gym_modules():
        try:
            return make_gym_environment(
                gym_module,
                env_id=env_id,
                kwargs=kwargs,
                num_envs=num_envs,
                vectorization_mode=vectorization_mode,
            )
        except Exception as exc:
            if is_env_lookup_error(exc):
                errors.append((gym_module.__name__, exc))
                continue
            raise

    if errors:
        names = ", ".join(name for name, _ in errors)
        first_error = errors[0][1]
        raise RuntimeError(
            f"failed to create gym environment {env_id!r} with {names}"
        ) from first_error

    raise ImportError("gymnasium or gym must be installed in the sandbox container")


def load_hf_env(spec: Mapping[str, object]) -> object:
    """Each ``env.py`` is imported under a new name, so two in one process stay apart."""
    import_packages(expect_str_list(spec.get("imports"), "bootstrap imports"))

    source_subdir = expect_str(
        spec.get("source_subdir"), "bootstrap spec.source_subdir"
    )
    source_root = Path("/opt/rlmesh") / source_subdir
    env_py = source_root / "env.py"
    if not env_py.exists():
        raise FileNotFoundError(f"missing env.py in {source_root}")

    source_root_str = str(source_root)
    if source_root_str not in sys.path:
        sys.path.insert(0, source_root_str)

    module = load_module_from_path(
        f"rlmesh_hf_env_{next(_HF_ENV_MODULE_COUNTER)}", env_py
    )
    make_env = load_callable(module, "make_env")

    kwargs = mapping_to_kwargs(spec.get("kwargs"), "bootstrap spec.kwargs")
    num_envs = expect_num_envs(spec.get("num_envs"), "bootstrap spec.num_envs")
    vectorization_mode = expect_vectorization_mode(
        spec.get("vectorization_mode"), "bootstrap spec.vectorization_mode"
    )

    envs = call_hf_make_env(
        make_env,
        kwargs,
        num_envs=num_envs,
        vectorization_mode=vectorization_mode,
    )
    suite = optional_str(spec.get("suite"), "bootstrap spec.suite")
    task = optional_str(spec.get("task"), "bootstrap spec.task")
    return normalize_hf_env(envs, suite=suite, task=task)


def import_packages(package_names: Sequence[str]) -> None:
    for module_name in package_names:
        try:
            _ = importlib.import_module(module_name)
        except ImportError as exc:
            msg = f"Unable to import package '{module_name}': {exc}."
            raise ImportError(msg) from exc


def is_env_lookup_error(exc: Exception) -> bool:
    return exc.__class__.__name__ in {
        "NameNotFound",
        "NamespaceNotFound",
        "UnregisteredEnv",
    }


def normalize_hf_env(envs: object, *, suite: str | None, task: str | None) -> object:
    if looks_like_env(envs):
        return envs

    env_mapping = optional_mapping(envs, "hf env mapping")
    if env_mapping is None:
        raise TypeError("env.py make_env(...) returned an unsupported value")

    suite_key, suite_value = select_mapping_item(env_mapping, suite, "suite")
    if looks_like_env(suite_value):
        if task is not None:
            raise ValueError(
                f"task {task!r} was specified, but suite {suite_key!r} "
                "resolved directly to an env"
            )
        return suite_value

    task_mapping = optional_any_mapping(
        suite_value, f"task mapping for suite {suite_key!r}"
    )
    if task_mapping is not None:
        task_key, task_value = select_task_item(task_mapping, task, suite_key)
        if looks_like_env(task_value):
            return task_value
        raise TypeError(
            f"selected task {task_key!r} in suite {suite_key!r} "
            "did not resolve to an env"
        )

    raise TypeError(
        f"selected suite {suite_key!r} did not resolve to an env or task mapping"
    )


def load_module_from_path(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to create module spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def looks_like_env(value: object) -> bool:
    return hasattr(value, "reset") and hasattr(value, "step")


def load_predict(entrypoint: str) -> Callable[[NumpyValue], NumpyValue]:
    value = resolve_entrypoint(entrypoint, label="model entrypoint")
    return cast(Callable[[Any], Any], value)


def looks_like_policy(value: object) -> bool:
    return callable(getattr(value, "predict", None))


def construct_authored_model(source: Any, /, **kwargs: object) -> Any:
    """Build a model or policy and load it once, with ``kwargs``.

    A policy that is no ``Model`` loads in its own ``__init__``, so its ``load()`` is not called again and
    ``kwargs`` are refused.
    """
    from rlmesh._models.base import ModelBase, suppress_autoload
    from rlmesh.params import ParamSpec
    from rlmesh.params._resolve import resolve

    if isinstance(source, type):
        with suppress_autoload():
            inst = source()
    else:
        inst = source

    if not isinstance(inst, ModelBase):
        if kwargs:
            raise TypeError(
                f"{type(inst).__name__} is not an rlmesh.Model subclass; construction "
                f"params ({', '.join(sorted(kwargs))}) require a Model subclass that "
                "applies them in load(**kwargs)"
            )
        return inst

    model = cast("ModelBase[Any, Any]", inst)
    spec = model.params if model.params is not None else ParamSpec(extra="passthrough")
    resolved = resolve(spec, model.load, kwargs)
    # The default load() takes the keywords and does nothing with them.
    load_attr = "load"
    if resolved and getattr(type(model), load_attr) is getattr(ModelBase, load_attr):
        raise TypeError(
            f"{type(model).__name__} received construction params "
            f"({', '.join(sorted(resolved))}) but does not override load(...) to "
            "apply them; implement load(**kwargs) to consume the binding"
        )
    model.load(**resolved)
    model._finish_load()  # pyright: ignore[reportPrivateUsage]
    return model


def construct_authored_env(
    source: Any,
    /,
    *,
    num_envs: int = 1,
    vectorization_mode: str | None = None,
    **kwargs: object,
) -> Any:
    """Build a factory's env: ``prepare()``, then ``make()`` with ``kwargs`` checked first.

    The arguments are published in the env's metadata. ``num_envs`` above 1 returns a list of envs, or
    one gym vector env with a ``vectorization_mode``.
    """
    from rlmesh.params._resolve import resolve, to_metadata

    inst = source() if isinstance(source, type) else source
    prepare = getattr(inst, "prepare", None)
    if callable(prepare):
        prepare()

    spec = cast("ParamSpec | None", getattr(inst, "params", None))
    resolved = resolve(spec, inst.make, kwargs)
    if num_envs > 1 and vectorization_mode is not None:
        from .gym_support import vectorize

        make = inst.make
        env = vectorize(lambda: make(**resolved), num_envs, vectorization_mode)
        if spec is not None:
            _stamp_metadata(env, to_metadata(spec, inst.make, resolved))
        return env
    envs = [inst.make(**resolved) for _ in range(max(num_envs, 1))]
    if spec is not None:
        for env in envs:
            _stamp_metadata(env, to_metadata(spec, inst.make, resolved))
    return envs[0] if num_envs <= 1 else envs
