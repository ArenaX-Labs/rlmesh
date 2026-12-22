"""Generate the Rust test that holds each options type's defaults to Python's.

TYPES names each Rust type and the Python callables it mirrors. Every keyword
with a default in a callable's live signature is a field of the type, or is in
the entry's `python_only`.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import importlib
import inspect
import json
import subprocess
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rlmesh_api_surface.api_surface import REPO_ROOT, registry

REGENERATE = "uv run python -m rlmesh_api_surface.rust_defaults"


@dataclass(frozen=True)
class RustType:
    path: str
    callables: tuple[str, ...]
    constructor: str = ""
    python_only: frozenset[str] = frozenset()
    json: frozenset[str] = frozenset()


def _type(
    path: str,
    *callables: str,
    constructor: str = "default()",
    python_only: Iterable[str] = (),
    json: Iterable[str] = (),
) -> RustType:
    return RustType(
        path, callables, constructor, frozenset(python_only), frozenset(json)
    )


BRIDGES = ("framework", "device")
TYPES = (
    # Rust's default for these four is the engine's own number, where Python writes None.
    _type(
        "serve_options::BatchOptions",
        "rlmesh:BatchOptions",
        python_only=(
            "max_batch_size",
            "batch_window_ms",
            "batch_byte_budget",
            "max_in_flight_batches",
        ),
    ),
    _type(
        "env::EnvFactoryServeOptions",
        "rlmesh:EnvFactory.serve",
        python_only=(*BRIDGES, "vectorization_mode"),
    ),
    _type("env::EnvServerOptions", "rlmesh:EnvServer", python_only=BRIDGES),
    _type("EpisodeResult", "rlmesh:EpisodeResult"),
    _type("ModelOptions", "rlmesh:Model", python_only=("source", "concurrency")),
    _type("BindOptions", "rlmesh:Model.bind"),
    _type("RunOptions", "rlmesh:Model.run", "rlmesh:run"),
    _type("ModelServeOptions", "rlmesh:Model.serve"),
    _type("recorder::RecorderOptions", "rlmesh:Recorder"),
    _type("recorder::RecorderAddOptions", "rlmesh:Recorder.add"),
    # `session` is a 0.1 keyword Python keeps to refuse it by name.
    _type(
        "recorder::RecorderCaptureOptions",
        "rlmesh:Recorder.capture",
        python_only=("session",),
    ),
    _type("recorder::RecorderExportOptions", "rlmesh:Recorder.export"),
    _type("recorder::RecorderToDictOptions", "rlmesh:Recorder.to_dict"),
    _type("env::RemoteEnvOptions", "rlmesh:RemoteEnv", "rlmesh:RemoteVectorEnv"),
    _type("RunResult", "rlmesh:RunResult"),
    _type("RunResultSaveOptions", "rlmesh:RunResult.save"),
    _type("serve_options::ServeOptions", "rlmesh:ServeOptions"),
    _type("View", "rlmesh:View"),
    _type("DescribeOptions", "rlmesh:describe"),
    _type("DescribeJsonOptions", "rlmesh:describe_json"),
    _type(
        "adapters::Action",
        "rlmesh.adapters:Action",
        constructor="new(Vec::<rlmesh::adapters::Actuator>::new())",
    ),
    _type("adapters::Actuator", "rlmesh.adapters:Actuator", json=("range",)),
    _type(
        "adapters::CustomEncoding",
        "rlmesh.adapters:CustomEncoding",
        constructor="new(rlmesh::adapters::RotationEncoding::QuatXyzw)",
    ),
    _type("adapters::Field", "rlmesh.adapters:Field", json=("range",)),
    _type(
        "adapters::ImageTag",
        "rlmesh.adapters:ImageTag",
        constructor='new("image/primary")',
        json=("layout",),
    ),
    _type(
        "adapters::StateTag",
        "rlmesh.adapters:StateTag",
        constructor='new("proprio/joint_pos")',
        json=("range",),
    ),
    _type(
        "adapters::Text",
        "rlmesh.adapters:Text",
        constructor='new("text/instruction")',
        json=("container",),
    ),
    _type(
        "adapters::ResolveOptions",
        "rlmesh.adapters:resolve",
        "rlmesh.adapters:resolve_from_contract",
    ),
    _type("adapters::TagOptions", "rlmesh.adapters:tag"),
    _type("recorder::EpisodeRecord", "rlmesh.recorder:EpisodeRecord"),
    _type("recorder::MediaRef", "rlmesh.recorder:MediaRef"),
    _type("recorder::WorkloadRecord", "rlmesh.recorder:WorkloadRecord"),
    # Rust takes these two as arguments of `Box::new`.
    _type("spaces::BoxOptions", "rlmesh.spaces:Box", python_only=("high", "shape")),
    _type("spaces::DiscreteOptions", "rlmesh.spaces:Discrete"),
    _type("adapters::Timing", "rlmesh.adapters:Timing"),
)


def resolve(name: str) -> Callable[..., Any]:
    module, _, path = name.partition(":")
    return functools.reduce(getattr, path.split("."), importlib.import_module(module))


def python_defaults(target: Callable[..., Any]) -> dict[str, Any]:
    """Each keyword's default, a dataclass field's `default_factory` called."""
    factories = (
        {
            field.name: field.default_factory
            for field in dataclasses.fields(target)
            if field.default_factory is not dataclasses.MISSING
        }
        if isinstance(target, type) and dataclasses.is_dataclass(target)
        else {}
    )
    return {
        name: factories[name]() if name in factories else parameter.default
        for name, parameter in inspect.signature(target).parameters.items()
        if parameter.default is not inspect.Parameter.empty
    }


def fields(
    entry: RustType, defaults: Callable[[str], dict[str, Any]]
) -> dict[str, tuple[str, Any]]:
    """Each Rust field's `callable.keyword` and default."""
    found: dict[str, tuple[str, Any]] = {}
    unused = set(entry.python_only)
    for name in entry.callables:
        for keyword, value in defaults(name).items():
            if keyword in entry.python_only:
                unused.discard(keyword)
                continue
            label, first = found.setdefault(keyword, (f"{name}.{keyword}", value))
            if type(first) is not type(value) or first != value:
                raise ValueError(f"{label} is {first!r}, but {name} has {value!r}")
    if unused:
        raise ValueError(
            f"{entry.path}: python_only names {', '.join(sorted(unused))}, "
            f"no keyword with a default of {' or '.join(entry.callables)}"
        )
    return found


def assertion(entry: RustType, keyword: str, label: str, value: Any) -> str:
    field = f"value.{keyword.removesuffix('_seconds')}"
    message = json.dumps(label)
    if keyword in entry.json:
        return (
            f"assert_eq!(serde_json::to_value({field}).expect({message}), "
            f"serde_json::json!({json.dumps(value)}), {message});"
        )
    if label == "rlmesh:View.hold":
        return f"assert_eq!({field}, rlmesh::ViewHold::from({json.dumps(value)}), {message});"
    if value is None:
        return f"assert!({field}.is_none(), {message});"
    if isinstance(value, bool):
        return f"assert!({'' if value else '!'}{field}, {message});"
    if isinstance(value, (int, float)):
        if keyword.endswith("_seconds"):
            field, value = f"{field}.as_secs_f64()", float(value)
        return f"assert_eq!({field}, {value!r}, {message});"
    if isinstance(value, str):
        return f"assert_eq!({field}.to_string(), {json.dumps(value)}, {message});"
    if isinstance(value, (list, tuple, dict)) and not value:
        return f"assert!({field}.is_empty(), {message});"
    if isinstance(value, (list, tuple)) and all(isinstance(v, str) for v in value):
        items = ", ".join(json.dumps(item) for item in value)
        return f"assert_eq!({field}, vec![{items}], {message});"
    raise ValueError(f"{label}: no Rust assertion for the default {value!r}")


def generate(
    types: Iterable[RustType] = TYPES,
    defaults: Callable[[str], dict[str, Any]] = lambda name: python_defaults(
        resolve(name)
    ),
) -> str:
    lines = [
        f"// Generated by `{REGENERATE}`; do not edit.",
        "#[test]",
        "fn defaults_match_python_literals() {",
    ]
    for entry in types:
        lines.append(f"let value = rlmesh::{entry.path}::{entry.constructor};")
        lines += [
            assertion(entry, keyword, label, value)
            for keyword, (label, value) in fields(entry, defaults).items()
        ]
    return subprocess.run(
        ["rustfmt", "--edition", "2024", "--emit", "stdout"],
        input="\n".join([*lines, "}", ""]),
        text=True,
        capture_output=True,
        check=True,
    ).stdout


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="fail on a stale file")
    args = parser.parse_args(argv)
    output: Path = registry.load(REPO_ROOT).path("api.rust.parity_defaults")
    source = generate()
    if not args.check:
        output.write_text(source, encoding="utf-8")
    elif output.read_text(encoding="utf-8") != source:
        print(
            f"{output.relative_to(REPO_ROOT)} is stale: a Python default or keyword "
            f"changed. Run `{REGENERATE}`, then change the Rust default to match"
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
