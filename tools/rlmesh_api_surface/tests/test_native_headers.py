"""Rules `rlmesh.h` and `rlmesh.hpp` keep that no compiler checks."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import tomllib
from clang import cindex as ci
from rlmesh_api_surface import header_surface as hs
from rlmesh_api_surface.api_surface import REPO_ROOT
from rlmesh_api_surface.rust_defaults import (
    TYPES,
    fields,
    python_defaults,
    resolve,
)

API = tomllib.loads((REPO_ROOT / "registry.toml").read_text())["api"]
OUTPUT_ENUMS = {
    "RLMeshAutoresetMode",
    "RLMeshBoundsKind",
    "RLMeshErrorCode",
    "RLMeshModelErrorCode",
    "RLMeshSpaceKind",
    "RLMeshStatus",
    "RLMeshValueKind",
}
# In the order of the C numbers, from 1.
CPP_ERROR_BASES = {
    "RLMeshException": "RuntimeError",
    "ProtocolException": "RLMeshException",
    "EnvironmentException": "RLMeshException",
    "RecoverableEnvironmentException": "EnvironmentException",
    "ModelException": "RLMeshException",
    "ValueError": "std::invalid_argument",
    "AdapterResolutionError": "ValueError",
    "TypeError": "std::logic_error",
    "RuntimeError": "std::runtime_error",
    "OSError": "std::runtime_error",
    "ConnectionError": "OSError",
    "TimeoutError": "OSError",
    "CancelledError": "std::exception",
}
# Python and Rust only: neither C nor C++ has the option.
NOT_NATIVE = {
    "rlmesh:Model.bind.view",
    "rlmesh:Model.run.view",
    "rlmesh:Model.serve.batching",
    "rlmesh:Recorder.capture.binding",
    "rlmesh:Recorder.codec",
    "rlmesh:Recorder.ffmpeg",
}
# Left unset, these take Python's default in the library.
UNSET_IS_PYTHONS_DEFAULT = {
    "RLMeshRecorderCaptureOptions.video_info_keys",
    "CustomEncoding.name",
    "ImageTag.layout",
    "Text.container",
}


def config(language: str, header: str) -> hs.HeaderSurfaceConfig:
    api = API[language]
    return hs.HeaderSurfaceConfig(
        header,
        "c++" if language == "cpp" else "c",
        api["standard"],
        "Experimental",
        api.get("namespace"),
        "",
        None,
        tuple(str(REPO_ROOT / d) for d in api.get("include_dirs", ())),
    )


def parse(language: str, path: Path | None = None) -> list[ci.Cursor]:
    path = path or REPO_ROOT / API[language]["header"]
    unit = hs._parse(path, config(language, str(path)))
    return [
        cursor
        for cursor in unit.cursor.walk_preorder()
        if cursor.location.file and Path(cursor.location.file.name) == path
    ]


@pytest.fixture(scope="module")
def c_header() -> list[ci.Cursor]:
    return parse("c")


@pytest.fixture(scope="module")
def cpp_header() -> list[ci.Cursor]:
    return parse("cpp")


def members(cursor: ci.Cursor) -> list[ci.Cursor]:
    return [c for c in cursor.get_children() if c.kind.name == "FIELD_DECL"]


def definitions(cursors: list[ci.Cursor], *kinds: str) -> dict[str, ci.Cursor]:
    return {
        c.spelling: c for c in cursors if c.kind.name in kinds and c.is_definition()
    }


def macros(cursors: list[ci.Cursor]) -> dict[str, list[str]]:
    return {
        c.spelling: [t.spelling for t in c.get_tokens()][1:]
        for c in cursors
        if c.kind.name == "MACRO_DEFINITION"
    }


def macro_stem(name: str) -> str:
    words = r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])"
    return re.sub(words, "_", name.replace("RLMesh", "Rlmesh")).upper()


def initializers(tokens: list[str]) -> list[str]:
    """The top-level values of `{a, b, {c}}`."""
    values, depth = [""], 0
    for token in tokens[1:-1]:
        depth += (token in "({") - (token in ")}")
        if token == "," and depth == 0:
            values.append("")
        else:
            values[-1] += token
    return values


def options_faults(cursors: list[ci.Cursor]) -> list[str]:
    """A sized struct leads with its size and has the two macros a caller fills it from."""
    faults = []
    known = macros(cursors)
    for name, struct in definitions(cursors, "STRUCT_DECL").items():
        if not name.endswith("Options"):
            continue
        if [f.spelling for f in members(struct)][:1] != ["struct_size"]:
            faults.append(f"{name}: struct_size is not its first field")
        faults += [
            f"{name}: no {macro}"
            for suffix in ("INIT", "MIN_SIZE")
            if (macro := f"{macro_stem(name)}_{suffix}") not in known
        ]
    return faults


def enum_faults(cursors: list[ci.Cursor]) -> list[str]:
    """Zeroed memory is no valid choice of an enum a caller passes in."""
    return [
        f"{name}: 0 is {zero or 'nothing'}, not an _INVALID or _UNSET"
        for name, enum in definitions(cursors, "ENUM_DECL").items()
        if name.startswith("RLMesh") and name not in OUTPUT_ENUMS
        if len(zero := [c.spelling for c in enum.get_children() if c.enum_value == 0])
        != 1
        or not zero[0].endswith(("_INVALID", "_UNSET"))
    ]


def free_faults(cursors: list[ci.Cursor]) -> list[str]:
    """A free callback names its argument after what it frees."""
    faults = []
    for cursor in cursors:
        freed = cursor.spelling.removeprefix("out_").removeprefix("free_")
        if cursor.kind.name in ("FIELD_DECL", "PARM_DECL") and re.match(
            r"(out_)?free_", cursor.spelling
        ):
            named = [
                c.spelling for c in cursor.get_children() if c.kind.name == "PARM_DECL"
            ]
            if named != [freed]:
                faults.append(f"{cursor.spelling} takes {named}, not {freed}")
    return faults


def c_defaults(cursors: list[ci.Cursor]) -> dict[str, dict[str, str]]:
    known = macros(cursors)
    return {
        name.removeprefix("RLMesh"): dict(
            zip(
                [f.spelling for f in members(struct)],
                initializers(known[init]),
                strict=True,
            )
        )
        for name, struct in definitions(cursors, "STRUCT_DECL").items()
        if (init := macro_stem(name) + "_INIT") in known
    }


def cpp_defaults(cursors: list[ci.Cursor]) -> dict[str, dict[str, str]]:
    def value(field: ci.Cursor) -> str:
        tokens = [t.spelling for t in field.get_tokens()]
        return "".join(tokens[tokens.index(field.spelling) + 1 :]).removeprefix("=")

    return {
        name: {f.spelling: value(f) for f in members(struct)}
        for name, struct in definitions(cursors, "STRUCT_DECL").items()
        if struct.semantic_parent.spelling != "ext"
    }


EMPTY = re.compile(r"[{},]*((0|0\.0|NULL|nullptr|false|RLMESH_\w+_NONE)[{},]*)*")


def same(value: Any, native: str) -> bool:
    if not value:
        return EMPTY.fullmatch(native) is not None
    if value is True:
        return native == "true"
    if isinstance(value, (int, float)):
        return native == str(value)
    texts = [value] if isinstance(value, str) else list(value)
    if '"' in native:
        return re.findall(r'"([^"]*)"', native) == texts
    return [re.split(r"_|::", native)[-1].lower()] == texts


def default_faults(
    native: dict[str, dict[str, str]], prefix: str = ""
) -> tuple[list[str], set[str]]:
    """Native defaults that are not Python's, and Python's keywords with no native field."""
    faults, absent = [], set()
    for entry in TYPES:
        name = entry.path.rsplit("::", 1)[-1]
        if name not in native:
            continue
        found = fields(entry, lambda path: python_defaults(resolve(path)))
        for keyword, (label, value) in found.items():
            names = {keyword, keyword.removesuffix("_seconds")} & native[name].keys()
            if not names:
                absent.add(label)
                continue
            (field,) = names
            where = f"{prefix}{name}.{field}"
            flag = native[name].get("has_" + field, "true")
            text = "0" if flag == "false" else native[name][field]
            if EMPTY.fullmatch(text) and where in UNSET_IS_PYTHONS_DEFAULT:
                continue
            if not same(value, text):
                faults.append(f"{where} is {text}, Python's {label} is {value!r}")
    return faults, absent


def test_the_c_header_keeps_its_rules(c_header: list[ci.Cursor]) -> None:
    assert options_faults(c_header) == []
    assert enum_faults(c_header) == []
    assert free_faults(c_header) == []


def test_c_options_have_pythons_keywords_and_defaults(
    c_header: list[ci.Cursor],
) -> None:
    assert default_faults(c_defaults(c_header), "RLMesh") == ([], NOT_NATIVE)


def test_cpp_options_have_pythons_keywords_and_defaults(
    cpp_header: list[ci.Cursor],
) -> None:
    assert default_faults(cpp_defaults(cpp_header)) == ([], NOT_NATIVE)


def test_error_classes_have_their_numbers_and_pythons_bases(
    c_header: list[ci.Cursor], cpp_header: list[ci.Cursor]
) -> None:
    names = [macro_stem(name) for name in CPP_ERROR_BASES]
    names[-1] = "KEYBOARD_INTERRUPT"
    numbers = definitions(c_header, "ENUM_DECL")["RLMeshErrorClass"].get_children()
    assert [(c.spelling, c.enum_value) for c in numbers] == [
        (f"RLMESH_ERROR_CLASS_{name}", number)
        for number, name in enumerate(["INVALID", *names])
    ]
    classes = definitions(cpp_header, "CLASS_DECL")
    assert {
        name: base.type.spelling.removeprefix("rlmesh::")
        for name in CPP_ERROR_BASES
        for base in classes[name].get_children()
        if base.kind.name == "CXX_BASE_SPECIFIER"
    } == CPP_ERROR_BASES


BAD = """#include <stddef.h>
typedef enum RLMeshColor { RLMESH_COLOR_RED = 0 } RLMeshColor;
typedef struct RLMeshBoxOptions { int dtype; size_t struct_size; } RLMeshBoxOptions;
#define RLMESH_BOX_OPTIONS_INIT {RLMESH_DTYPE_INT8, 0}
void rlmesh_take(void* value, void (*free_value)(void* user_data));
"""


def test_a_broken_header_is_named(tmp_path: Path) -> None:
    path = tmp_path / "bad.h"
    path.write_text(BAD)
    cursors = parse("c", path)
    assert options_faults(cursors) == [
        "RLMeshBoxOptions: struct_size is not its first field",
        "RLMeshBoxOptions: no RLMESH_BOX_OPTIONS_MIN_SIZE",
    ]
    assert enum_faults(cursors) == [
        "RLMeshColor: 0 is ['RLMESH_COLOR_RED'], not an _INVALID or _UNSET"
    ]
    assert free_faults(cursors) == ["free_value takes ['user_data'], not value"]
    assert default_faults(c_defaults(cursors), "RLMesh") == (
        [
            "RLMeshBoxOptions.dtype is RLMESH_DTYPE_INT8, "
            "Python's rlmesh.spaces:Box.dtype is 'float32'"
        ],
        set(),
    )


def test_a_header_libclang_cannot_read_through_host_headers_parses_through_zig(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = []

    def parse_with(path: Path, config: Any, compiler: list[str]) -> str:
        calls.append(compiler)
        if compiler != hs.FALLBACK_DRIVERS["c++"]:
            raise hs._ParseError("system header error", in_system_headers=True)
        return "parsed"

    monkeypatch.setattr(hs, "_parse_with", parse_with)
    header = Path("include/rlmesh.hpp")
    assert hs._parse(header, config("cpp", str(header))) == "parsed"
    assert calls[-1] == hs.FALLBACK_DRIVERS["c++"]
    assert "parsed it against mise exec zig@0.13.0" in capsys.readouterr().err

    def own_error(path: Path, config: Any, compiler: list[str]) -> str:
        raise hs._ParseError("error in rlmesh.hpp", in_system_headers=False)

    monkeypatch.setattr(hs, "_parse_with", own_error)
    with pytest.raises(hs._ParseError, match=r"rlmesh\.hpp"):
        hs._parse(header, config("cpp", str(header)))
