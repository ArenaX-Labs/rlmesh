"""Generate the internal ABI layer, or compare it without changing the checkout."""

import argparse
import os
import pathlib
import re
import subprocess
import tempfile

from test import C_INCLUDE, CSHARP, ROOT

OUTPUT = CSHARP / "src/Interop/Native.g.cs"
HEADER = C_INCLUDE / "rlmesh.h"


def included() -> list[str]:
    """What C# calls, and every struct and enum those declarations name."""
    header = re.sub(r"/\*.*?\*/", "", HEADER.read_text(), flags=re.DOTALL)
    declarations = {}
    for pattern in (
        r"RLMESH_API[^;]*?\b(rlmesh_\w+)\s*\([^;]*\);",
        r"typedef (?:struct|enum|union) (\w+) \{(?:[^{}]|\{[^{}]*\})*\} \1;",
        r"typedef struct (\w+) \1;",
    ):
        for match in re.finditer(pattern, header):
            declarations.setdefault(match[1], match[0])
    sources = [
        path.read_text()
        for folder in (CSHARP, ROOT / "integrations/unity")
        for path in folder.rglob("*.cs")
        if path != OUTPUT and "obj" not in path.parts
    ]
    text = "\n".join(sources)
    called = set(re.findall(r"\bNative\.(rlmesh_\w+)", text))
    if missing := called - declarations.keys():
        raise SystemExit(f"rlmesh.h does not declare {', '.join(sorted(missing))}")
    named = set(re.findall(r"\b(?:rlmesh_|RLMesh)\w+", text))
    wanted = named & declarations.keys()
    found: set[str] = set()
    while wanted:
        found |= wanted
        text = "\n".join(declarations[name] for name in wanted)
        named = set(re.findall(r"\bRLMesh\w+", text))
        wanted = (named & declarations.keys()) - found
    return sorted(found)


def main():
    """Run the task with the pinned repository tools."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    zig = subprocess.check_output(
        ["mise", "where", "zig"], cwd=CSHARP, text=True
    ).strip()
    subprocess.run(["dotnet", "tool", "restore"], cwd=CSHARP, check=True)
    scratch = ROOT / "target/csharp-interop"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as directory:
        generated = pathlib.Path(directory) / "Native.g.cs"
        result = subprocess.run(
            [
                "dotnet",
                "tool",
                "run",
                "ClangSharpPInvokeGenerator",
                "--",
                "-f",
                str(HEADER),
                "--include",
                *included(),
                "-o",
                str(generated),
                "-x",
                "c",
                "-std",
                "c11",
                "-n",
                "RLMesh.Interop",
                "-m",
                "Native",
                "-l",
                "rlmesh_capi",
                "-c",
                "codegen=compatible",
                "--generate",
                "fnptr-codegen=false",
                "--generate",
                "funcs-with-body=false",
                "--generate",
                "helper-types",
                "--with-access-specifier",
                "*=Internal",
                "--no-resource-directory-detection",
                "-I",
                str(pathlib.Path(zig) / "lib/include"),
            ],
            cwd=CSHARP,
            capture_output=True,
            text=True,
        )
        # 21.1.8.4 returns the diagnostic count (truncated to 8 bits on POSIX); accept only this exact known diagnostic.
        warnings = [line for line in result.stdout.splitlines() if "Warning (" in line]
        if result.returncode and not (
            result.returncode
            == (len(warnings) if os.name == "nt" else len(warnings) % 256)
            and warnings
            and all("Unsupported attribute: 'Visibility'." in line for line in warnings)
            and "Error (" not in result.stdout
            and not result.stderr.strip()
            and generated.exists()
        ):
            raise SystemExit(
                f"ClangSharp exited {result.returncode}; output exists: {generated.exists()}\n"
                + result.stdout
                + "\nstderr:\n"
                + result.stderr
            )
        if warnings:
            print(
                f"ClangSharp: {len(warnings)} export-visibility warnings (ABI unaffected)"
            )
        content = generated.read_bytes()
        if args.check:
            if not OUTPUT.exists() or OUTPUT.read_bytes() != content:
                raise SystemExit("C# interop is stale; run mise run generate:csharp")
        else:
            OUTPUT.write_bytes(content)


if __name__ == "__main__":
    main()
