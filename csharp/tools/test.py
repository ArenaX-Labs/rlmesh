"""Run the C# and Unity suites."""

import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import registry  # noqa: E402

CSHARP = ROOT / "csharp"
C_INCLUDE, CPP_INCLUDE = registry.header_dirs(ROOT)
DOTNET_BUILD = [
    "dotnet",
    "build",
    "--disable-build-servers",
    "-p:UseSharedCompilation=false",
    "--nologo",
]
CC = ["zig", "cc"]


def run(args, *, env=None, expected=0, cwd=ROOT):
    """Run one checked command from the repository root."""
    print("$ " + " ".join(map(str, args)), flush=True)
    result = subprocess.run(args, cwd=cwd, env=env)
    if result.returncode != expected:
        raise SystemExit(result.returncode or 1)


def loader_tests(env):
    """A library that is missing or of another version is refused by name."""
    sources = {
        "missing": None,
        "generation": "uint32_t rlmesh_abi_version(void){return 777;}",
        "version": """uint32_t rlmesh_abi_version(void){return RLMESH_ABI_VERSION;}
RLMeshStatus rlmesh_build_info(RLMeshBuildInfo* out){out->version="other"; return RLMESH_OK;}""",
    }
    reasons = {
        "missing": "Unable to load shared library 'rlmesh_capi'",
        "generation": "library has ABI 777, and",
        "version": "library is version other, and",
    }
    for name, source in sources.items():
        folder = ROOT / "target/csharp-loader" / name
        folder.mkdir(parents=True, exist_ok=True)
        if source:
            (folder / "stub.c").write_text(f'#include "rlmesh.h"\n{source}\n')
            library = str(folder / "librlmesh_capi.so")
            stub = ["-shared", "-fPIC", "-I", str(C_INCLUDE), str(folder / "stub.c")]
            run([*CC, *stub, "-o", library], env=env)
        result = subprocess.run(
            [
                "dotnet",
                str(CSHARP / "tests/Harness/bin/Release/net10.0/Harness.dll"),
                "exit",
            ],
            env=dict(env, LD_LIBRARY_PATH=str(folder)),
            capture_output=True,
            text=True,
        )
        refused = result.returncode != 0 and reasons[name] in result.stderr
        if not refused or result.stdout != "closed\n":
            raise SystemExit(f"loader case {name}: {result.stdout}{result.stderr}")
        print(f"loader case {name}: refused by name")


def example_tests(env):
    """The programs the READMEs show are the ones that compile here."""
    unity = ROOT / "integrations/unity"
    for readme, program in (
        (CSHARP / "README.md", CSHARP / "examples/Cart/Program.cs"),
        (unity / "README.md", unity / "Tests~/DotNet/Core/ReachTarget.cs"),
    ):
        if program.read_text() not in readme.read_text():
            raise SystemExit(f"{readme} does not show {program} as it is")
    run([*DOTNET_BUILD, str(CSHARP / "examples/Cart/Cart.csproj")], env=env)


def native_gate(env, project, assembly):
    """The Gymnasium gate's rows over the project's env, driven from Python."""
    run([*DOTNET_BUILD, str(project)], env=env)
    program = project.parent / "bin/Debug/net10.0" / assembly
    run(
        [
            "uv",
            "run",
            "--no-sync",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "python/tests/conformance/native_gate.py",
        ],
        env=dict(env, RLMESH_NATIVE_GATE=f"dotnet {program}"),
    )


def main():
    """Run the task with the pinned repository tools."""
    scratch = pathlib.Path.home() / ".cache/rlmesh-csharp/tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        TMPDIR=str(scratch),
        RLMESH_RELEASE_BUILD="1",
        RLMESH_TEST_ROOT=str(ROOT),
        MSBUILDDISABLENODEREUSE="1",
        DOTNET_CLI_TELEMETRY_OPTOUT="1",
        DOTNET_NOLOGO="1",
    )
    env.pop("VIRTUAL_ENV", None)
    env["UV_PROJECT_ENVIRONMENT"] = str(ROOT / "target/csharp-python")
    env["CARGO_TARGET_DIR"] = str(ROOT / "target/csharp-native")
    run(
        [
            "uv",
            "sync",
            "--locked",
            "--no-editable",
            "--no-default-groups",
            "--group",
            "csharp",
            "--reinstall-package",
            "rlmesh",
        ],
        env=env,
    )
    run(["cargo", "build", "-p", "rlmesh-capi", "--release"], env=env)
    env["LD_LIBRARY_PATH"] = (
        str(ROOT / "target/csharp-native/release")
        + os.pathsep
        + env.get("LD_LIBRARY_PATH", "")
    )
    run([*DOTNET_BUILD, str(CSHARP / "src/RLMesh.csproj")], env=env)
    example_tests(env)
    project = CSHARP / "tests/RLMesh.Tests/RLMesh.Tests.csproj"
    for target in ("net10.0", "netstandard2.1"):
        # A folder for each target, so that neither run loads the other's assembly.
        output = ROOT / f"target/csharp-tests/{target}"
        run(
            [
                *DOTNET_BUILD,
                str(project),
                f"-p:FoundationTarget={target}",
                "-o",
                str(output),
            ],
            env=env,
        )
        run(
            [
                "dotnet",
                "vstest",
                str(output / "RLMesh.Tests.dll"),
                "--logger:console;verbosity=normal",
            ],
            env=env,
        )
    native_gate(env, CSHARP / "tests/Gate/Gate.csproj", "Gate.dll")
    run(["python", str(CSHARP / "tools/harness.py")], env=env)
    loader_tests(env)
    run(["python", str(CSHARP / "tools/benchmark.py")], env=env)
    unity = ROOT / "integrations/unity/Tests~/DotNet/Tests/Tests.csproj"
    run([*DOTNET_BUILD, str(unity)], env=env)
    run(
        [
            "dotnet",
            "vstest",
            str(unity.parent / "bin/Debug/net10.0/RLMesh.Unity.Tests.dll"),
        ],
        env=env,
    )
    native_gate(
        env,
        ROOT / "integrations/unity/Tests~/DotNet/Gate/Gate.csproj",
        "RLMesh.Unity.Gate.dll",
    )


if __name__ == "__main__":
    main()
