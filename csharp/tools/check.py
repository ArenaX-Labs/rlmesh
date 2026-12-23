"""Compare the public API of both assemblies with the committed list."""

import argparse
import difflib
import os
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[2]
LIBRARY = ROOT / "csharp/src"
TOOL = ROOT / "csharp/tools/surface"
SNAPSHOT = ROOT / "csharp/surface/public-api.txt"


def dotnet(*args):
    """Run one dotnet command and return what it prints."""
    env = dict(os.environ, MSBUILDDISABLENODEREUSE="1")
    result = subprocess.run(["dotnet", *args], cwd=ROOT, env=env, capture_output=True)
    if result.returncode:
        raise SystemExit((result.stdout + result.stderr).decode())
    return result.stdout.decode()


def main():
    """Build, dump and compare."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update", action="store_true", help="write the list anew")
    args = parser.parse_args()
    for project in (LIBRARY / "RLMesh.csproj", TOOL / "rlmesh_csharp_surface.csproj"):
        build = "--disable-build-servers", "-p:UseSharedCompilation=false", "--nologo"
        dotnet("build", str(project), *build)
    old, new = (
        dotnet(
            str(TOOL / "bin/Debug/net10.0/rlmesh_csharp_surface.dll"),
            str(LIBRARY / f"bin/Debug/{target}/RLMesh.dll"),
        )
        for target in ("netstandard2.1", "net10.0")
    )
    if old != new:
        raise SystemExit("the two assemblies differ:\n" + diff(old, new))
    if args.update:
        SNAPSHOT.write_text(new)
    if SNAPSHOT.read_text() != new:
        raise SystemExit(
            "the public API changed; after review, run "
            "`python csharp/tools/run.py check --update`:\n"
            + diff(SNAPSHOT.read_text(), new)
        )
    types = sum(not line.startswith(" ") for line in new.splitlines())
    print(f"C# public API: {types} types, {len(new.splitlines()) - types} members")


def diff(old, new):
    """The lines that differ."""
    return "\n".join(difflib.unified_diff(old.splitlines(), new.splitlines(), n=0))


if __name__ == "__main__":
    main()
