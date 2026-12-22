"""Run the lifetime checks of tests/Harness, on the .NET runtime or published with NativeAOT."""

import argparse
import os
import shutil
import signal
import subprocess
import threading

from test import CSHARP, DOTNET_BUILD, ROOT, run

PROJECT = CSHARP / "tests/Harness/Harness.csproj"


def ends(command, how, env):
    """A process that ends with a running server closes the environment first."""
    with subprocess.Popen(
        [*command, "exit" if how is None else "wait"],
        env=env,
        stdout=subprocess.PIPE,
        text=True,
        # A shell may start this task with SIGINT ignored, which the child would inherit.
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL),
    ) as server:
        deadline = threading.Timer(60, server.kill)
        deadline.start()
        for step in (1, 2, 3):
            assert server.stdout.readline() == f"step {step}\n", "a client drives it"
        if how is not None:
            server.send_signal(how)
        output, _ = server.communicate()
        deadline.cancel()
    assert output.split() == ["closed"], (how, output)
    assert server.returncode == 0, server.returncode
    print(f"passed a process ended by {how.name if how else 'returning'}", flush=True)


def check(command, env):
    """Every check of the harness, then each way a process ends."""
    run(command, env=env)
    for how in (None, signal.SIGINT, signal.SIGTERM):
        ends(command, how, env)


def main():
    """Build the harness and check it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aot", action="store_true")
    args = parser.parse_args()
    env = dict(os.environ, MSBUILDDISABLENODEREUSE="1")
    native = ROOT / "target/csharp-native/release"
    env["LD_LIBRARY_PATH"] = str(native) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    if not args.aot:
        # Optimised code drops references as early as it may.
        run([*DOTNET_BUILD, "-c", "Release", str(PROJECT)], env=env)
        dll = PROJECT.parent / "bin/Release/net10.0/Harness.dll"
        check(["dotnet", str(dll)], env)
        return
    output = ROOT / "target/csharp-aot"
    run(
        [
            *("dotnet", "publish", str(PROJECT), "-c", "Release", "-r", "linux-x64"),
            *("-p:PublishAot=true", "-p:TargetFrameworks=net10.0"),
            *("--framework", "net10.0"),
            *("-p:UseSharedCompilation=false", "--disable-build-servers"),
            *("-o", str(output)),
        ],
        env=env,
    )
    shutil.copy(native / "librlmesh_capi.so", output)
    check([str(output / "Harness")], env)


if __name__ == "__main__":
    main()
