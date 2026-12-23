"""The env step benchmark: `mise run bench`.

usage: env_step.py [--runs N] [--steps N] [--warmup N] [--workload NAME]... [--python PATH]
                   [--profile NAME [--layer rust|python]]

Each workload runs as two pinned processes three ways: a raw TCP round trip of the same bytes
(the floor), the Rust example `[bench.env-step].example`, and the Python program
`[bench.env-step].python`. Every timing run holds `[bench.env-step].lock` exclusively, so it
never overlaps a build that takes the lock shared. The table gives the median of the runs; a
full run over every workload rewrites `[bench.env-step].results`. --profile records one workload
under `perf record -g` instead and prints where each side spent its time.
RLMESH_PAIR_PROTECTION=encrypted measures encrypted payloads.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import registry

ROOT = registry.ROOT
CONFIG = registry.load().manifest["bench"]["env-step"]
OUT = ROOT / "target" / "bench"
# What a server on loopback protects its payloads with by default.
PROTECTION = os.environ.setdefault("RLMESH_PAIR_PROTECTION", "integrity")
PYTHON_PHASES = {
    "server.step.decode_action": "decode",
    "server.step.python_call": "call",
    "server.step.encode_obs": "encode",
    "server.step.total": "server",
    "client.step.rpc": "rpc",
    "client.step.total": "client",
}


def cpus() -> tuple[str, str]:
    server, client = CONFIG["server_cpus"], CONFIG["client_cpus"]
    last = max(
        int(part) for spec in (server, client) for part in re.split("[-,]", spec)
    )
    count = os.cpu_count() or 1
    if last < count:
        return server, client
    half = count // 2
    return f"0-{max(half - 1, 0)}", f"{half}-{count - 1}"


SERVER_CPUS, CLIENT_CPUS = cpus()


def pinned(command: list[str], cores: str) -> list[str]:
    return ["taskset", "-c", cores, *command] if shutil.which("taskset") else command


@contextlib.contextmanager
def locked() -> Iterator[None]:
    with open(CONFIG["lock"], "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def build(python: str) -> tuple[Path, Path]:
    """The release example and the allocation counter, built under the shared lock."""
    example = CONFIG["example"]
    with open(CONFIG["lock"], "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        command = [
            "cargo",
            "build",
            "--release",
            "-p",
            example["package"],
            "--example",
            example["name"],
        ]
        subprocess.run(command, cwd=ROOT, check=True)
    OUT.mkdir(parents=True, exist_ok=True)
    counter = OUT / "count_allocations.so"
    source = ROOT / CONFIG["counter"]
    subprocess.run(
        ["cc", "-O2", "-shared", "-fPIC", "-o", str(counter), str(source)], check=True
    )
    subprocess.run([python, "-c", "import rlmesh"], check=True)
    return ROOT / "target" / "release" / "examples" / example["name"], counter


@contextlib.contextmanager
def served(
    command: list[str], env: dict[str, str] | None = None, log: Path | None = None
) -> Iterator[str]:
    errors = open(log, "w") if log else subprocess.DEVNULL
    server = subprocess.Popen(
        pinned(command, SERVER_CPUS),
        cwd=ROOT,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=errors,
        text=True,
    )
    assert server.stdin is not None and server.stdout is not None
    try:
        address = server.stdout.readline().strip()
        if not address:
            raise RuntimeError(f"{' '.join(command)} did not start")
        yield address
    finally:
        server.stdin.close()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
        if log:
            errors.close()  # type: ignore[union-attr]


def run(
    command: list[str], env: dict[str, str] | None = None, stderr: Any = None
) -> dict[str, Any]:
    out = subprocess.run(
        pinned(command, CLIENT_CPUS),
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=stderr,
        text=True,
        timeout=600,
        check=True,
    )
    return json.loads(out.stdout.strip().splitlines()[-1])


def phase_log(path: Path) -> dict[str, float]:
    """Average ms per phase from an RLMESH_PROFILE_PHASES summary log."""
    out: dict[str, float] = {}
    for line in path.read_text().splitlines():
        line = re.sub(r"\x1b\[[0-9;]*m", "", line)
        phase = re.search(r'phase="?([\w.]+)"?', line)
        avg = re.search(r"avg_ms=([\d.e-]+)", line)
        if (
            "profiling summary" in line
            and phase
            and avg
            and phase.group(1) in PYTHON_PHASES
        ):
            out[PYTHON_PHASES[phase.group(1)]] = float(avg.group(1))
    return out


def measure(
    name: str,
    payload: int,
    binary: Path,
    counter: Path,
    python: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    window = ["--warmup", str(args.warmup), "--steps", str(args.steps)]
    row: dict[str, Any] = {
        "workload": name,
        "payload": payload,
        "load": os.getloadavg()[0],
    }
    with served([str(binary), "floor-serve", str(payload)]) as address:
        row["floor"] = run([str(binary), "floor-drive", address, str(payload), *window])
    with served([str(binary), "serve", name, *window]) as address:
        row["rust"] = run([str(binary), "drive", name, address, *window])
        row["rust_phases"] = run([str(binary), "phases", name, address, *window])
    program = [python, str(ROOT / CONFIG["python"])]
    timed = {**os.environ, "RLMESH_PROFILE_PHASES": "1", "RUST_LOG": "info"}
    with tempfile.TemporaryDirectory() as logs:
        server_log, client_log = Path(logs) / "server", Path(logs) / "client"
        with (
            served([*program, "serve", name, *window], timed, server_log) as address,
            open(client_log, "w") as err,
        ):
            row["python"] = run([*program, "drive", name, address, *window], timed, err)
        row["python_phases"] = {**phase_log(server_log), **phase_log(client_log)}
    # Counted apart: the preloaded counter and the system malloc would slow the timed run.
    counted = {**os.environ, "LD_PRELOAD": str(counter), "PYTHONMALLOC": "malloc"}
    with served([*program, "serve", name, *window], counted) as address:
        allocations = run([*program, "drive", name, address, *window], counted)
    row["python"].update(
        {k: v for k, v in allocations.items() if k.endswith(("_bytes", "_blocks"))}
    )
    row["load"] = max(row["load"], os.getloadavg()[0])
    return row


def median_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Each number is the median over the runs."""

    def merge(values: list[Any]) -> Any:
        if isinstance(values[0], dict):
            return {k: merge([v[k] for v in values if k in v]) for k in values[0]}
        if isinstance(values[0], (int, float)) and not isinstance(values[0], bool):
            return statistics.median(values)
        return values[0]

    return merge(rows)


def ms(ns: float) -> str:
    return f"{ns / 1e6:.3f}"


def allocated(side: dict[str, Any], payload: int) -> str:
    server, client = side["server_bytes"], side["client_bytes"]
    if payload >= 65536:
        return f"{server / payload:.2f} / {client / payload:.2f}"
    return f"{server / 1024:.0f} / {client / 1024:.0f} KiB"


COLUMNS = [
    "Workload",
    "Payload B",
    "Floor ms",
    "Rust ms",
    "Rust p99 ms",
    "Rust / floor",
    "Python ms",
    "Python p99 ms",
    "Python / floor",
    "Python/Rust",
    "Rust alloc srv / cli",
    "Python alloc srv / cli",
    "Rust CPU srv / cli ms",
    "Python CPU srv / cli ms",
    "Rust split dec / user / enc / unattributed ms",
    "Python split dec / call / enc / conv / unattributed ms",
]


def cells(row: dict[str, Any]) -> list[str]:
    floor, rust, py = (
        row["floor"]["p50_ns"],
        row["rust"]["p50_ns"],
        row["python"]["p50_ns"],
    )
    rp, pp = row["rust_phases"], row["python_phases"]
    payload = row["payload"]

    def part(*keys: str) -> str:
        if not set(keys) <= pp.keys():
            return "-"
        values = [pp[k] for k in keys]
        return f"{values[0] - sum(values[1:]):.3f}"

    python_split = " / ".join(
        [
            part("decode"),
            part("call"),
            part("encode"),
            part("client", "rpc"),
            part("rpc", "server"),
        ]
    )
    return [
        row["workload"],
        f"{payload:,}",
        ms(floor),
        ms(rust),
        ms(row["rust"]["p99_ns"]),
        f"{rust / floor:.1f}",
        ms(py),
        ms(row["python"]["p99_ns"]),
        f"{py / floor:.1f}",
        f"{py / rust:.2f}",
        allocated(row["rust"], payload),
        allocated(row["python"], payload),
        f"{ms(row['rust']['server_cpu_ns'])} / {ms(row['rust']['client_cpu_ns'])}",
        f"{ms(row['python']['server_cpu_ns'])} / {ms(row['python']['client_cpu_ns'])}",
        " / ".join(
            ms(rp[k]) for k in ("decode_ns", "user_ns", "encode_ns", "unattributed_ns")
        ),
        python_split,
    ]


def markdown(rows: list[list[str]]) -> str:
    """A table padded the way the repo's Markdown formatter writes one."""
    widths = [max(len(r[i]) for r in [COLUMNS, *rows]) for i in range(len(COLUMNS))]

    def line(cells: list[str]) -> str:
        return (
            "| "
            + " | ".join(c.ljust(w) for c, w in zip(cells, widths, strict=True))
            + " |"
        )

    return "\n".join(
        [line(COLUMNS), line(["-" * w for w in widths]), *(line(r) for r in rows)]
    )


def machine(
    python: str, args: argparse.Namespace, loads: tuple[float, float]
) -> list[str]:
    commit = subprocess.run(
        ["git", "rev-parse", "--short=10", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    model = next(
        (
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        platform.processor(),
    )
    governor = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    version = subprocess.run(
        [
            python,
            "-c",
            "import rlmesh, sys; b = rlmesh.build_info(); print(rlmesh.__version__, sys.version.split()[0], b.protocol_generation, b.session_wire_revision, b.git)",
        ],
        capture_output=True,
        text=True,
    ).stdout.split()
    return [
        f"- Commit `{commit}`{' with uncommitted changes' if dirty else ''}; rlmesh {version[0]} on Python {version[1]}, its extension built from `{version[4]}`; {platform.system()} {platform.release()}.",
        f"- Over the pair channel, payloads at the `{PROTECTION}` level. Protocol `{version[2]}`, session wire revision {version[3]}.",
        f"- {model}, governor `{governor.read_text().strip() if governor.exists() else 'unknown'}`; server on CPUs {SERVER_CPUS}, client on {CLIENT_CPUS}"
        f"{'' if shutil.which('taskset') else ' (not pinned: taskset is missing)'}.",
        f"- Recorded {time.strftime('%Y-%m-%d')}. Median of {args.runs} run{'s' if args.runs != 1 else ''} of {args.steps} steps after {args.warmup} warm-up steps; 1-minute load {loads[0]:.2f} at the start, at most {loads[1]:.2f} during a run.",
    ]


RESULTS_HEAD = """# Env step benchmark

Written by `mise run bench` (`tools/bench/env_step.py`); refresh it by hand before each pre-release, on a quiet machine, and compare the diff. `python/bench/README.md` has the method and how to read each column.

"""


def profile(
    name: str,
    layer: str,
    binary: Path,
    counter: Path,
    python: str,
    args: argparse.Namespace,
) -> None:
    perf = shutil.which("perf")
    if not perf:
        sys.exit("--profile needs `perf` (linux-tools), which is not installed")
    restrict = Path("/proc/sys/kernel/kptr_restrict")
    if restrict.exists() and restrict.read_text().strip() != "0":
        print(
            "kernel symbols are hidden (kernel.kptr_restrict is not 0): kernel frames, the socket code among them, show as raw addresses"
        )
    if layer == "python":
        print(
            "Python frames show as the interpreter's own C frames (no perf trampoline before Python 3.12)"
        )
    window = ["--warmup", str(args.warmup), "--steps", str(args.steps)]
    if layer == "rust":
        serve, drive = (
            [str(binary), "serve", name, *window],
            [str(binary), "drive", name],
        )
        env = None
    else:
        program = [python, str(ROOT / CONFIG["python"])]
        serve, drive = [*program, "serve", name, *window], [*program, "drive", name]
        env = {**os.environ, "LD_PRELOAD": str(counter), "PYTHONMALLOC": "malloc"}
    data = {
        side: OUT / f"perf-{layer}-{name}-{side}.data" for side in ("server", "client")
    }
    # One side at a time: two recordings at once overrun the per-user perf buffer limit.
    for side, path in data.items():
        recorded = [perf, "record", "-g", "-q", "-o", str(path), "--"]
        server = [*recorded, *serve] if side == "server" else serve
        client = [*recorded, *drive] if side == "client" else drive
        with locked(), served(server, env) as address:
            run([*client, address, *window], env)
    for side, path in data.items():
        report = subprocess.run(
            [
                perf,
                "report",
                "--stdio",
                "--no-children",
                "--sort",
                "dso,symbol",
                "--percent-limit",
                "1",
                "-g",
                "none",
                "-i",
                str(path),
            ],
            capture_output=True,
            text=True,
        ).stdout
        print(f"\n{layer} {side} ({path.relative_to(ROOT)}):")
        lines = (
            re.sub(r"(\s+-)+\s*$", "", line).rstrip() for line in report.splitlines()
        )
        print("\n".join(line for line in lines if line and not line.startswith("#")))


QUIET_LOAD = 2.0
SETTLE_SECONDS = 180


def preflight(python: str, force: bool) -> tuple[float, list[str]]:
    """Refuse, unless forced, to time a stale extension or a busy machine; the load is the
    1-minute average, given up to SETTLE_SECONDS to fall after the build."""
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    built = subprocess.run(
        [python, "-c", "import rlmesh; print(rlmesh.build_info().git or '')"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    problems = []
    if not built or not head.startswith(built):
        problems.append(
            f"the extension was built from {built or 'an unknown commit'}, not the checkout's {head[:12]}; "
            "run `mise run setup:python`"
        )
    deadline = time.monotonic() + (SETTLE_SECONDS if force or not problems else 0)
    while os.getloadavg()[0] > QUIET_LOAD and time.monotonic() < deadline:
        time.sleep(5)
    load = os.getloadavg()[0]
    if load > QUIET_LOAD:
        problems.append(f"the 1-minute load is {load:.2f}, above {QUIET_LOAD}")
    for problem in problems:
        print(f"{'warning' if force else 'refusing'}: {problem}", file=sys.stderr)
    if problems and not force:
        sys.exit("pass --force to time anyway")
    return load, problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument(
        "--workload",
        action="append",
        help="only this workload (repeatable); the results file is not written",
    )
    parser.add_argument(
        "--python",
        default=str(ROOT / ".venv" / "bin" / "python"),
        help="the interpreter whose rlmesh to measure",
    )
    parser.add_argument(
        "--profile",
        metavar="WORKLOAD",
        help="record WORKLOAD under perf instead of timing",
    )
    parser.add_argument("--layer", choices=["rust", "python"], default="rust")
    parser.add_argument(
        "--force",
        action="store_true",
        help=f"time even on a busy machine (1-minute load above {QUIET_LOAD}) or against an extension built from another commit",
    )
    args = parser.parse_args()
    if not sys.platform.startswith("linux"):
        sys.exit(
            "the benchmark pins processes and preloads its allocation counter, which needs Linux"
        )
    binary, counter = build(args.python)
    if args.profile:
        profile(args.profile, args.layer, binary, counter, args.python, args)
        return 0
    listed = subprocess.run(
        [str(binary), "list"], capture_output=True, text=True, check=True
    ).stdout
    payloads = {
        name: int(size) for name, size in (line.split() for line in listed.splitlines())
    }
    names = args.workload or list(payloads)
    unknown = sorted(set(names) - payloads.keys())
    if unknown:
        sys.exit(
            f"no workload named {', '.join(unknown)}; there are {', '.join(payloads)}"
        )
    start, forced = preflight(args.python, args.force)
    runs: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
    raw = OUT / "env-step.jsonl"
    with open(raw, "w") as log:
        for index in range(args.runs):
            for name in names:
                with locked():
                    row = measure(
                        name, payloads[name], binary, counter, args.python, args
                    )
                log.write(json.dumps({"run": index, **row}) + "\n")
                runs[name].append(row)
                print(
                    f"run {index + 1}/{args.runs} {name}: rust {ms(row['rust']['p50_ns'])} ms, python {ms(row['python']['p50_ns'])} ms, load {row['load']:.2f}",
                    flush=True,
                )
            time.sleep(0.2)
    rows = [median_rows(runs[name]) for name in names]
    peak = max(row["load"] for rs in runs.values() for row in rs)
    header = machine(args.python, args, (start, peak))
    header += [f"- Timed with --force although {problem}." for problem in forced]
    table = markdown([cells(row) for row in rows])
    print("\n" + "\n".join(header) + "\n\n" + table)
    print(f"\nevery run: {raw.relative_to(ROOT)}")
    if args.workload:
        print("a subset of workloads: the results file is not written")
        return 0
    results = ROOT / CONFIG["results"]
    results.parent.mkdir(parents=True, exist_ok=True)
    results.write_text(RESULTS_HEAD + "\n".join(header) + "\n\n" + table + "\n")
    print(f"wrote {results.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
