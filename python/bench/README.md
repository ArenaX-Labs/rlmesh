# Env step benchmark

This folder holds the Python side of the env step benchmark. Use it to see what one environment step costs between two processes and where the time goes. Use it to catch a slowdown before a release.

```sh
mise run bench                                       # every workload, 3 runs, rewrites docs/bench/env-step.md
mise run bench -- --workload image_640x480 --runs 1  # one workload, prints only
mise run bench -- --profile image_640x480 --layer python
RLMESH_PAIR_PROTECTION=encrypted mise run bench -- --workload image_640x480   # encrypted payloads
```

## What it measures

Each workload is an environment that returns the same preallocated observation every step, so a step measures transfer only. A step goes over the pair channel, as between any served environment and its driver, and its payloads are integrity-protected, the default on loopback. The server and the client run as two processes pinned to separate CPUs. Each workload runs three ways:

| Layer  | Server                                                  | Client                                         |
| ------ | ------------------------------------------------------- | ---------------------------------------------- |
| Floor  | A raw TCP socket that answers one byte with the payload | Sends one byte and reads the payload           |
| Rust   | `crates/rlmesh/examples/env_step`, an `EnvServer`       | `RemoteEnv`, or `RemoteVectorEnv`              |
| Python | `env_step.py`, an `rlmesh.EnvServer`                    | `rlmesh.numpy.RemoteEnv`, or `RemoteVectorEnv` |

| Workload                      | Observation                                       | Action                                  |
| ----------------------------- | ------------------------------------------------- | --------------------------------------- |
| `small`                       | `Box(-inf, inf, (4,), float32)`                   | `Discrete(2)`                           |
| `image_WxH`, 8x8 to 1920x1080 | `Box(0, 255, (H, W, 3), uint8)`                   | `Discrete(2)`                           |
| `cameras_2x256x256`           | A `Dict` of 2 cameras, each `(256, 256, 3) uint8` | `Box(-1, 1, (7,), float32)`             |
| `cameras_4x512x480`           | A `Dict` of 4 cameras, each `(480, 512, 3) uint8` | `Box(-1, 1, (7,), float32)`             |
| `vector_16x64`                | 16 lanes of `Box(-inf, inf, (64,), float32)`      | 16 lanes of `Box(-1, 1, (7,), float32)` |

A timing run holds the lock named in `[bench.env-step]` of `registry.toml` exclusively. A build that takes the same lock shared never overlaps it. Times are never checked. Run the benchmark on a quiet machine, and treat a single run as a direction.

## Reading the table

| Column                 | What it is                                                                                                                                                                                |
| ---------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Floor, Rust, Python ms | The median step round trip, taken as the median over the runs                                                                                                                             |
| p99 ms                 | The step round trip that 99 of 100 steps stay under, taken as the median over the runs                                                                                                    |
| / floor                | The step's time over the raw socket round trip of the same bytes                                                                                                                          |
| Python/Rust            | What the Python binding adds over the Rust baseline                                                                                                                                       |
| alloc srv / cli        | Bytes a step allocates in the server and in the client, as a multiple of the payload, or in KiB below 64 KiB                                                                              |
| CPU srv / cli ms       | CPU time a step costs each process, every thread included                                                                                                                                 |
| Rust split             | The decode, user and encode times the server stamps on each reply. Unattributed is the rest of the round trip.                                                                            |
| Python split           | Averages from `RLMESH_PROFILE_PHASES`. Decode, call and encode are the server's. Conv is the client's conversion to Python. Unattributed is the client's call minus the server's handler. |

The split a reply carries starts after the server decodes the request and ends before it writes the reply. Everything else falls in the unattributed column. That includes the leaf-slab encode, sealing, the Zenoh transport on both sides and the client's decode. `--profile` records one workload under `perf record -g` to show where that time goes.

## Allocations

Allocations are counted in every thread of each process. The Rust program counts through its global allocator. A Python process runs with `count_allocations.c` preloaded and `PYTHONMALLOC=malloc` set, so the counter sees Python's own objects, NumPy and the extension's Rust alike. Without `PYTHONMALLOC=malloc`, Python serves objects of 512 bytes or less from its own pools, and the counter misses them. The benchmark counts in a run of its own, because the counter and the system `malloc` slow Python down.

Each side cuts its measured steps into disjoint runs of 10 and reports the lower median of the runs' averages, per step. Work a background thread does now and then, or an allocation that lands on one step or the next, moves a few runs at most, so it leaves that figure alone. A cost that comes every N steps shows as follows:

| Every N steps | What the figure shows                                           |
| ------------- | --------------------------------------------------------------- |
| 1             | The whole cost                                                  |
| 2 to 10       | The cost averaged over the steps                                |
| 11 to 19      | The averaged cost or nothing, depending on where the runs start |
| 20 or more    | Nothing, because no more than half the runs hold it             |

The same count runs in the test suite against a budget per workload and side: `crates/rlmesh/tests/step_allocations.rs` and `python/tests/integration/test_step_allocations.py`. The Python check needs Linux with glibc. To find where a copy comes from, run one side under `valgrind --tool=dhat`.

## Ray

`ray_step.py` runs the same image step through Ray, by hand. It needs a Python environment with Ray installed, and `mise run bench` does not run it.

Name the mode next to any Ray figure you quote, because the modes differ several times over. On one machine, a 1280x720 step took 0.69 ms in `local` mode and 2.3 to 2.6 ms in `inline` and `twonode` modes.

| Mode      | Where the observation travels                                                                 |
| --------- | --------------------------------------------------------------------------------------------- |
| `local`   | Ray's defaults on one node: a return over 100 KiB goes through the node's shared-memory store |
| `inline`  | One node, with the direct-call limits raised so the return rides in the RPC reply             |
| `twonode` | Two raylets on one machine: the return crosses between their object stores over TCP           |
| `serve`   | A Ray Serve deployment called through its handle                                              |
