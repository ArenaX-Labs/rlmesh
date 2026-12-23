"""The env step through Ray, for comparing by hand. Not run by `mise run bench`; see README.md.

usage: ray_step.py <mode> [--steps N] [--sizes 480x640,720x1280]

local    one node, Ray's defaults: a return over 100 KiB goes through the node's shared-memory store
inline   one node, with the direct-call limits raised so a return rides in the RPC reply
twonode  two raylets on this machine: a return crosses between their object stores over TCP
serve    a Ray Serve deployment called through its handle
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import numpy as np
import ray

BIG = 256 * 1024 * 1024
STORE = 2 * 1024**3


class EnvImpl:
    def __init__(self, h: int, w: int) -> None:
        self._obs = np.random.default_rng(0).integers(0, 256, (h, w, 3), dtype=np.uint8)

    def step(self, action: Any) -> Any:
        return self._obs, 0.0, False, False, {}


def measure(call: Any, mode: str, h: int, w: int, steps: int) -> None:
    for _ in range(30):
        call()
    times = []
    for _ in range(steps):
        started = time.perf_counter_ns()
        obs = call()
        times.append(time.perf_counter_ns() - started)
    a = np.array(times) / 1e6
    print(
        json.dumps(
            {
                "stack": f"ray-{mode}",
                "workload": f"image_{w}x{h}",
                "payload": int(np.asarray(obs).nbytes),
                "steps": steps,
                "p50_ms": round(float(np.percentile(a, 50)), 3),
                "p95_ms": round(float(np.percentile(a, 95)), 3),
                "min_ms": round(float(a.min()), 3),
                "writeable": bool(np.asarray(obs).flags.writeable),
            }
        ),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["local", "inline", "twonode", "serve"])
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--sizes", default="480x640,720x1280,1080x1920")
    args = parser.parse_args()
    sizes = [tuple(map(int, s.split("x"))) for s in args.sizes.split(",")]
    options: dict[str, Any] = {}
    cluster = None
    if args.mode == "twonode":
        from ray.cluster_utils import Cluster

        head = {"num_cpus": 3, "include_dashboard": False, "object_store_memory": STORE}
        cluster = Cluster(initialize_head=True, head_node_args=head)
        cluster.add_node(num_cpus=3, resources={"far": 100}, object_store_memory=STORE)
        ray.init(address=cluster.address, logging_level="ERROR")
        options = {"resources": {"far": 1}}
    elif args.mode == "inline":
        limits = {
            "max_direct_call_object_size": BIG,
            "task_rpc_inlined_bytes_limit": BIG,
        }
        ray.init(
            num_cpus=6,
            include_dashboard=False,
            logging_level="ERROR",
            object_store_memory=STORE,
            _system_config=limits,
        )
    else:
        ray.init(
            num_cpus=6,
            include_dashboard=False,
            logging_level="ERROR",
            object_store_memory=STORE,
        )
    if args.mode == "serve":
        from ray import serve

        @serve.deployment
        class Deployed(EnvImpl):
            def __call__(self, action: Any) -> Any:
                return self.step(action)

        for h, w in sizes:
            handle = serve.run(
                Deployed.bind(h, w), logging_config={"log_level": "ERROR"}
            )
            measure(
                lambda handle=handle: handle.remote(0).result()[0],
                args.mode,
                h,
                w,
                args.steps,
            )
        serve.shutdown()
    else:
        actor = ray.remote(EnvImpl)
        for h, w in sizes:
            env = actor.options(**options).remote(h, w)
            measure(
                lambda env=env: ray.get(env.step.remote(0))[0],
                args.mode,
                h,
                w,
                args.steps,
            )
            ray.kill(env)
    ray.shutdown()
    if cluster is not None:
        cluster.shutdown()


if __name__ == "__main__":
    main()
