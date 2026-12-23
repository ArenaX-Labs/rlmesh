"""Run the workloads of an ``rlmesh eval run`` plan in Docker sandboxes."""

from __future__ import annotations

import contextlib
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ._rlmesh import Clock

MODEL_CONNECT_TIMEOUT_SECONDS = 900.0
ENV_CONNECT_TIMEOUT_SECONDS = 300.0
ENV_STARTS = 8
MAX_ENVS = 16


def main() -> int:
    job = json.load(sys.stdin)
    plan = job["plan"]
    pending = set(job["pending"])
    out = Path(job["out"])
    status_path = Path(job["status"])

    settled: set[str] = set()

    def report(workload: dict[str, Any], **fields: Any) -> None:
        settled.add(workload["id"])
        with status_path.open("a") as status:
            status.write(json.dumps({"workload": workload["id"], **fields}) + "\n")
        if fields["status"] == "done":
            outcome = f"{fields['successes']}/{fields['episodes']} succeeded"
        else:
            outcome = f"failed: {fields['error']}"
        print(f"eval run: {workload['id']}: {outcome}", file=sys.stderr, flush=True)

    for index, model in enumerate(plan["models"]):
        mine = [
            w for w in plan["workloads"] if w["model"] == index and w["id"] in pending
        ]
        if not mine:
            continue
        try:
            _run_model(plan, model, mine, job, out, report)
        except Exception as error:
            for workload in mine:
                if workload["id"] in settled:
                    continue
                report(
                    workload, status="failed", error=f"{type(error).__name__}: {error}"
                )
    return 0


def _run_model(
    plan: dict[str, Any],
    model: dict[str, Any],
    workloads: list[dict[str, Any]],
    job: dict[str, Any],
    out: Path,
    report: Any,
) -> None:
    import rlmesh

    def runtime(gpu: bool) -> rlmesh.SandboxRuntime:
        return rlmesh.SandboxRuntime(
            gpus=job["gpus"] if gpu else None, volumes=job["volumes"] or None
        )

    with rlmesh.SandboxModel(
        _pinned(job["images"], model["image"]),
        runtime=runtime(model["gpu"]),
        connect_timeout_seconds=MODEL_CONNECT_TIMEOUT_SECONDS,
        **model["params"],
    ) as served:
        served.serve()
        cap = max(1, job.get("maxEnvs") or MAX_ENVS)
        told: set[str] = set()
        for first in range(0, len(workloads), cap):
            _run_wave(
                plan,
                model,
                workloads[first : first + cap],
                served,
                runtime,
                out,
                report,
                job,
                told,
            )


def _run_wave(
    plan: dict[str, Any],
    model: dict[str, Any],
    workloads: list[dict[str, Any]],
    served: Any,
    runtime: Any,
    out: Path,
    report: Any,
    job: dict[str, Any],
    told: set[str],
) -> None:
    import rlmesh

    images, seeds = job["images"], job["seeds"]

    envs: list[tuple[dict[str, Any], Any]] = []
    results: list[rlmesh.RunResult | BaseException] = []
    interrupt: BaseException | None = None
    try:

        def start(workload: dict[str, Any]) -> object:
            return rlmesh.SandboxEnv(
                _pinned(images, workload["envImage"]),
                runtime=runtime(workload["envGpu"]),
                connect_timeout_seconds=ENV_CONNECT_TIMEOUT_SECONDS,
                model=served,
                **workload["envParams"],
            )

        with ThreadPoolExecutor(ENV_STARTS) as pool:
            starts = [pool.submit(start, w) for w in workloads]
        for workload, started in zip(workloads, starts, strict=True):
            try:
                envs.append((workload, started.result()))
            except Exception as error:
                report(
                    workload, status="failed", error=f"{type(error).__name__}: {error}"
                )
        if not envs:
            return
        replan = model["replan"]
        clock = Clock.stepped(
            replan_every=replan and replan["every"], latency=plan["inferenceDelay"]
        )
        results, interrupt = served._served()._run_routes(  # pyright: ignore[reportPrivateUsage]
            [
                (
                    env,
                    dict(
                        episodes=w["episodes"],
                        seeds=w["seeds"] or seeds.get(w["id"]),
                        base_seed=w["seed"],
                        seed_key=w["seedKey"],
                        max_episode_steps=w["maxEpisodeSteps"],
                        max_episode_seconds=None,
                        clock=clock,
                        trial_index_base=w["trialIndexBase"] or 0,
                        close_env=False,
                    ),
                )
                for w, env in envs
            ]
        )
    finally:
        for _, env in envs:
            with contextlib.suppress(Exception):
                env.close()
    if replan is None:
        _tell_cadence(model, envs, results, told)
    try:
        _persist(model, envs, results, out, report)
    finally:
        # A pending Ctrl-C wins over an export that failed beside it.
        if interrupt is not None:
            raise interrupt


def _tell_cadence(
    model: dict[str, Any],
    envs: list[tuple[dict[str, Any], Any]],
    results: list[Any],
    told: set[str],
) -> None:
    for (workload, _), result in zip(envs, results, strict=True):
        clock = getattr(result, "clock", None)
        if clock is None:
            continue
        every, against = clock.replan_every, ""
        if clock.note:
            why = clock.note
        elif every != clock.env_chunk:
            why = "its own cadence"
        elif every > 1:
            why = "the env's chunk"
            against = f" on {workload['env'].removeprefix('prebuilt/')}"
        else:
            why = "neither the model nor the env asks for a longer interval"
        line = (
            f"eval run: model {model['label'].removeprefix('prebuilt/')} replans every "
            f"{'step' if every == 1 else f'{every} steps'}{against} ({why}; its package "
            "label sets no interval above 1)"
        )
        if line not in told:
            told.add(line)
            print(line, file=sys.stderr, flush=True)


def _persist(
    model: dict[str, Any],
    envs: list[tuple[dict[str, Any], Any]],
    results: list[Any],
    out: Path,
    report: Any,
) -> None:
    from rlmesh.recorder import Recorder

    for (workload, _), result in zip(envs, results, strict=True):
        if isinstance(result, KeyboardInterrupt):
            report(workload, status="failed", error="interrupted")
            continue
        if isinstance(result, BaseException):
            report(
                workload, status="failed", error=f"{type(result).__name__}: {result}"
            )
            continue
        config = {
            key: workload[name]
            for key, name in (
                ("suite", "suite"),
                ("workload", "id"),
                ("scenario", "scenario"),
                ("seedKey", "seedKey"),
                ("seed", "seed"),
                ("seedSlotOffset", "seedSlotOffset"),
                ("trialIndexBase", "trialIndexBase"),
                ("maxEpisodeSteps", "maxEpisodeSteps"),
            )
            if workload[name] is not None
        }
        if model["checkpoint"] is not None:
            config["checkpoint"] = model["checkpoint"]
        if workload["shard"] is not None:
            config["shard"] = workload["shard"]
        bundle = out / "workloads" / workload["id"]
        partial = bundle.with_name(f".{bundle.name}.partial")
        shutil.rmtree(partial, ignore_errors=True)
        with Recorder() as recorder:
            recorder.add(
                result,
                model=model["label"],
                env=workload["env"],
                task=workload["task"],
                config=config,
            )
            recorder.export(partial)
        partial.rename(bundle)
        report(
            workload,
            status="done",
            episodes=result.num_episodes,
            successes=sum(e.success is True for e in result.episodes),
        )


def _pinned(images: dict[str, str], image: str) -> str:
    return f"docker://{images[image]}"


if __name__ == "__main__":
    sys.exit(main())
