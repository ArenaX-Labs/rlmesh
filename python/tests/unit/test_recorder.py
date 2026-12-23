from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
import threading
import warnings
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import gymnasium as gym
import numpy as np
import pytest
import rlmesh
import rlmesh.adapters as adapt
from rlmesh import EpisodeResult, Recorder, RunResult, StepEvent, TelemetryRow
from rlmesh.recorder import SCHEMA


def _context(client: object, contract: object) -> Any:
    from rlmesh._models._view import discover_frame_sources

    return SimpleNamespace(
        contract=contract,
        num_envs=1,
        frame_sources=lambda: discover_frame_sources(contract, client),
        read=lambda observation, item: None,
    )


def _episode(
    index: int, *, reward: float, success: bool | None, steps: int = 3
) -> EpisodeResult:
    return EpisodeResult(
        index=index,
        seed=100 + index,
        steps=steps,
        reward=reward,
        terminated=success is True,
        truncated=success is not True,
        success=success,
        duration_s=0.5,
    )


def _run(*episodes: EpisodeResult) -> RunResult:
    return RunResult(episodes=tuple(episodes))


def _step_event(info: dict[str, Any] | None = None, read: Any = None) -> StepEvent:
    return StepEvent(
        episode=0,
        seed=7,
        step=0,
        observation=object(),
        action=object(),
        reward=1.0,
        terminated=False,
        truncated=False,
        info=info or {},
        predict_ms=0.0,
        step_ms=0.0,
        read=read if read is not None else (lambda _item: None),
    )


def test_add_records_schema_and_metrics() -> None:
    rec = Recorder(result_set_id="fixed-id")
    rec.add(
        _run(
            _episode(0, reward=2.0, success=True),
            _episode(1, reward=0.0, success=False),
        ),
        model="smolvla",
        env="libero",
        task="libero-spatial-0",
        config={"horizon": 8},
    )
    doc = rec.to_dict(recorded_at="2026-07-07T00:00:00+00:00")

    assert doc["schema"] == SCHEMA
    assert doc["resultSetId"] == "fixed-id"
    assert doc["recordedAt"] == "2026-07-07T00:00:00+00:00"
    assert len(doc["workloads"]) == 1
    wl = doc["workloads"][0]
    assert (wl["model"], wl["env"], wl["task"]) == (
        "smolvla",
        "libero",
        "libero-spatial-0",
    )
    assert wl["config"] == {"horizon": 8}
    assert wl["numEpisodes"] == 2
    assert wl["metrics"]["meanReward"] == 1.0
    assert wl["metrics"]["successRate"] == 0.5
    assert wl["metrics"]["totalSteps"] == 6
    ep = wl["episodes"][0]
    assert (
        ep["reward"] == 2.0
        and ep["durationS"] == 0.5
        and ep["includedInMetrics"] is True
    )
    assert "cumulativeReward" not in ep and "media" not in ep


def test_a_bundle_keeps_why_hooks_ended_episodes_and_stopped_the_run(
    tmp_path: Path,
) -> None:
    rec = Recorder()
    rec.add(
        RunResult(
            episodes=(
                _episode(0, reward=1.0, success=True),
                EpisodeResult(
                    index=1,
                    seed=None,
                    steps=1,
                    reward=0.0,
                    terminated=False,
                    truncated=True,
                    end_reason="unsafe",
                ),
            ),
            stop_reason="enough",
        ),
        model="m",
        env="e",
    )
    workload = rec.to_dict(recorded_at="2026-07-07T00:00:00+00:00")["workloads"][0]
    assert workload["stopReason"] == "enough"
    assert ["endReason" in e for e in workload["episodes"]] == [False, True]
    loaded = RunResult.load(rec.export(tmp_path / "bundle"))
    assert [e.end_reason for e in loaded.episodes] == [None, "unsafe"]
    assert loaded.stop_reason == "enough"


def test_task_defaults_to_env() -> None:
    rec = Recorder()
    wl = rec.add(_run(_episode(0, reward=1.0, success=True)), model="m", env="cartpole")
    assert wl.task == "cartpole"


def test_recorder_validates_fps() -> None:
    with pytest.raises(ValueError, match="fps"):
        Recorder(fps=0)
    Recorder(fps=1)


def test_included_in_metrics_excludes_from_aggregates() -> None:
    rec = Recorder()
    rec.add(
        _run(_episode(0, reward=10.0, success=True)),
        model="m",
        env="e",
        task="warmup",
        included_in_metrics=False,
    )
    wl = rec.workloads[0]
    assert wl.total_steps == 3
    assert wl.mean_reward == 0.0 and wl.success_rate is None
    assert wl.episodes[0].included_in_metrics is False


def test_success_rate_counts_an_episode_with_no_reported_outcome_as_a_failure() -> None:
    rec = Recorder()
    rec.add(
        _run(
            _episode(0, reward=1.0, success=True), _episode(1, reward=1.0, success=None)
        ),
        model="m",
        env="e",
    )
    assert rec.workloads[0].success_rate == 0.5
    assert rec.workloads[0].to_dict()["metrics"]["successRate"] == 0.5


def test_export_folder(tmp_path: Path) -> None:
    rec = Recorder(result_set_id="rs")
    rec.add(_run(_episode(0, reward=1.0, success=True)), model="m", env="e", task="t")
    out = rec.export(tmp_path / "bundle")

    assert out == tmp_path / "bundle"
    doc = json.loads((out / "result.json").read_text())
    assert doc["resultSetId"] == "rs"
    assert doc["workloads"][0]["episodes"][0]["reward"] == 1.0


def test_export_zip_by_suffix(tmp_path: Path) -> None:
    rec = Recorder()
    rec.add(_run(_episode(0, reward=1.0, success=True)), model="m", env="e", task="t")
    out = rec.export(tmp_path / "bundle.zip")

    assert out.suffix == ".zip"
    with zipfile.ZipFile(out) as zf:
        names = zf.namelist()
        assert "result.json" in names
        doc = json.loads(zf.read("result.json"))
    assert doc["workloads"][0]["numEpisodes"] == 1


def test_export_folder_clears_stale_media(tmp_path: Path) -> None:
    dest = tmp_path / "bundle"
    img = np.full((32, 32, 3), 100, dtype=np.uint8)

    rec1 = Recorder()
    hooks = rec1.capture(model="m", env="e", task="t", cameras=["cam0"])
    hooks.on_episode_start(episode=0, seed=0)
    hooks.on_step(_step_event(read=lambda _item: img))
    hooks.on_episode_end(_episode(0, reward=1.0, success=True))
    rec1.export(dest)
    assert (dest / rec1.workloads[0].episodes[0].media[0].path).is_file()
    rec1.close()

    rec2 = Recorder()
    rec2.add(_run(_episode(0, reward=1.0, success=True)), model="m", env="e", task="t")
    rec2.export(dest)
    assert not (dest / "media").exists()
    assert (dest / "result.json").is_file()


def test_capture_records_av1_mp4(tmp_path: Path) -> None:
    rec = Recorder(fps=10)
    img = np.full((32, 32, 3), 128, dtype=np.uint8)
    hooks = rec.capture(model="m", env="e", task="t", cameras=["cam0"])

    hooks.on_episode_start(episode=0, seed=7)
    for _ in range(5):
        hooks.on_step(_step_event(read=lambda _item: img))
    hooks.on_episode_end(_episode(0, reward=1.0, success=True))

    ref = rec.workloads[0].episodes[0].media[0]
    assert ref.kind == "video" and ref.format == "mp4"
    assert ref.frame_count == 5 and ref.fps == 10.0 and ref.camera == "cam0"
    assert ref.width == 32 and ref.height == 32

    out = rec.export(tmp_path / "bundle")
    mp4 = out / ref.path
    assert mp4.is_file() and mp4.read_bytes()[4:8] == b"ftyp"
    rec.close()


def test_quality_controls_file_size(tmp_path: Path) -> None:
    frames = []
    for t in range(12):
        col = ((np.arange(128) + t) % 256).astype(np.uint8)
        frames.append(np.repeat(np.tile(col, (128, 1))[:, :, None], 3, axis=2))

    def recorded_size(quality: int) -> int:
        rec = Recorder(quality=quality)
        hooks = rec.capture(model="m", env="e", task="t", cameras=["cam"])
        hooks.on_episode_start(episode=0, seed=0)
        for f in frames:
            hooks.on_step(_step_event(read=lambda _i, _f=f: _f))
        hooks.on_episode_end(_episode(0, reward=1.0, success=True))
        out = rec.export(tmp_path / f"b{quality}")
        size = (out / rec.workloads[0].episodes[0].media[0].path).stat().st_size
        rec.close()
        return size

    assert recorded_size(5) < recorded_size(95)


def test_capture_multi_camera_records_each(tmp_path: Path) -> None:
    rec = Recorder()
    img = np.full((32, 32, 3), 64, dtype=np.uint8)
    hooks = rec.capture(model="m", env="e", task="t", cameras=["front", "wrist"])

    hooks.on_episode_start(episode=0, seed=0)
    hooks.on_step(_step_event(read=lambda _item: img))
    hooks.on_episode_end(_episode(0, reward=1.0, success=True))

    media = rec.workloads[0].episodes[0].media
    assert sorted(m.camera for m in media) == ["front", "wrist"]
    assert len({m.path for m in media}) == 2
    rec.close()


def test_capture_records_render_source(tmp_path: Path) -> None:
    img = np.full((48, 64, 3), 120, dtype=np.uint8)

    class _Client:
        render_mode = "rgb_array"

        def render(self) -> object:
            return img

    rec = Recorder(fps=20)
    session: Any = _context(_Client(), None)
    hooks = rec.capture(model="m", env="e", task="t", binding=session)
    hooks.on_episode_start(episode=0, seed=0)
    for _ in range(4):
        hooks.on_step(_step_event())
    hooks.on_episode_end(_episode(0, reward=1.0, success=True))

    media = rec.workloads[0].episodes[0].media
    assert [m.camera for m in media] == ["render"]
    assert media[0].frame_count == 4
    assert (media[0].width, media[0].height) == (64, 48)
    out = rec.export(tmp_path / "bundle")
    assert (out / media[0].path).read_bytes()[4:8] == b"ftyp"
    rec.close()


@pytest.mark.parametrize("path", ["bind", "native"])
def test_capture_smoke_with_a_real_run(tmp_path: Path, path: str) -> None:
    class _ImageEnv:
        def __init__(self) -> None:
            self.metadata: dict[str, object] = {}
            self.observation_space = gym.spaces.Dict(
                {"cam": gym.spaces.Box(0, 255, shape=(16, 16, 3), dtype=np.uint8)}
            )
            self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
            self._step = 0

        def _obs(self) -> dict[str, object]:
            return {"cam": np.full((16, 16, 3), 40 + self._step * 20, dtype=np.uint8)}

        def reset(
            self, *, seed: object = None, options: object = None
        ) -> tuple[dict[str, object], dict[str, object]]:
            self._step = 0
            return self._obs(), {"seed": seed}

        def step(
            self, action: object
        ) -> tuple[dict[str, object], float, bool, bool, dict[str, object]]:
            self._step += 1
            return self._obs(), 1.0, self._step >= 2, False, {"action": action}

        def close(self) -> None:
            pass

    tags = adapt.EnvTags(
        observation={"cam": adapt.ImageTag(role=adapt.IMAGE_PRIMARY)},
        action=adapt.Action(adapt.Actuator(adapt.ACTION_GRIPPER, dim=1)),
    )
    env = adapt.tag(_ImageEnv(), tags)

    from rlmesh.numpy import Model

    rec = Recorder(fps=12)
    model = Model(lambda obs: np.zeros(1, np.float32), spec=rlmesh.NO_ADAPTER)
    hooks = rec.capture(model="zeros", env="image-env", task="smoke")
    if path == "bind":
        with model.bind(env, hooks=hooks) as binding:
            binding.reset(seed=123)
            while not binding.done:
                binding.step()
    else:
        model.run(env, seeds=[123], hooks=hooks)

    assert [episode.steps for episode in rec.workloads[0].episodes] == [2]
    media = rec.workloads[0].episodes[0].media
    assert len(media) == 1
    ref = media[0]
    assert ref.camera == adapt.IMAGE_PRIMARY
    assert ref.frame_count == 3 and ref.fps == 12.0, "the reset, a step and the end"
    assert (ref.width, ref.height) == (16, 16)
    out = rec.export(tmp_path / "bundle")
    assert (out / ref.path).read_bytes()[4:8] == b"ftyp"


def test_native_capture_records_render_of_a_local_env(tmp_path: Path) -> None:
    from rlmesh.numpy import Model

    class _RenderEnv:
        render_mode = "rgb_array"

        def __init__(self) -> None:
            self.metadata: dict[str, object] = {}
            self.observation_space = gym.spaces.Box(
                -1.0, 1.0, shape=(2,), dtype=np.float32
            )
            self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
            self._step = 0

        def reset(self, *, seed: object = None, options: object = None) -> Any:
            self._step = 0
            return np.zeros(2, np.float32), {}

        def step(self, action: object) -> Any:
            self._step += 1
            return np.zeros(2, np.float32), 1.0, self._step >= 2, False, {}

        def render(self) -> object:
            return np.full((48, 64, 3), 90, dtype=np.uint8)

        def close(self) -> None:
            pass

    rec = Recorder(fps=10)
    Model(lambda obs: np.zeros(1, np.float32)).run(
        _RenderEnv(),
        episodes=1,
        hooks=rec.capture(model="m", env="e", task="t"),
    )
    media = rec.workloads[0].episodes[0].media
    assert [m.camera for m in media] == ["render"]
    assert media[0].frame_count == 2 and (media[0].width, media[0].height) == (64, 48)


def test_record_writes_the_episode_artifact_tree_of_a_run(tmp_path: Path) -> None:
    from rlmesh.numpy import Model

    class _ImageEnv:
        def __init__(self) -> None:
            self.metadata: dict[str, object] = {}
            self.observation_space = gym.spaces.Dict(
                {"cam": gym.spaces.Box(0, 255, shape=(16, 16, 3), dtype=np.uint8)}
            )
            self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
            self._step = 0

        def reset(self, *, seed: object = None, options: object = None) -> Any:
            self._step = 0
            return {"cam": np.zeros((16, 16, 3), np.uint8)}, {}

        def step(self, action: object) -> Any:
            self._step += 1
            done = self._step >= 3
            return (
                {"cam": np.zeros((16, 16, 3), np.uint8)},
                1.0,
                done,
                False,
                ({"is_success": True} if done else {}),
            )

        def close(self) -> None:
            pass

    tags = adapt.EnvTags(
        observation={"cam": adapt.ImageTag(role=adapt.IMAGE_PRIMARY)},
        action=adapt.Action(adapt.Actuator(adapt.ACTION_GRIPPER, dim=1)),
    )
    rec = Recorder()
    hooks = rec.record(
        model="zeros",
        env="image-env",
        spec={
            "video": {"raw": ["primary"], "perturbed": ["primary"]},
            "trajectory": {"obs": "both"},
        },
    )
    Model(lambda obs: np.zeros(1, np.float32), spec=rlmesh.NO_ADAPTER).run(
        adapt.tag(_ImageEnv(), tags), seeds=[5, 6], hooks=hooks
    )
    out = rec.export(tmp_path / "bundle")
    document = json.loads((out / "result.json").read_text())
    workload = document["workloads"][0]
    assert workload["artifactRoot"] == "workloads/c0001/attempts/a001"
    stamp = document["stamp"]
    assert stamp["runnerVersion"] == stamp["ossCrateVersions"]["rlmesh"]
    root = out / workload["artifactRoot"]
    assert sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()) == [
        f"episodes/ep00000{i}/{name}"
        for i in (1, 2)
        for name in ("episode.json", "trajectory.parquet", "video/primary.raw.mp4")
    ] + ["telemetry/windows.jsonl"]
    episode = json.loads((root / "episodes/ep000002/episode.json").read_text())
    assert (episode["seed"], episode["verdict"], episode["steps"]) == (6, "success", 3)
    assert sorted((r["stream"], r["path"]) for r in episode["recordings"]) == [
        ("perturbed", "episodes/ep000002/video/primary.raw.mp4"),
        ("raw", "episodes/ep000002/video/primary.raw.mp4"),
    ]
    media = rec.workloads[0].episodes[1].media
    assert {m.camera for m in media} == {"primary.raw", "primary.perturbed"}
    assert all((out / m.path).read_bytes()[4:8] == b"ftyp" for m in media)


def test_a_run_after_a_failed_one_keeps_every_episode_already_recorded(
    tmp_path: Path,
) -> None:
    from rlmesh.numpy import Model

    others_ended, failing = threading.Event(), threading.Event()

    class _Env(gym.Env[Any, Any]):
        observation_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
        action_space = gym.spaces.Discrete(2)

        def reset(self, *, seed: Any = None, options: Any = None) -> Any:
            self._seed = seed
            if seed == 3:
                others_ended.set()
            return np.zeros(1, np.float32), {}

        def step(self, action: object) -> Any:
            if self._seed == 0:
                assert others_ended.wait(30)
                failing.set()
                raise RuntimeError("boom")
            if self._seed == 3:
                assert failing.wait(30)
            ended = self._seed != 3
            return np.zeros(1, np.float32), float(self._seed), ended, False, {}

    rec = Recorder()
    hooks = rec.record(model="m", env="e")

    def run(seeds: list[int]) -> None:
        server = rlmesh.EnvServer([_Env(), _Env()], "127.0.0.1:0/env")
        server.start()
        try:
            Model(lambda _: 0).run(server.address, seeds=seeds, hooks=hooks)
        finally:
            server.shutdown()

    with pytest.raises(RuntimeError, match="boom"):
        run([0, 1, 2, 3])
    run([10, 11, 12])

    out = rec.export(tmp_path / "bundle")
    workload = json.loads((out / "result.json").read_text())["workloads"][0]
    records = (out / workload["artifactRoot"]).glob("episodes/*/episode.json")
    kept = sorted(json.loads(path.read_text())["seed"] for path in records)
    assert kept == sorted(e["seed"] for e in workload["episodes"]) == [1, 2, 10, 11, 12]


def test_an_episode_a_failed_run_did_not_report_takes_no_later_one_s_files(
    tmp_path: Path,
) -> None:
    from rlmesh.numpy import Model

    class _Env(gym.Env[Any, Any]):
        observation_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
        action_space = gym.spaces.Discrete(2)

        def reset(self, *, seed: Any = None, options: Any = None) -> Any:
            return np.zeros(1, np.float32), {}

        def step(self, action: object) -> Any:
            return np.zeros(1, np.float32), 1.0, True, False, {}

    class _Fails(rlmesh.RunHooks):
        def on_episode_end(self, result: EpisodeResult) -> None:
            if result.seed == 1:
                raise RuntimeError("boom")

    rec = Recorder()
    hooks = [_Fails(), rec.record(model="m", env="e")]
    model = Model(lambda _: 0)
    with pytest.raises(RuntimeError, match="boom"):
        model.run(_Env(), seeds=[0, 1, 2], hooks=hooks)
    model.run(_Env(), seeds=[10, 11], hooks=hooks)

    out = rec.export(tmp_path / "bundle")
    workload = json.loads((out / "result.json").read_text())["workloads"][0]
    records = (out / workload["artifactRoot"]).glob("episodes/*/episode.json")
    kept = sorted(json.loads(path.read_text())["seed"] for path in records)
    assert kept == [e["seed"] for e in workload["episodes"]] == [0, 10, 11]


@pytest.mark.parametrize(
    ("given", "recorded"), [({"seeds": [41, 42]}, [41, 42]), ({"episodes": 2}, [7, 7])]
)
def test_an_episode_is_recorded_under_the_run_s_seed_before_the_env_s(
    tmp_path: Path, given: dict[str, Any], recorded: list[int]
) -> None:
    from rlmesh.numpy import Model

    class _Env(gym.Env[Any, Any]):
        observation_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
        action_space = gym.spaces.Discrete(2)

        def reset(self, *, seed: Any = None, options: Any = None) -> Any:
            return np.zeros(1, np.float32), {"seed": 7}

        def step(self, action: object) -> Any:
            return np.zeros(1, np.float32), 1.0, True, False, {"seed": 8}

    rec = Recorder()
    Model(lambda _: 0).run(_Env(), hooks=rec.record(model="m", env="e"), **given)
    out = rec.export(tmp_path / "bundle")
    workload = json.loads((out / "result.json").read_text())["workloads"][0]
    records = sorted((out / workload["artifactRoot"]).glob("episodes/*/episode.json"))
    assert [json.loads(path.read_text())["seed"] for path in records] == recorded
    assert [episode["seed"] for episode in workload["episodes"]] == recorded


def test_a_bundle_numbers_the_episodes_as_the_run_does(tmp_path: Path) -> None:
    from rlmesh.numpy import Model

    others_ended = threading.Event()

    class _Env(gym.Env[Any, Any]):
        observation_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
        action_space = gym.spaces.Discrete(2)

        def reset(self, *, seed: Any = None, options: Any = None) -> Any:
            self._seed = seed
            if seed == 12:
                others_ended.set()
            return np.zeros(1, np.float32), {}

        def step(self, action: object) -> Any:
            if self._seed == 10:
                assert others_ended.wait(30)
            return np.zeros(1, np.float32), 1.0, True, False, {}

    ended: list[int | None] = []

    class _Ended(rlmesh.RunHooks):
        def on_episode_end(self, result: EpisodeResult) -> None:
            ended.append(result.seed)

    rec = Recorder()
    record = rec.record(model="m", env="e")
    hooks = [_Ended(), record, rec.capture(model="m", env="e", cameras=[])]
    for seeds in ([10, 11, 12], [20, 21, 22]):
        server = rlmesh.EnvServer([_Env(), _Env()], "127.0.0.1:0/env")
        server.start()
        try:
            Model(lambda _: 0).run(server.address, seeds=seeds, hooks=hooks)
        finally:
            server.shutdown()

    assert ended[0] == 11
    out = rec.export(tmp_path / "bundle")
    recorded, captured = json.loads((out / "result.json").read_text())["workloads"]
    expected = list(enumerate([10, 11, 12, 20, 21, 22]))
    for workload in (recorded, captured):
        assert [(e["index"], e["seed"]) for e in workload["episodes"]] == expected
    tree = out / recorded["artifactRoot"] / "episodes"
    for index, seed in expected:
        episode = json.loads((tree / f"ep{index + 1:06}" / "episode.json").read_text())
        assert episode["seed"] == seed


def test_another_thread_reads_the_document_while_the_recorder_warns() -> None:
    program = """
import threading, warnings
import gymnasium as gym, numpy as np
import rlmesh, rlmesh.adapters as adapt
from rlmesh.numpy import Model

class ImageEnv(gym.Env):
    observation_space = gym.spaces.Dict(
        {"cam": gym.spaces.Box(0, 255, (16, 16, 3), np.uint8)}
    )
    action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
    def reset(self, *, seed=None, options=None):
        return {"cam": np.zeros((16, 16, 3), np.uint8)}, {}
    def step(self, action):
        return self.reset()[0], 0.0, True, False, {}

warned, read = threading.Event(), threading.Event()
def showwarning(*_args, **_kwargs):
    warned.set()
    assert read.wait(20)
warnings.showwarning = showwarning
warnings.simplefilter("always")
recorder = rlmesh.Recorder()
hooks = recorder.record(model="m", env="e", spec={"video": {"raw": ["no-such-camera"]}})
def reader():
    warned.wait()
    recorder.to_dict()
    read.set()
threading.Thread(target=reader, daemon=True).start()
tags = adapt.EnvTags(
    observation={"cam": adapt.ImageTag(role=adapt.IMAGE_PRIMARY)},
    action=adapt.Action(adapt.Actuator(adapt.ACTION_GRIPPER, dim=1)),
)
model = Model(lambda obs: np.zeros(1, np.float32), spec=rlmesh.NO_ADAPTER)
model.run(adapt.tag(ImageEnv(), tags), episodes=1, hooks=hooks)
assert warned.is_set()
"""
    # A process of its own: a deadlock over Python's lock could not be timed out from within.
    subprocess.run([sys.executable, "-c", program], check=True, timeout=60)


def test_capture_refuses_frames_from_a_vector_env() -> None:
    from rlmesh import spaces
    from rlmesh.numpy import Model

    class _VectorEnv:
        def __init__(self) -> None:
            self.num_envs = 2
            self.single_observation_space = spaces.Box(
                0.0, 1.0, shape=(2,), dtype="float32"
            )
            self.single_action_space = spaces.Box(0.0, 1.0, shape=(2,), dtype="float32")
            self.metadata = {"autoreset_mode": "NextStep"}

        def reset(self, *, seed: Any = None, options: Any = None) -> Any:
            return np.zeros((2, 2), np.float32), {}

        def step(self, action: Any) -> Any:
            return (
                np.zeros((2, 2), np.float32),
                [1.0, 1.0],
                [True, True],
                [False, False],
                {},
            )

        def close(self) -> None:
            pass

    model = Model(lambda obs: np.zeros((2, 2), np.float32))
    rec = Recorder()
    with pytest.raises(ValueError, match="single env"):
        model.run(_VectorEnv(), episodes=2, hooks=rec.capture(model="m", env="e"))
    result = model.run(
        _VectorEnv(),
        episodes=2,
        hooks=rec.capture(model="m", env="e", cameras=[]),
    )
    assert len(rec.workloads[-1].episodes) == result.num_episodes
    rec.close()


def test_auto_discovery_records_image_role_named_render() -> None:
    render_img = np.full((32, 32, 3), 200, dtype=np.uint8)
    role_img = np.full((32, 32, 3), 50, dtype=np.uint8)
    reads: list[str] = []
    tags = adapt.EnvTags(
        observation={"rgb": adapt.ImageTag(role="render")},
        action=adapt.Action(adapt.Actuator(adapt.ACTION_GRIPPER, dim=1)),
    )

    class _Client:
        render_mode = "rgb_array"

        def render(self) -> object:
            return render_img

    session: Any = _context(_Client(), SimpleNamespace(metadata=tags.to_metadata()))

    def read(item: object) -> object:
        role = getattr(item, "role", None)
        assert role == "render"
        reads.append(role)
        return role_img

    rec = Recorder()
    hooks = rec.capture(model="m", env="e", task="t", binding=session)
    hooks.on_episode_start(episode=0, seed=0)
    hooks.on_step(_step_event(read=read))
    hooks.on_episode_end(_episode(0, reward=1.0, success=True))

    media = rec.workloads[0].episodes[0].media
    assert [m.camera for m in media] == ["render()", "render"]
    assert len({m.path for m in media}) == 2
    assert reads == ["render"]
    rec.close()


def test_auto_discovery_reads_render_role_without_render_source() -> None:
    role_img = np.full((32, 32, 3), 75, dtype=np.uint8)
    reads: list[str] = []
    tags = adapt.EnvTags(
        observation={"rgb": adapt.ImageTag(role="render")},
        action=adapt.Action(adapt.Actuator(adapt.ACTION_GRIPPER, dim=1)),
    )
    session: Any = _context(
        SimpleNamespace(render_mode=None), SimpleNamespace(metadata=tags.to_metadata())
    )

    def read(item: object) -> object:
        role = getattr(item, "role", None)
        assert role == "render"
        reads.append(role)
        return role_img

    rec = Recorder()
    hooks = rec.capture(model="m", env="e", task="t", binding=session)
    hooks.on_episode_start(episode=0, seed=0)
    hooks.on_step(_step_event(read=read))
    hooks.on_episode_end(_episode(0, reward=1.0, success=True))

    media = rec.workloads[0].episodes[0].media
    assert [m.camera for m in media] == ["render"]
    assert reads == ["render"]
    rec.close()


def test_media_paths_unique_across_workloads(tmp_path: Path) -> None:
    rec = Recorder()
    img = np.full((32, 32, 3), 200, dtype=np.uint8)
    paths = []
    for model in ("a", "b"):
        hooks = rec.capture(model=model, env="e", task="t", cameras=["cam0"])
        hooks.on_episode_start(episode=0, seed=0)
        hooks.on_step(_step_event(read=lambda _item: img))
        hooks.on_episode_end(_episode(0, reward=1.0, success=True))
        paths.append(rec.workloads[-1].episodes[0].media[0].path)

    assert paths[0] != paths[1]
    out = rec.export(tmp_path / "bundle")
    assert all((out / p).is_file() for p in paths)
    rec.close()


def test_colliding_camera_names_get_distinct_paths(tmp_path: Path) -> None:
    rec = Recorder()
    img = np.full((32, 32, 3), 90, dtype=np.uint8)
    hooks = rec.capture(model="m", env="e", task="t", cameras=["cam/left", "cam left"])

    hooks.on_episode_start(episode=0, seed=0)
    hooks.on_step(_step_event(read=lambda _item: img))
    hooks.on_episode_end(_episode(0, reward=1.0, success=True))

    media = rec.workloads[0].episodes[0].media
    assert len({m.path for m in media}) == 2
    out = rec.export(tmp_path / "bundle")
    assert all((out / m.path).is_file() for m in media)
    rec.close()


def test_env_video_eager_copy_survives_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    src = tmp_path / "rollout.mp4"
    rec = Recorder()
    hooks = rec.capture(model="m", env="e", task="t")

    src.write_bytes(b"AAAA-ep0")
    hooks.on_episode_start(episode=0, seed=0)
    hooks.on_step(_step_event(info={"video_artifact_path": str(src)}))
    hooks.on_episode_end(_episode(0, reward=1.0, success=True))

    src.write_bytes(b"BBBB-ep1")
    hooks.on_episode_start(episode=1, seed=1)
    hooks.on_step(_step_event(info={"video_artifact_path": str(src)}))
    hooks.on_episode_end(_episode(0, reward=1.0, success=True))

    eps = rec.workloads[0].episodes
    assert eps[0].media[0].format == "mp4" and eps[0].media[0].kind == "video"
    out = rec.export(tmp_path / "bundle")
    assert (out / eps[0].media[0].path).read_bytes() == b"AAAA-ep0"
    assert (out / eps[1].media[0].path).read_bytes() == b"BBBB-ep1"
    rec.close()


def test_env_videos_of_overlapping_episodes_stay_with_their_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    rec = Recorder()
    hooks = rec.capture(model="m", env="e", cameras=[])

    def start(episode: int) -> None:
        hooks.on_episode_start(episode=episode, seed=episode)

    def name_video(episode: int, text: str) -> None:
        source = tmp_path / f"{text}.mp4"
        source.write_text(text)
        event = _step_event(info={"video_url": source.name})
        hooks.on_step(dataclasses.replace(event, episode=episode))

    def end(episode: int) -> None:
        hooks.on_episode_end(_episode(episode, reward=1.0, success=True))

    start(0)
    start(1)
    name_video(0, "first of 0")
    name_video(0, "of 0")
    name_video(1, "of 1")
    end(0)
    start(2)
    end(1)
    end(2)
    start(3)
    name_video(3, "of a run that failed")
    start(3)
    end(3)

    out = rec.export(tmp_path / "bundle")
    videos = [
        [(out / media.path).read_text() for media in episode.media]
        for episode in rec.workloads[0].episodes
    ]
    assert videos == [["of 0"], ["of 1"], [], []]


def test_each_run_of_one_capture_records_its_own_env() -> None:
    from rlmesh.numpy import Model

    class _Env(gym.Env[Any, Any]):
        observation_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
        action_space = gym.spaces.Discrete(2)

        def __init__(self, render_mode: str | None) -> None:
            self.render_mode = render_mode
            self.renders = 0

        def reset(self, *, seed: Any = None, options: Any = None) -> Any:
            return np.zeros(1, np.float32), {}

        def step(self, action: object) -> Any:
            return np.zeros(1, np.float32), 1.0, True, False, {}

        def render(self) -> Any:
            self.renders += 1
            return np.zeros((32, 32, 3), np.uint8)

    rec = Recorder()
    hooks = rec.capture(model="m", env="e")
    envs = [_Env("rgb_array"), _Env(None), _Env("rgb_array")]
    with warnings.catch_warnings(record=True) as raised:
        warnings.simplefilter("always")
        for env in envs:
            Model(lambda _: 0).run(env, seeds=[0], hooks=hooks)
    assert ["no render()" in str(warning.message) for warning in raised] == [True]
    assert [env.renders for env in envs] == [1, 0, 1]
    media = [episode.media for episode in rec.workloads[0].episodes]
    assert [[m.camera for m in each] for each in media] == [["render"], [], ["render"]]


def test_a_capture_listed_after_a_hook_that_stops_the_start_still_records() -> None:
    from rlmesh.numpy import Model

    class _Env(gym.Env[Any, Any]):
        observation_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
        action_space = gym.spaces.Discrete(2)
        render_mode = "rgb_array"

        def reset(self, *, seed: Any = None, options: Any = None) -> Any:
            return np.zeros(1, np.float32), {}

        def step(self, action: object) -> Any:
            return np.zeros(1, np.float32), 1.0, True, False, {}

        def render(self) -> Any:
            return np.zeros((32, 32, 3), np.uint8)

    class _Stops(rlmesh.RunHooks):
        def on_run_start(self, context: object) -> None:
            raise rlmesh.StopRun("before the first")

    rec = Recorder()
    hooks = [_Stops(), rec.capture(model="m", env="e")]
    with Model(lambda _: 0).bind(_Env(), hooks=hooks) as binding:
        binding.reset(seed=1)
        binding.step()
    workload = rec.workloads[0]
    assert workload.stop_reason == "before the first"
    assert [[m.camera for m in e.media] for e in workload.episodes] == [["render"]]


def test_capture_defers_camera_discovery_to_first_step() -> None:
    rec = Recorder()

    class _Spy:
        reads = 0
        num_envs = 1

        @property
        def contract(self) -> None:
            type(self).reads += 1
            return None

        def frame_sources(self) -> Any:
            type(self).reads += 1
            from rlmesh._models._view import FrameSources

            return FrameSources(roles=(), render_label=None, render=None)

    spy: Any = _Spy()
    hooks = rec.capture(model="m", env="e", task="t", binding=spy)
    assert _Spy.reads == 0

    hooks.on_episode_start(episode=0, seed=0)
    with pytest.warns(UserWarning, match="no render.* or image roles"):
        hooks.on_step(_step_event())
    assert _Spy.reads >= 1


def test_explicit_empty_cameras_skips_discovery() -> None:
    rec = Recorder()

    class _Spy:
        reads = 0
        num_envs = 1

        @property
        def contract(self) -> None:
            type(self).reads += 1
            return None

        def frame_sources(self) -> Any:
            type(self).reads += 1
            from rlmesh._models._view import FrameSources

            return FrameSources(roles=(), render_label=None, render=None)

    spy: Any = _Spy()
    hooks = rec.capture(model="m", env="e", task="t", cameras=[], binding=spy)
    hooks.on_episode_start(episode=0, seed=0)
    hooks.on_step(_step_event())
    hooks.on_episode_end(_episode(0, reward=1.0, success=True))

    assert _Spy.reads == 0
    assert rec.workloads[0].episodes[0].media == ()


def test_transient_read_error_skips_frame_keeps_camera() -> None:
    rec = Recorder()
    img = np.full((32, 32, 3), 7, dtype=np.uint8)
    calls = {"n": 0}

    def read(_item: object) -> object:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("transient read blip")
        return img

    hooks = rec.capture(model="m", env="e", task="t", cameras=["cam0"])
    hooks.on_episode_start(episode=0, seed=0)
    for _ in range(3):
        hooks.on_step(_step_event(read=read))
    hooks.on_episode_end(_episode(0, reward=1.0, success=True))

    ref = rec.workloads[0].episodes[0].media[0]
    assert ref.camera == "cam0" and ref.frame_count == 2
    rec.close()


def test_capture_hook_guards_encode_errors() -> None:
    rec = Recorder()
    img = np.full((32, 32, 3), 10, dtype=np.uint8)
    hooks = rec.capture(model="m", env="e", task="t", cameras=["cam0"])

    def boom(**_: Any) -> Any:
        raise RuntimeError("no encoder")

    rec._stager.open_video = boom  # type: ignore[method-assign]

    hooks.on_episode_start(episode=0, seed=0)
    with pytest.warns(UserWarning, match="cam0"):
        hooks.on_step(_step_event(read=lambda _item: img))
    hooks.on_episode_end(_episode(0, reward=2.0, success=True))

    ep = rec.workloads[0].episodes[0]
    assert ep.media == () and ep.reward == 2.0
    rec.close()


def test_capture_metrics_only_when_no_media() -> None:
    rec = Recorder()
    hooks = rec.capture(model="m", env="e", task="t")
    hooks.on_episode_start(episode=0, seed=7)
    hooks.on_step(_step_event())
    hooks.on_episode_end(_episode(0, reward=3.0, success=True))

    ep = rec.workloads[0].episodes[0]
    assert ep.media == () and ep.reward == 3.0


def test_multiple_episodes_into_one_capture_are_uniquely_indexed() -> None:
    rec = Recorder()
    hooks = rec.capture(model="m", env="e", task="t")
    for i in range(3):
        hooks.on_episode_start(episode=i, seed=i)
        hooks.on_episode_end(_episode(0, reward=float(i), success=True))

    indices = [e.index for e in rec.workloads[0].episodes]
    assert indices == [0, 1, 2]


def test_context_manager_cleans_staging(tmp_path: Path) -> None:
    img = np.full((32, 32, 3), 50, dtype=np.uint8)
    with Recorder() as rec:
        hooks = rec.capture(model="m", env="e", task="t", cameras=["cam0"])
        hooks.on_episode_start(episode=0, seed=0)
        hooks.on_step(_step_event(read=lambda _item: img))
        hooks.on_episode_end(_episode(0, reward=1.0, success=True))
        staging = rec._stager._dir
        rec.export(tmp_path / "bundle")
    assert staging is None or not Path(staging).exists()


def test_recorder_validates_video_options_at_construction(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="quality"):
        _ = Recorder(quality=300)
    with pytest.raises(ValueError, match="quality"):
        _ = Recorder(quality=0)
    with pytest.raises(ValueError, match="fps"):
        _ = Recorder(fps=29.97)  # pyright: ignore[reportArgumentType]
    _ = Recorder(quality=1)
    _ = Recorder(quality=100)
    with pytest.raises(ValueError, match="codec"):
        _ = Recorder(codec="vp9")
    missing = tmp_path / "no-ffmpeg"
    with pytest.raises(
        RuntimeError, match=r"needs ffmpeg.*install ffmpeg with libx264"
    ):
        _ = Recorder(codec="h264", ffmpeg=str(missing))


def test_export_rejects_unknown_archive_string(tmp_path: Path) -> None:
    rec = Recorder()
    rec.add(_run(_episode(0, reward=1.0, success=True)), model="m", env="e", task="t")
    with pytest.raises(ValueError, match="archive"):
        rec.export(tmp_path / "bundle", archive="tar")


def test_export_refuses_to_clobber_foreign_media_dir(tmp_path: Path) -> None:
    dest = tmp_path / "project"
    keep = dest / "media" / "precious.txt"
    keep.parent.mkdir(parents=True)
    keep.write_text("mine")

    rec = Recorder()
    rec.add(_run(_episode(0, reward=1.0, success=True)), model="m", env="e", task="t")
    with pytest.raises(FileExistsError, match="not an rlmesh bundle"):
        rec.export(dest)
    assert keep.read_text() == "mine"


def test_export_folder_over_zip_file_errors(tmp_path: Path) -> None:
    rec = Recorder()
    rec.add(_run(_episode(0, reward=1.0, success=True)), model="m", env="e", task="t")
    out = rec.export(tmp_path / "bundle", archive="zip")
    with pytest.raises(FileExistsError, match="not a directory"):
        rec.export(out, archive="folder")


def test_export_after_close_with_media_errors(tmp_path: Path) -> None:
    img = np.full((32, 32, 3), 50, dtype=np.uint8)
    rec = Recorder()
    hooks = rec.capture(model="m", env="e", task="t", cameras=["cam0"])
    hooks.on_episode_start(episode=0, seed=0)
    hooks.on_step(_step_event(read=lambda _item: img))
    hooks.on_episode_end(_episode(0, reward=1.0, success=True))
    rec.export(tmp_path / "a.zip")
    rec.close()
    with pytest.raises(RuntimeError, match="closed"):
        rec.export(tmp_path / "b.zip")


def test_export_after_close_without_media_is_fine(tmp_path: Path) -> None:
    rec = Recorder()
    rec.add(_run(_episode(0, reward=1.0, success=True)), model="m", env="e", task="t")
    rec.close()
    assert rec.export(tmp_path / "bundle.zip").is_file()


def test_zip_export_stores_media_uncompressed(tmp_path: Path) -> None:
    img = np.full((32, 32, 3), 90, dtype=np.uint8)
    rec = Recorder()
    hooks = rec.capture(model="m", env="e", task="t", cameras=["cam0"])
    hooks.on_episode_start(episode=0, seed=0)
    hooks.on_step(_step_event(read=lambda _item: img))
    hooks.on_episode_end(_episode(0, reward=1.0, success=True))
    out = rec.export(tmp_path / "bundle.zip")
    with zipfile.ZipFile(out) as zf:
        by_name = {info.filename: info.compress_type for info in zf.infolist()}
    assert by_name["result.json"] == zipfile.ZIP_DEFLATED
    mp4s = [ct for name, ct in by_name.items() if name.endswith(".mp4")]
    assert mp4s == [zipfile.ZIP_STORED]
    rec.close()


def test_explicit_render_camera_prefers_declared_role() -> None:
    role_img = np.full((16, 16, 3), 30, dtype=np.uint8)
    reads: list[str] = []

    def read(item: Any) -> object:
        reads.append(item.role)
        return role_img

    rec = Recorder()
    hooks = rec.capture(model="m", env="e", task="t", cameras=["render"])
    hooks.on_episode_start(episode=0, seed=0)
    hooks.on_step(_step_event(read=read))
    hooks.on_episode_end(_episode(0, reward=1.0, success=True))

    assert reads == ["render"]
    media = rec.workloads[0].episodes[0].media
    assert [m.camera for m in media] == ["render"] and media[0].frame_count == 1
    rec.close()


def test_explicit_render_camera_falls_back_to_render_source() -> None:
    img = np.full((16, 16, 3), 60, dtype=np.uint8)

    class _Client:
        render_mode = "rgb_array"

        def render(self) -> object:
            return img

    session: Any = _context(_Client(), None)
    rec = Recorder()
    hooks = rec.capture(
        model="m", env="e", task="t", cameras=["render"], binding=session
    )
    hooks.on_episode_start(episode=0, seed=0)
    hooks.on_step(_step_event())
    hooks.on_episode_end(_episode(0, reward=1.0, success=True))

    media = rec.workloads[0].episodes[0].media
    assert [m.camera for m in media] == ["render"] and media[0].frame_count == 1
    rec.close()


def test_unreadable_env_video_path_warns(tmp_path: Path) -> None:
    rec = Recorder()
    hooks = rec.capture(model="m", env="e", task="t")
    hooks.on_episode_start(episode=0, seed=0)
    hooks.on_step(_step_event(info={"video_url": "https://bucket/rollout.mp4"}))
    with pytest.warns(UserWarning, match="not a readable local file"):
        hooks.on_episode_end(_episode(0, reward=1.0, success=True))
    assert rec.workloads[0].episodes[0].media == ()


@pytest.mark.parametrize("escape", ["absolute", "traversal", "symlink", "nul"])
def test_env_video_outside_the_run_directory_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, escape: str
) -> None:
    outside = tmp_path / "secret.mp4"
    outside.write_bytes(b"secret")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    monkeypatch.chdir(run_dir)
    if escape == "absolute":
        source = str(outside)
    elif escape == "traversal":
        source = "../secret.mp4"
    elif escape == "nul":
        source = "a\x00b.mp4"
    else:
        (run_dir / "link.mp4").symlink_to(outside)
        source = "link.mp4"

    rec = Recorder()
    hooks = rec.capture(model="m", env="e", task="t")
    hooks.on_episode_start(episode=0, seed=0)
    hooks.on_step(_step_event(info={"video_artifact_path": source}))
    with pytest.warns(UserWarning, match="not a readable local file"):
        hooks.on_episode_end(_episode(0, reward=1.0, success=True))
    assert rec.workloads[0].episodes[0].media == ()
    out = rec.export(tmp_path / "bundle")
    assert not any(p.read_bytes() == b"secret" for p in out.rglob("*.mp4"))
    rec.close()


def test_on_run_start_prefers_an_explicit_binding() -> None:
    from rlmesh.recorder.hooks import CaptureHooks

    rec = Recorder()
    explicit: Any = _context(None, None)
    other: Any = _context(None, None)
    hooks = rec.capture(model="m", env="e", task="t", binding=explicit)
    assert isinstance(hooks, CaptureHooks)
    hooks.on_run_start(other)
    assert hooks._binding is explicit  # pyright: ignore[reportPrivateUsage]

    adopted = rec.capture(model="m", env="e", task="t")
    assert isinstance(adopted, CaptureHooks)
    adopted.on_run_start(other)
    assert adopted._binding is other  # pyright: ignore[reportPrivateUsage]


def test_capture_warnings_never_raise_under_warnings_as_errors() -> None:
    import warnings as _warnings

    img = np.full((32, 32, 3), 10, dtype=np.uint8)
    rec = Recorder()
    hooks = rec.capture(model="m", env="e", task="t", cameras=["cam0"])

    def boom(**_: Any) -> Any:
        raise RuntimeError("no encoder")

    rec._stager.open_video = boom  # type: ignore[method-assign]
    hooks.on_episode_start(episode=0, seed=0)
    with _warnings.catch_warnings():
        _warnings.simplefilter("error")
        hooks.on_step(_step_event(read=lambda _item: img))
        hooks.on_episode_end(_episode(0, reward=2.0, success=True))
    ep = rec.workloads[0].episodes[0]
    assert ep.media == () and ep.reward == 2.0
    rec.close()


@pytest.mark.parametrize("fail", [False, True])
def test_an_absent_camera_warns_once_and_a_raising_handler_does_not_abort_the_run(
    fail: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    import warnings as warnings_mod

    class _Env:
        def __init__(self) -> None:
            from rlmesh import spaces

            self.observation_space = spaces.Discrete(3)
            self.action_space = spaces.Discrete(3)

        def reset(self, *, seed: object = None, options: object = None) -> Any:
            return 0, {}

        def step(self, action: object) -> Any:
            return 1, 1.0, True, False, {}

        def close(self) -> None:
            pass

    shown: list[tuple[type[Warning], str]] = []

    def show(message: Warning | str, category: type[Warning], *_: object) -> None:
        shown.append((category, str(message)))
        if fail:
            raise TypeError("warning abort")

    with warnings_mod.catch_warnings():
        warnings_mod.simplefilter("always")
        monkeypatch.setattr(warnings_mod, "showwarning", show)
        with Recorder() as recorder:
            capture = recorder.capture(model="model", env="env", cameras=["absent"])
            result = rlmesh.Model(lambda obs: 0).run(_Env(), hooks=capture)
    assert result.num_episodes == 1
    assert shown == [
        (
            UserWarning,
            "recorder: no frames captured for ['absent'] (role absent or not a "
            "1/3/4-channel image)",
        )
    ]


@pytest.mark.parametrize("path", ["bind", "native"])
def test_live_capture_and_add_record_the_same_episode_metrics(path: str) -> None:
    from rlmesh.numpy import Model

    class _Env:
        def __init__(self) -> None:
            from rlmesh import spaces

            self.metadata: dict[str, object] = {}
            self.observation_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype="float32")
            self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype="float32")
            self._step = 0

        def reset(self, *, seed: object = None, options: object = None) -> Any:
            self._step = 0
            return np.zeros(2, np.float32), {}

        def step(self, action: object) -> Any:
            self._step += 1
            return (
                np.zeros(2, np.float32),
                1.0,
                self._step >= 2,
                False,
                {"success": True},
            )

        def close(self) -> None:
            pass

    model = Model(lambda obs: np.zeros(1, np.float32))
    live = Recorder()
    hooks = live.capture(model="m", env="e", task="t", cameras=[])
    if path == "bind":
        ended: list[RunResult] = []
        record = hooks.on_run_end

        def on_run_end(result: RunResult) -> None:
            ended.append(result)
            record(result)

        hooks.on_run_end = on_run_end
        with model.bind(_Env(), hooks=hooks) as binding:
            for seed in (1, 2):
                binding.reset(seed=seed)
                while not binding.done:
                    binding.step()
        (result,) = ended
    else:
        result = model.run(_Env(), seeds=[1, 2], hooks=hooks)
    post_hoc = Recorder()
    post_hoc.add(result, model="m", env="e", task="t")
    captured = live.to_dict()["workloads"][0]["episodes"]
    added = post_hoc.to_dict()["workloads"][0]["episodes"]
    assert captured == added
    assert [e["success"] for e in added] == [True, True]
    assert all(
        e.predict_ms is not None and e.step_ms is not None for e in result.episodes
    )


def test_capture_refuses_the_0_1_session_keyword() -> None:
    with pytest.raises(TypeError, match=r"capture\(\.\.\., binding=\.\.\.\)"):
        Recorder().capture(model="m", env="e", session=object())


@pytest.mark.parametrize("name", ["bundle", "bundle.zip"])
def test_a_saved_result_loads_back_with_its_outcomes(tmp_path: Path, name: str) -> None:
    episodes = (
        EpisodeResult(0, 7, 3, 1.5, True, False, True, 0.25, 2.0, 1.0, 4),
        EpisodeResult(1, 8, 5, 0.0, False, True, False, 0.5, 2.0, 1.0, 5),
    )
    path = RunResult(episodes=episodes).save(tmp_path / name, model="m", env="e")
    (workload,) = json.loads(_result_json(path))["workloads"]
    assert (workload["model"], workload["env"]) == ("m", "e")

    loaded = RunResult.load(path)
    assert loaded.episodes == tuple(
        EpisodeResult(
            e.index,
            e.seed,
            e.steps,
            e.reward,
            e.terminated,
            e.truncated,
            e.success,
            e.duration_s,
        )
        for e in episodes
    )
    assert loaded.success_rate == 0.5


def test_bundles_of_one_model_load_as_one_result_and_report_per_task(
    tmp_path: Path,
) -> None:
    def result(*outcomes: bool, avg: float) -> RunResult:
        return RunResult(
            episodes=tuple(
                EpisodeResult(i, i, 10, 1.0, True, False, ok, 0.5)
                for i, ok in enumerate(outcomes)
            ),
            telemetry=(
                TelemetryRow(
                    "env.step", "env", "rpc.total", "ms", 2, avg, avg, avg, avg
                ),
            ),
        )

    recorder = Recorder()
    recorder.add(
        result(True, False, avg=1.0),
        model="a",
        env="e",
        task="t1",
        config={"suite": "s"},
    )
    recorder.add(
        result(True, avg=4.0), model="a", env="e", task="t2", config={"suite": "s"}
    )
    folder = recorder.export(tmp_path / "runs" / "1")
    zipped = result(False, avg=7.0).save(
        tmp_path / "runs" / "2.zip", model="a", env="e"
    )

    loaded = RunResult.load([folder, zipped])
    assert [e.index for e in loaded.episodes] == [0, 1, 2, 3]
    assert [(r.count, r.avg) for r in loaded.telemetry] == [(6, 4.0)]
    assert RunResult.load(tmp_path / "runs").episodes == loaded.episodes

    (model,) = rlmesh.EvalReport.load(tmp_path / "runs").to_dict()["models"]
    assert [
        (t["suite"], t["task"], t["successes"], t["episodes"]) for t in model["tasks"]
    ] == [
        (None, "e", 0, 1),
        ("s", "t1", 1, 2),
        ("s", "t2", 1, 1),
    ]
    assert model["overall"]["successRate"] == 0.5

    other = Recorder()
    other.add(result(True, avg=1.0), model="b", env="e")
    other.export(tmp_path / "runs" / "3")
    with pytest.raises(ValueError, match="2 models"):
        RunResult.load(tmp_path / "runs")


def _result_json(path: Path) -> str:
    if path.is_dir():
        return (path / "result.json").read_text(encoding="utf-8")
    with zipfile.ZipFile(path) as archive:
        return archive.read("result.json").decode()
