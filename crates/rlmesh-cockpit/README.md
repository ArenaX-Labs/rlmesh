# rlmesh-cockpit

The cockpit: a native (egui) viewer for one live RLMesh session (protocol v2). It joins as an observer, never a controller, so it adds nothing to the hot loop and can attach late or to a remote robot.

This crate is an internal component of `rlmesh`. The Rust API exposed here is unstable and will have frequent breaking changes.

## Run it

Start a session, for example the [UR10e demo](https://github.com/ArenaX-Labs/rlmesh-examples/tree/main/python/ur10e-mujoco) from a checkout of `rlmesh-examples`, with its host in its own terminal:

```sh
uv run --directory python/ur10e-mujoco run.py robot --seconds 120 --camera off
# session: 127.0.0.1:41000/local/01a15b0a-...      (printed on stderr)
uv run --directory python/ur10e-mujoco run.py policy --address ADDR
```

Then open the cockpit on the printed address:

```sh
rlmesh cockpit 127.0.0.1:41000/local/01a15b0a-...   # from `pip install --pre rlmesh` on a desktop
mise run cockpit -- 127.0.0.1:41000/local/01a15b0a-...   # from this repo
# or: cargo run -p rlmesh-cockpit -- ADDRESS [--id cockpit] [--timeout 10]
```

An address that carries its key (`…#KEY`) is a credential, and the command line is readable by every user of the machine: pass it as `RLMESH_COCKPIT_ADDRESS=ADDR rlmesh cockpit`, or `rlmesh cockpit --address-file FILE`, instead.

`rlmesh cockpit` is in the desktop wheels (Linux x86_64, macOS, Windows); the Linux ARM wheel, for a Pi or a robot's computer, leaves the window out.

`RUST_LOG=rlmesh_cockpit=debug` logs the feed.

The header says whether the host records the session (`REC`, or "recording paused: disk low"). **Pause** scrubs the last minute (up to 512 MB of samples) while the session keeps running underneath; only E-STOP stays on until **Back to live**. **Keep** asks the host to keep its recording of the last 2 minutes as an incident (a host verb, so the cockpit can be on another machine; at most every 5 s).

The **Edges** table says why each robot is or isn't moving: its edge mode and the reason its newest tick gives (`QUEUE_DRY`, `ESTOP_LOCAL`, ...), and the chunks it refused since it attached, by reason (hover for the breakdown; each new refusal is on the timeline too). The header gives the session's mode reason, and **Participants** each link's heartbeat age, jitter and largest gap as the host measures them. All of it comes from the host's signed health message (`host/health`, about once a second).

## Replay a recording

```sh
mise run cockpit -- --replay session.mcap   # the demo's --record file, or any rlmesh Recorder output
mise run cockpit -- --replay ~/.local/share/rlmesh/recordings/rolling/SESSION   # what `rlmesh host` recorded
mise run cockpit -- --replay ~/.local/share/rlmesh/recordings/incidents/SESSION/INCIDENT   # what it kept
```

The same views over a recorded session, with play/pause, speed, previous/next message and a scrub bar instead of the verbs. Scrubbing shows exactly what playing straight through shows (checkpoints every 10 s of session time).

`rlmesh host` keeps an incident by itself on an e-stop, safe mode, a lease preemption or 5 missed edge deadlines within 10 s: the 2 minutes before and 30 s after, under `incidents/SESSION/UNIXMS-LABEL/`, for 14 days or 10 GB in all.

A replay of a file or directory also offers **Open in Rerun** (`rerun` on the PATH), which decodes the recording's protobuf envelopes for a deeper look.

## Export a recording to LeRobot

The `lerobot` package (`pip install 'lerobot[dataset]'`) writes a recording, or a directory of segments such as a kept incident, as a LeRobot dataset of one episode:

```sh
python -m rlmesh.realtime.lerobot ~/.local/share/rlmesh/recordings/incidents/SESSION/INCIDENT ./ur10e-wave --repo-id me/ur10e-wave --task wave --fps 30
```

Each frame holds the newest sample of every stream at its time: `observation.state` is every numeric stream (`--state TOPIC...` to choose), `action` every `_applied` stream (what the edges dispatched) and `observation.images.PATH` every camera, as video.

## Collect a dataset (unreleased)

Collecting is fenced behind the `collect` feature: no release of `rlmesh cockpit` has it. Build the cockpit with it:

```sh
cargo run --release -p rlmesh-cockpit --features collect -- ADDRESS [--record-dir DIR] [--dataset NAME]
```

With the host on this machine, the live bar collects episodes. Type the task and press **Start episode**, then **Success**, **Fail** or **Discard**. Discard drops a bad take. A success or a failure links the host's recording of the take into `collected/DATASET/UNIXMS/`, with an `episode.json` that holds its task, start, end and outcome. `--dataset` names the dataset (default `default`), and `--record-dir` names the host's recordings directory when it is not the default. Nothing purges a collected take.

Export the takes as one LeRobot dataset, an episode per take. Failed takes are left out unless `--include-failed`:

```sh
python -m rlmesh.realtime.lerobot ~/.local/share/rlmesh/recordings/collected/default ./ur10e-sweeps --repo-id me/ur10e-sweeps --fps 30
```

## What it shows

- **Live channels** (left): the robot path tree, each part's kind, latest value (numbers with a 10 s plot, or a camera thumbnail), age since capture and seq gaps. Commandable parts list their `_applied` stream: what the edge dispatched on each tick.
- **Declared vs measured**, each counter kept separate and labelled with its clock:
  - per stream: declared source rate; produced and published (the publisher's own count, from its observer reports); the admitted delivery contracts and the publication plan; unique received here; per second of capture time; each subscriber's seq advance (from its heartbeats); age, freshness bound and losses; `rate_drift` outside `[0.8, 1.25]`.
  - per controller: starts, completions and busy skips per second, other skipped slots by reason (`waiting_for`, `stale_input`, `window_gap`, `no_lease`), inference pending, latency p50/p99, chunks per second, chunk age at receipt and valid coverage remaining (an observer's estimate).
  - per edge: declared and measured control rate (the edge's own tick stamps), deadline misses (a tick more than two control periods late), longest tick gap, edge mode, lease holder, fenced chunks, queue depth, hold and safe behaviour.
  - per participant: clock offset, error bound and RTT, health, heartbeat age.
- **Lease and mode timeline**: lanes of session mode, lease holder and edge mode, and every change derived from consecutive authority snapshots: epochs, mode transitions, leases granted, preempted, rebound, expired, revoked or released, e-stop, bindings and roster.
- **Bindings**: each controller's binding table in its declared layout (entries, input contracts, action grids).
- **Arm / e-stop**: E-STOP is one click and always visible. Arm asks for confirmation. Disarm is offered whenever the protocol allows it. A latched e-stop is cleared at the robot (a local clear); the cockpit says so and then offers disarm and arm.

In a sim slower than real time, "per second" means two things: rates on the cockpit's or publisher's clock are per wall second, "per capture s" is per second of capture time, and in virtual and lockstep modes the header shows session seconds per cockpit second.

## Headless checks

The state is a sans-IO model (`Model::ingest`, `Model::view` with an injected `now_ns`); the UI renders a `View`. `cargo test -p rlmesh-cockpit` runs the model tests and drives the real widgets with egui_kittest, rendering every tab offscreen with wgpu (lavapipe without a GPU) into `target/tmp/cockpit/` (or `$RLMESH_COCKPIT_SNAPSHOTS`). Against a live session:

```sh
RLMESH_COCKPIT_ADDRESS=ADDR RLMESH_COCKPIT_SNAPSHOTS=/tmp/cockpit \
  cargo test -p rlmesh-cockpit --test render -- --ignored live_session
```

## License

Licensed under either of Apache License, Version 2.0 or the MIT license, at your option. See [LICENSE-APACHE](https://github.com/ArenaX-Labs/rlmesh/blob/main/LICENSE-APACHE) and [LICENSE-MIT](https://github.com/ArenaX-Labs/rlmesh/blob/main/LICENSE-MIT).
