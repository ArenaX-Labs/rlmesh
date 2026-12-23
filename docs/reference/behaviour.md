# Behaviour in 0.2

What RLMesh 0.2 does in every language, beyond the defaults an [edition](../editions/index.md) sets. Each change from 0.1 is named against the sealed [2026.06](../editions/2026.06.md) edition. 2026.06 remains the baseline for anything a section here does not restate.

## Adapter Resolution

The resolver no longer makes a lossy fit between a model's spec and an env's tags silently. Each fit below fails the resolve (and a session's bind) with an adapter-resolution error unless the model spec allows it by name in `allow`:

| Fit                                                                                                             | Allowed by      |
| --------------------------------------------------------------------------------------------------------------- | --------------- |
| Both sides declare a gripper `polarity`, and they differ: the value is reversed into the declared range.        | `flip_gripper`  |
| Both sides declare a delta `unit`, and they differ: the command is rescaled.                                    | `convert_units` |
| A model state input reads the leading `dim` elements of a wider env state field.                                | `select_state`  |
| A model camera input is fed from the env's only camera under another role (a wrist input, a third-person view). | `rebind_camera` |
| A model output no env actuator consumes is discarded.                                                           | `drop_action`   |

Under 2026.06 the state truncation and the dropped output bound silently and the rebound camera bound with a caution; polarity and units were not declared at all. A side that declares no polarity or unit is not checked, and the resolve reports that as an info advisory.

What a resolve tolerated or applied (an allowed fit, a zero-filled optional input) is returned to the caller in `RunResult.advisories` whether the model runs in process or is served, instead of only being logged. On a session the driver asks for them on resolve (`ModelResolve.reads_advisories`) and the model answers them on `ModelResolved.advisories`.

## Action Corrections

`invert` on a continuous actuator reflects the value within its working range, `low + high - value`. The working range is the env actuator's (by default the action space's bounds), else the model's. On a range symmetric about zero, such as `(-1, 1)`, that is negation, as it is with no finite range. A `flip_gripper` polarity reversal reverses the command the same way, in the continuous value, the binary decision and the snap.

A `binary` actuator is decided with `invert` as a sign change and both sides' `threshold` subtracted, as on a symmetric range. With no `threshold`, its split is the working range's middle. It snaps to `-1` and `+1`, or to the env range's ends when that range is not symmetric about zero. A `threshold` that puts the split outside the working range is reported as a `caution` advisory and in `explain()`. [Env tags](../specs/env_tags.v1.md#binary-decisions) gives the steps.

So on a range symmetric about zero every pairing sends what it did under 2026.06, and no `invert` or binary snap sends a value outside an asymmetric env range. `scale` is a plain multiplier: a negative `scale` on a range that is not symmetric can still leave it.

## Rotation Encodings

A rotation conversion between encodings computes in 64-bit floating point; 2026.06 rounded through 32-bit. Reordering a quaternion between `quat_wxyz` and `quat_xyzw` is a permutation of its components that keeps the input's sign and norm, with no canonicalisation to `w ≥ 0`; 2026.06 sent the reorder through a rotation matrix, which could flip the sign. A quaternion produced from any other encoding has the sign the largest-diagonal method gives, as in 2026.06. Both changes can shift trajectories bit-for-bit against 2026.06. A model that needs a canonical quaternion sign declares it in its spec.

## Execution Horizon

The execution horizon `h` (2026.06, Predict) is no longer only the runtime's decision. A model may state it in its spec (`Timing(execution=K)`) or set it in `load()` from its checkpoint, read once after loading, and a served model publishes the loaded value in its describe envelope. The horizon a session runs at is the first of:

1. the `replan_every` the `run` or `bind` caller gives;
2. the value the model set in `load()`;
3. the spec's timing;
4. `1`.

The bounds of `h` are unchanged: `1 ≤ h ≤ 1024`. A declared native chunk must hold `h` actions and the run's `latency` together, because a chunk that comes late starts with the action meant for the tick it starts on.

On a lockstep vector env (more than one lane, no `subset_step`), each lane replays its own chunk, where 2026.06 re-planned every lane when any lane's episode rolled. A lane predicts only when its own buffer drains or its episode ends, and each step sends one action from every lane's buffer, so a lane acts as it would alone. A lane whose episode ends is predicted on its final observation, and the rest of that chunk is dropped when its next episode starts. The same holds under a simulated `latency`.

A single-lane route whose env resets itself (an env, or a lane of a lane endpoint, whose metadata declares `NEXT_STEP`) drops the rest of a chunk, and one still being predicted, when its episode rolls, as 2026.06 specifies, so a new episode's first action is planned on its reset observation.

## Episodes

A run's runtime still mints every episode id, but it no longer hands them to the env to adopt and echo (2026.06, Reset and Step); it attributes each completion to its own ids. The Python remote env clients still add the reserved `episode_ids` info key.

Under `AUTORESET_MODE_NEXT_STEP` the env owns its episodes, so the runtime cannot truncate one. A counted episode that reaches the default step bound without ending now fails the run, naming the lane; under 2026.06 it ran without bound. Where the runtime owns resets, the bound truncates the episode as before.

`AUTORESET_MODE_SAME_STEP` is served to a `RemoteVectorEnv` with Gymnasium's own semantics. A run (`Model.run`, `rlmesh.run`) still refuses it, by name.

In a multi-lane batch, a fatal lane error wins over a recoverable one, and a batch where some lanes failed recoverably while others advanced ends the session, since replaying it would step the advanced lanes twice.

## Seeds

A `base_seed` derives each episode's reset seed from three inputs alone: the base, a seed key and the episode's slot, by FNV-1a masked to `[0, 2**32)` (`crates/rlmesh/conformance/episode_seeds.v1.json` pins it). The key is the environment, never the model or the session; a local run uses the env's id. The slot is the episode's trial ordinal, `trial_index_base` plus its index in the run. So two models given the same base and environment get the same episodes, and shards that split one total between them get the same set. Under 2026.06 the derivation also mixed the session id, which carried the process id, and the lane's reset generation, so two models' episodes never matched.

`RANDOM_SAMPLE` seeds its action sampler with each episode's reset seed, so a seeded run reproduces its actions. An episode without a seed keeps the running stream; under 2026.06 the sampler always drew from OS entropy.

## Gymnasium Results

A `RemoteEnv` or `RemoteVectorEnv` connected to a served Gymnasium env is a Gymnasium env with the served env's own spaces, and `reset`, `step` and `render` return what the env itself returns on the same seeds and actions: types, dtypes, shapes and values. Arrays stay arrays (NumPy, or the torch and JAX clients' tensors), including in `info` and reset `options`. The accepted differences are that a reward is a Python `float` (`float64` per lane for a vector env), a `Discrete` observation is the space's NumPy integer, tuples in `info` arrive as lists, and an env's exception arrives as an `EnvironmentException` that is also its builtin class. Values the wire cannot carry are refused by name, naming their key path, instead of being converted. `python/tests/conformance/test_gym_conformance.py` is the reference for this section.

## Box Shapes

A `Box` has positive dimensions, or none: one of shape `()` holds a single number, as in Gymnasium. A bare number is a member of a `Box` of shape `()` only, and any other member has exactly the space's shape.

## Model Errors

A served model's resolve that cannot pair its spec with the env answers with a `ModelFault` whose code is `ADAPTER_RESOLUTION`, and the driver raises the adapter-resolution error class. Under 2026.06 the same failure was `MODEL_ERROR_CODE_INTERNAL`.

## Conformance Warnings

A lane endpoint reports each conformance warning once per lane, whichever language serves it; a vector env still reports once for all its lanes.

## Process Lanes

This applies to a Python environment served with more than one lane by `python -m rlmesh.serve` or `rlmesh.serve.serve_env`. The last row of the table is the lane default of [edition 2026.12](../editions/2026.12.md#lanes).

`RLMESH_LANE_MODE`, or the `lane_mode` argument of `serve_env`, decides the mode. With neither set, one rule decides:

| Condition                                                      | Lanes run on                                      | Startup line                                                                                                 |
| -------------------------------------------------------------- | ------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| One lane                                                       | This process                                      | None                                                                                                         |
| `RLMESH_LANE_MODE=thread`, with no vectorization mode          | Threads                                           | `RLMesh lanes: N lanes on threads: the lane mode is thread`                                                  |
| `RLMESH_LANE_MODE=process`, and child processes can run        | Child processes                                   | `RLMesh lanes: N lanes in N processes, one per lane`                                                         |
| `RLMESH_LANE_MODE=process`, and they cannot                    | Nothing: the server stops and names the condition | `lane mode process: <condition>`                                                                             |
| Unset or `thread`, with a vectorization mode set               | One vector environment, run as that mode says     | `RLMesh lanes: N lanes as one vector environment: vectorization mode '<mode>' is set`                        |
| Unset, on Windows                                              | Threads                                           | `RLMesh lanes: N lanes on threads: lane processes are not supported on Windows; ...`                         |
| Unset, and a child cannot resolve the target again             | Threads                                           | `RLMesh lanes: N lanes on threads: a child process cannot import <target> by module:qualname ...; ...`       |
| Unset, and the make arguments do not survive a JSON round trip | Threads                                           | `RLMesh lanes: N lanes on threads: its make arguments do not survive JSON, which a child process needs; ...` |
| Unset, and the device is not a string                          | Threads                                           | `RLMesh lanes: N lanes on threads: device <device> is not a string a child process can be given; ...`        |
| Unset, otherwise                                               | Child processes                                   | `RLMesh lanes: N lanes in N processes, one per lane`                                                         |

A child can resolve the target again when it is a class or function importable by `module:qualname`, or, from `python -m rlmesh.serve`, when the `--env` text resolves to it. Every line that falls back to threads ends with the consequence: the lanes share one interpreter, so they run in parallel only while the environment releases the interpreter lock. An endpoint built from environment objects a caller already made (`EnvServer([env, ...])`) always runs its lanes on threads. So do `rlmesh env serve --num-envs` and an environment a sandbox builds from its bootstrap spec.

A factory's `prepare()` runs once in the server, to completion, before any child starts, and then again in each child before its `make()`. So work it leaves on disk, such as a download or a cache, happens once without a race. `prepare()` must be safe to run again, and by several processes at once, because the children run theirs together.

Process lanes serve the same endpoint as thread lanes: the same contract, the same seeds and reset options for each lane, the same `info`, and the same error classes as far as the wire carries them. A child that exits while serving fails the call in progress on its lane, naming the lane and its exit status, and stops the endpoint.
