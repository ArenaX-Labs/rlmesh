# Running, sessions and results

Part of the [language parity spec](../language-parity.md). Status: Draft —
reviewed round 6.

Owns `rlmesh.run`, `rlmesh.session`, `Model.run`, `Model.session`,
`RemoteModel.session`, `Session`, `RunContext`, `RunHooks`, `RunResult`,
`EpisodeResult`, `TelemetryRow`, `StepEvent`, `Reader`, `FrameSources`,
`View`, `Recorder` and its records, `RANDOM_SAMPLE`, and the `ModelTarget` /
`EnvTarget` inputs (R-27). Python sources: `py/_models/_eval.py`,
`py/_models/base.py`, `py/_models/_read.py`, `py/_models/_view.py`,
`py/_client/_remote_model.py`, `py/recorder/`. Rules (R-n) and decisions (D-n)
are in [rules](rules.md); this file does not restate them.

Linked, not owned: `trial_index` ([Env](env.md)), `Model` itself
([Model](model.md)), `RemoteModel` / sandbox handles ([Remote](remote.md)),
`ObservationRoles`, `Advisory`, input leaves ([Adapters](adapters.md)),
`EnvContract` ([Env](env.md)), `Value`, `InfoDict`, `Metadata`, editions
([Core](core.md)).

## Shape

Run with hooks, drive a session by hand, record a run.

```python
class Progress(rlmesh.RunHooks):
    def on_episode_end(self, result):
        print(result.index, result.reward)

result = model.run(env, episodes=10, hooks=Progress())
print(result.mean_reward)

with model.session(env, view="http:9000") as s:
    obs, info = s.reset(seed=0)
    while not s.done:
        obs, reward, terminated, truncated, info = s.step(s.predict(obs))
    rec = rlmesh.Recorder()
    s.run(episodes=50, hooks=rec.capture(model="smolvla", env="libero"))
    rec.export("results/run.zip")
```

```rust
struct Progress;

impl RunHooks for Progress {
    fn on_episode_end(&mut self, result: &EpisodeResult) -> rlmesh::Result<()> {
        println!("{} {}", result.index, result.reward);
        Ok(())
    }
}

let mut hooks = Progress;
let result = model.run(
    &mut env,
    RunOptions { episodes: Some(10), hooks: Some(&mut hooks), ..Default::default() },
)?;
println!("{}", result.mean_reward());

let mut s = model.session(
    &mut env,
    SessionOptions { view: Some(View::parse("http:9000")?), ..Default::default() },
)?;
let (mut obs, _info) = s.reset(Some(0), None)?;
while !s.done() {
    let action = s.predict(obs.clone())?;
    (obs, ..) = s.step(action)?;
}
let mut rec = Recorder::new(RecorderOptions::default())?;
let mut capture = rec.capture("smolvla", "libero", RecorderCaptureOptions::default())?;
s.run(SessionRunOptions { episodes: Some(50), hooks: Some(&mut *capture), ..Default::default() })?;
rec.export_("results/run.zip", RecorderExportOptions::default())?;
s.close()?;

// A vector env or a factory names its kind (RUN-3).
model.run(EnvTarget::vector(&mut venv), RunOptions::default())?;
```

```cpp
struct Progress : rlmesh::RunHooks {
  void on_episode_end(const rlmesh::EpisodeResult& r) override {
    std::cout << r.index << ' ' << r.reward << '\n';
  }
};

Progress hooks;
auto result = model.run(env, {.episodes = 10, .hooks = &hooks});
std::cout << result.mean_reward() << '\n';

auto s = model.session(env, {.view = rlmesh::View::parse("http:9000")});
auto [obs, info] = s.reset(0);
while (!s.done()) {
  auto [o, reward, terminated, truncated, i] = s.step(s.predict(obs));
  obs = o;
}
rlmesh::Recorder rec;
auto capture = rec.capture("smolvla", "libero");
s.run({.episodes = 50, .hooks = capture.get()});
rec.export_("results/run.zip");
s.close();
```

```c
static RLMeshStatus on_episode_end(void* ud, const RLMeshEpisodeResult* r) {
  printf("%lld %f\n", (long long)r->index, r->reward);
  return RLMESH_OK;
}

RLMeshRunHooksVtable hv = RLMESH_RUN_HOOKS_VTABLE_INIT;
hv.on_episode_end = on_episode_end;
RLMeshRunHooks* hooks = NULL;
rlmesh_run_hooks_new(&hv, NULL, &hooks);

RLMeshRunOptions ro = RLMESH_RUN_OPTIONS_INIT;
ro.has_episodes = true;
ro.episodes = 10;
ro.hooks = hooks;
RLMeshRunResult* result = NULL;
if (rlmesh_model_run(model, rlmesh_env_target(env), &ro, &result) != RLMESH_OK) {
  /* rlmesh_last_error_class(), rlmesh_last_error_message(); result stays NULL */
  rlmesh_run_hooks_free(hooks);
  return 1;
}
printf("%f\n", rlmesh_run_result_mean_reward(result));
rlmesh_run_result_free(result);
rlmesh_run_hooks_free(hooks);
```

## 0.2 behaviour

What 0.2 does here, in every language. Each change from 0.1 is named against the sealed [2026.06](../../editions/2026.06.md) edition. 2026.06 remains the baseline for anything a section here does not restate.

### Execution Horizon

The execution horizon `h` (2026.06, Predict) is no longer only the runtime's decision. A model may state it in its spec (`Timing(execution=K)`) or set it in `load()` from its checkpoint, read once after loading, and a served model publishes the loaded value in its describe envelope. The horizon a session runs at is the first of:

1. the `run`/`bind` caller's explicit value;
2. the value the model set in `load()`;
3. the spec's timing;
4. `1`.

The bounds are unchanged: `1 ≤ h ≤ 1024`, and `h` never exceeds a declared native chunk.

On a lockstep vector env (more than one lane, no `subset_step`), each lane replays its own chunk, where 2026.06 re-planned every lane when any lane's episode rolled. A lane predicts only when its own buffer drains or its episode ends, and each step sends one action from every lane's buffer, so a lane acts as it would alone. A lane whose episode ends is predicted on its final observation, and the rest of that chunk is dropped when its next episode starts. A run that prefetches the next chunk keeps whole-batch replay, so a run refuses a prefetch lead with `h > 1` on such an env.

A single-lane route whose env resets itself (an env, or a lane of a lane endpoint, whose metadata declares `NEXT_STEP`) drops the rest of a chunk, and any prefetched one, when its episode rolls, as 2026.06 specifies, so a new episode's first action is planned on its reset observation.

### Episodes

A run's runtime still mints every episode id, but it no longer hands them to the env to adopt and echo (2026.06, Reset and Step); it attributes each completion to its own ids. The Python remote env clients still add the reserved `episode_ids` info key.

Under `AUTORESET_MODE_NEXT_STEP` the env owns its episodes, so the runtime cannot truncate one. A counted episode that reaches the default step bound without ending now fails the run, naming the env slot; under 2026.06 it ran without bound. Where the runtime owns resets, the bound truncates the episode as before.

`AUTORESET_MODE_SAME_STEP` is served on the Gym door (a lockstep `EnvServer` read by a `RemoteVectorEnv`) with Gymnasium's own semantics. A run (`Model.run`, `rlmesh.run`) still refuses it, by name.

In a multi-lane batch, a fatal lane error wins over a recoverable one, and a batch where some lanes failed recoverably while others advanced ends the session, since replaying it would step the advanced lanes twice.

### Seeds

A `base_seed` derives each episode's reset seed from three inputs alone: the base, a seed key and the episode's slot, by FNV-1a masked to `[0, 2**32)` (`crates/rlmesh/conformance/episode_seeds.v1.json` pins it). The key is the environment, never the model or the session; a local run uses the env's id. The slot is the episode's trial ordinal, `trial_index_base` plus its index in the run. So two models given the same base and environment get the same episodes, and shards that split one total between them get the same set. Under 2026.06 the derivation also mixed the session id, which carried the process id, and the lane's reset generation, so two models' episodes never matched.

`RANDOM_SAMPLE` seeds its action sampler with each episode's reset seed, so a seeded run reproduces its actions. An episode without a seed keeps the running stream; under 2026.06 the sampler always drew from OS entropy.

## Parity table

Rust options structs follow R-6 and R-8; C structs follow R-19 (`struct_size`
first, `RLMESH_<NAME>_INIT`, `_MIN_SIZE`); `cancel` fields are R-18's fenced
token. C++ wraps C one to one (D-2): results are value structs copied out of
the C handles.

### Entry points and targets

| Python                                                   | Rust                                                                                                                                                                                                                                                                                                                                                                           | C                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | C++                                                                                                                                                                                                                                                                                                                                                                         |
| -------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `rlmesh.run(model, env, **opts) -> RunResult`            | `rlmesh::run<'a>(model: impl Into<ModelTarget<'a>>, env: impl Into<EnvTarget<'a>>, options: RunOptions<'_>) -> Result<RunResult>` + `run_async`                                                                                                                                                                                                                                | `RLMeshStatus rlmesh_run(RLMeshModelTarget, RLMeshEnvTarget, const RLMeshRunOptions*, RLMeshRunResult** out)`                                                                                                                                                                                                                                                                                                                                                                         | `RunResult rlmesh::run(ModelTarget, EnvTarget, const RunOptions& = {})`                                                                                                                                                                                                                                                                                                     |
| `Model.run(env_or_address, **opts) -> RunResult`         | `Model::run(&self, env: impl Into<EnvTarget<'_>>, options: RunOptions<'_>) -> Result<RunResult>` + `run_async`                                                                                                                                                                                                                                                                 | `rlmesh_model_run(RLMeshModel*, RLMeshEnvTarget, const RLMeshRunOptions*, RLMeshRunResult** out)`                                                                                                                                                                                                                                                                                                                                                                                     | `RunResult Model::run(EnvTarget, const RunOptions& = {})`                                                                                                                                                                                                                                                                                                                   |
| `rlmesh.session(model, env, **opts) -> Session`          | `rlmesh::session<'a>(model: impl Into<ModelTarget<'a>>, env: impl Into<EnvTarget<'a>>, options: SessionOptions) -> Result<Session<'a>>` + `session_async`                                                                                                                                                                                                                      | `rlmesh_session_new(RLMeshModelTarget, RLMeshEnvTarget, const RLMeshSessionOptions*, RLMeshSession** out)` (D-6)                                                                                                                                                                                                                                                                                                                                                                      | `Session rlmesh::session(ModelTarget, EnvTarget, const SessionOptions& = {})`                                                                                                                                                                                                                                                                                               |
| `Model.session(env_or_address, **opts)`                  | `Model::session<'a>(&'a self, env: impl Into<EnvTarget<'a>>, options: SessionOptions) -> Result<Session<'a>>` + `session_async`                                                                                                                                                                                                                                                | `rlmesh_model_session(RLMeshModel*, RLMeshEnvTarget, const RLMeshSessionOptions*, RLMeshSession** out)`                                                                                                                                                                                                                                                                                                                                                                               | `Session Model::session(EnvTarget, const SessionOptions& = {})`                                                                                                                                                                                                                                                                                                             |
| `RemoteModel.session(env, **opts)`                       | `RemoteModel::session<'a>(&'a self, env: impl Into<EnvTarget<'a>>, options: SessionOptions) -> Result<Session<'a>>` + `session_async`                                                                                                                                                                                                                                          | `rlmesh_remote_model_session(const RLMeshRemoteModel*, RLMeshEnvTarget, const RLMeshSessionOptions*, RLMeshSession** out)`                                                                                                                                                                                                                                                                                                                                                            | `Session RemoteModel::session(EnvTarget, const SessionOptions& = {}) const`                                                                                                                                                                                                                                                                                                 |
| model argument (`Model`, served handle, `RANDOM_SAMPLE`) | `ModelTarget<'a>` (RUN-26): `From<&'a Model>`, `From<&'a RemoteModel>`, `From<RandomSample>`; sandbox models deferred with Remote's sandbox clients                                                                                                                                                                                                                            | `RLMeshModelTarget` by value (RUN-27): `RLMeshModelTarget rlmesh_model_target(RLMeshModel*)`, `RLMeshModelTarget rlmesh_remote_model_target(const RLMeshRemoteModel*)`, `RLMESH_RANDOM_SAMPLE`; sandbox deferred                                                                                                                                                                                                                                                                      | `ModelTarget`, implicit from `Model&`, `const RemoteModel&`, `RandomSample`; sandbox deferred                                                                                                                                                                                                                                                                               |
| env argument (`rlmesh.types.EnvTarget`)                  | `EnvTarget<'a>` (RUN-3, RUN-26): `From<&str>`, `From<String>`, `From<&'a EnvServer>`, `From<&'a mut RemoteEnv>`, `From<&'a mut RemoteVectorEnv>`, `From<&'a mut E> where E: Env + Send`; `EnvTarget::vector(env: &'a mut (impl VectorEnv + Send)) -> EnvTarget<'a>`, `EnvTarget::factory<F: EnvFactory + Send>(factory: &'a mut F) -> EnvTarget<'a>`; sandbox handles deferred | `RLMeshEnvTarget` by value (RUN-27): `RLMeshEnvTarget rlmesh_address_target(const char*)` (borrowed until the consuming call returns), `rlmesh_env_server_target(const RLMeshEnvServer*)`, `rlmesh_remote_env_target(RLMeshRemoteEnv*)`, `rlmesh_remote_vector_env_target(RLMeshRemoteVectorEnv*)`, `rlmesh_env_target(RLMeshEnv*)`, `rlmesh_vector_env_target(RLMeshVectorEnv*)`, `rlmesh_env_factory_target(RLMeshEnvFactory*)`, each returning `RLMeshEnvTarget`; sandbox deferred | `EnvTarget`, non-explicit constructors from `const char*`, `const std::string&` and `std::string_view` (each stores a `std::string` copy and passes its `c_str()`, so a literal or a `std::string` converts in one step), `const EnvServer&`, `RemoteEnv&`, `RemoteVectorEnv&`, `Env&`, `VectorEnv&`, `EnvFactoryBase&` (Env's non-template base, ENV-20); sandbox deferred |
| `RANDOM_SAMPLE`                                          | `pub const RANDOM_SAMPLE: RandomSample` (`RandomSample` is a unit struct: `Clone`, `Copy`, `Debug`, `Display` = `RANDOM_SAMPLE`)                                                                                                                                                                                                                                               | `RLMESH_RANDOM_SAMPLE` (an `RLMeshModelTarget` value; nothing to free); no `_repr`: it is not a handle                                                                                                                                                                                                                                                                                                                                                                                | `inline constexpr RandomSample RANDOM_SAMPLE{}`; `operator<<` / `to_string()` = `RANDOM_SAMPLE`                                                                                                                                                                                                                                                                             |
| `rlmesh.types.EnvTarget`, `LocalEnvTarget`, `ViewArg`    | n/a (R-24 typing protocols); `EnvTarget`, `Option<View>` are the counterparts                                                                                                                                                                                                                                                                                                  | n/a                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | n/a                                                                                                                                                                                                                                                                                                                                                                         |
| `trial_index(options, *, lane=None)`                     | see [Env](env.md)                                                                                                                                                                                                                                                                                                                                                              | see Env                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | see Env                                                                                                                                                                                                                                                                                                                                                                     |

`RANDOM_SAMPLE` is accepted only by `run` and `session`, the two calls whose
Python signature has a `model` parameter (`py/_models/base.py:1679,1779`); the
methods (`Model.run`, `Model.session`, `RemoteModel.session`) have a receiver,
not a model argument, so they cannot receive it natively either. Its repr is
Python's `RANDOM_SAMPLE` (`py/_models/_coerce.py:18-19`, R-10).

### `RunOptions` (`rlmesh.run`, `Model.run`)

Fields follow `rlmesh.run`'s keyword order, except that `episodes` precedes
`seeds` (RUN-2).

| Python keyword             | Rust field                            | C field                                                              | C++ field                                                   |
| -------------------------- | ------------------------------------- | -------------------------------------------------------------------- | ----------------------------------------------------------- |
| `episodes=None`            | `episodes: Option<u64>`               | `bool has_episodes; uint64_t episodes;`                              | `std::optional<uint64_t> episodes;`                         |
| `seeds=None`               | `seeds: Option<Vec<i64>>`             | `const int64_t* seeds; size_t seeds_len;` (R-13)                     | `OptionalList<int64_t> seeds;`                              |
| `max_episode_steps=None`   | `max_episode_steps: Option<u64>`      | `bool has_max_episode_steps; uint64_t max_episode_steps;`            | `std::optional<uint64_t> max_episode_steps;`                |
| `max_episode_seconds=None` | `max_episode: Option<Duration>`       | `bool has_max_episode_seconds; double max_episode_seconds;`          | `std::optional<std::chrono::duration<double>> max_episode;` |
| `hooks=None`               | `hooks: Option<&'h mut dyn RunHooks>` | `RLMeshRunHooks* hooks;` (borrowed for the call)                     | `RunHooks* hooks = nullptr;`                                |
| `instruction=None`         | `instruction: Option<String>`         | `const char* instruction;`                                           | `std::optional<std::string> instruction;`                   |
| `close_env=False`          | `close_env: bool`                     | `bool close_env;`                                                    | `bool close_env = false;`                                   |
| `trust_entrypoints=None`   | `trust_entrypoints: Option<bool>`     | `bool has_trust_entrypoints; bool trust_entrypoints;`                | `std::optional<bool> trust_entrypoints;`                    |
| `execution_horizon=1`      | `execution_horizon: u32` (1)          | `uint32_t execution_horizon;` (INIT 1)                               | `uint32_t execution_horizon = 1;`                           |
| `prefetch_lead=0`          | `prefetch_lead: u64`                  | `uint64_t prefetch_lead;`                                            | `uint64_t prefetch_lead = 0;`                               |
| `view=None` (`rlmesh.run`) | `view: Option<View>`                  | `const RLMeshView* view;` (copied)                                   | `std::optional<View> view;`                                 |
| `workflow_edition=None`    | `workflow_edition: Option<String>`    | `const char* workflow_edition;`                                      | `std::optional<std::string> workflow_edition;`              |
| `trial_index_base=0`       | `trial_index_base: u64`               | `uint64_t trial_index_base;`                                         | `uint64_t trial_index_base = 0;`                            |
| (KeyboardInterrupt, R-18)  | `cancel: Option<ext::CancelToken>`    | `RLMeshExtCancelToken* cancel;` (NULL = none, borrowed for the call) | `std::optional<ext::CancelToken> cancel;`                   |

`execution_horizon` is `u32` because Python bounds it to 1..=1024
(`py/_models/_eval.py:775-781`). `prefetch_lead` is a `u64` count (R-5) and
fails with ValueError above `u32::MAX`, the runtime's bound
(`crates/rlmesh/src/run/runtime/driver.rs:288`; RUN-P1). `max_episode_steps` is a
`u64` count (R-5) and fails with ValueError above `i64::MAX`, the runtime's
`Option<i64>` bound (`crates/rlmesh/src/run/runtime/spec.rs:192`; RUN-5, RUN-P1),
on both loops. `Model.run` has no `view` keyword in Python;
the shared struct carries it and a local `Model` refuses a set `view` with
TypeError, as `rlmesh.run` does (`py/_models/base.py:1780-1784`; RUN-4).
`True` is `Some(View::default())`; `False` and `None` are `None` (C NULL,
C++ `std::nullopt`; `py/_models/_view.py:164-165`); a string is `View::parse`
(C `rlmesh_view_parse`, C++ `View::parse`). So `rlmesh.run(local_model, env,
view=False)` is accepted, as None is, in every language (RUN-P9).

`max_episode_seconds` crosses C as a `double` (C++ passes its
`duration<double>`'s count). NaN and `<= 0` fail with ValueError (RUN-5,
RUN-P2). `+inf` means no cap and maps to Rust `None`, so a `NEXT_STEP` env
accepts it as it accepts None, in Python too (RUN-P13). A finite value too large
for `Duration` (`Duration::try_from_secs_f64` fails) saturates to
`Duration::MAX`, so it also never fires, as Python's comparison never does. The
same saturation applies to a finite `View` hold in seconds (C `hold_seconds`
with `hold == RLMESH_VIEW_HOLD_SECONDS`, C++ `hold`'s duration alternative),
whose `+inf`, NaN and negative values fail with ValueError at `validate()` and
at the consuming call, because Python requires a finite hold `>= 0`
(`py/_models/_view.py:147-153`). Rust `ViewHold::For(Duration)` cannot be
negative.

`cancel` (R-18) on `SessionOptions` belongs to the session: C
`RLMeshSessionOptions.cancel` is retained (a new token reference, released at
`rlmesh_session_free`) at creation, and Rust / C++ keep their shared copy.
`cancel_handle()` returns that token, or, when none was given, a token the
session made at creation; it is the same token on every call, and it applies
to every session call (`reset`, `predict`, `step`, `run`, `close`, and the
members that connect). A `cancel` on `SessionRunOptions` or `RunOptions` is
borrowed for that call and applies to it as well: a `cancel()` on either
token fails the call. A `run` / `rlmesh.run` that builds its own session has
only its `RunOptions.cancel`.

### `SessionOptions` and `SessionRunOptions`

| Python                                                                                                                 | Rust                                                                                                                                                                                                                 | C                                                                                                                 | C++                                     |
| ---------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- | --------------------------------------- |
| `session` keywords: `instruction`, `close_env`, `trust_entrypoints`, `execution_horizon=1`, `view`, `workflow_edition` | `SessionOptions { instruction, close_env, trust_entrypoints, execution_horizon, view, workflow_edition, cancel }`, types as in `RunOptions` (C++ `cancel` is `std::optional<ext::CancelToken>` in all three structs) | `RLMeshSessionOptions` + `RLMESH_SESSION_OPTIONS_INIT`; strings and view copied and `cancel` retained at creation | `struct SessionOptions`, same fields    |
| `Session.run` keywords: `seeds`, `episodes`, `max_episode_steps`, `max_episode_seconds`, `hooks`, `trial_index_base=0` | `SessionRunOptions<'h> { episodes, seeds, max_episode_steps, max_episode, hooks, trial_index_base, cancel }`                                                                                                         | `RLMeshSessionRunOptions` + `RLMESH_SESSION_RUN_OPTIONS_INIT`                                                     | `struct SessionRunOptions`, same fields |

### `Session`

| Python                                  | Rust                                                                                                 | C                                                                                                                                                                               | C++                                                                                                            |
| --------------------------------------- | ---------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| `Session` (not constructible)           | `Session<'a>`, move-only (R-11, R-17)                                                                | `RLMeshSession*`                                                                                                                                                                | `Session`, move-only                                                                                           |
| `reset(*, seed=None, trial_index=None)` | `reset(&mut self, seed: Option<i64>, trial_index: Option<i64>) -> Result<(Value, InfoDict)>` (R-7.1) | `rlmesh_session_reset(RLMeshSession*, const int64_t* seed, const int64_t* trial_index, RLMeshValue** out_observation, RLMeshValue** out_info)`                                  | `std::tuple<Value, InfoDict> reset(std::optional<int64_t> seed = {}, std::optional<int64_t> trial_index = {})` |
| `predict(observation)`                  | `predict(&mut self, observation: Value) -> Result<Value>`                                            | `rlmesh_session_predict(RLMeshSession*, const RLMeshValue*, RLMeshValue** out_action)`                                                                                          | `Value predict(const Value&)`                                                                                  |
| `step(action)`                          | `step(&mut self, action: Value) -> Result<(Value, f64, bool, bool, InfoDict)>` (R-15)                | `rlmesh_session_step(RLMeshSession*, const RLMeshValue*, RLMeshValue** out_observation, double* out_reward, bool* out_terminated, bool* out_truncated, RLMeshValue** out_info)` | `std::tuple<Value, double, bool, bool, InfoDict> step(const Value&)`                                           |
| `run(**opts) -> RunResult`              | `run(&mut self, options: SessionRunOptions<'_>) -> Result<RunResult>`                                | `rlmesh_session_run(RLMeshSession*, const RLMeshSessionRunOptions*, RLMeshRunResult** out)`                                                                                     | `RunResult run(const SessionRunOptions& = {})`                                                                 |
| `done` (property)                       | `done(&self) -> bool`                                                                                | `RLMeshStatus rlmesh_session_done(const RLMeshSession*, bool* out)` (fails only from its own hooks, RUN-28)                                                                     | `bool done() const` (throws only from its own hooks, RUN-28)                                                   |
| `contract` (property, connects)         | `contract(&mut self) -> Result<&EnvContract>`                                                        | `rlmesh_session_contract(RLMeshSession*, RLMeshEnvContract** out)` (new reference)                                                                                              | `specs::EnvContract contract()`                                                                                |
| `num_envs` (property)                   | `num_envs(&mut self) -> Result<u64>`                                                                 | `rlmesh_session_num_envs(RLMeshSession*, uint64_t* out)`                                                                                                                        | `uint64_t num_envs()`                                                                                          |
| `frame_sources()`                       | `frame_sources(&mut self) -> Result<FrameSources<'_>>`                                               | `rlmesh_session_frame_sources(RLMeshSession*, RLMeshFrameSources** out)`                                                                                                        | `FrameSources frame_sources()`                                                                                 |
| `reader(*items)`                        | `reader(&mut self, items: &[ReadItem]) -> Result<Reader>`                                            | `rlmesh_session_reader(RLMeshSession*, const RLMeshReadItem* const* items, size_t items_len, RLMeshReader** out)`                                                               | `Reader reader(const std::vector<ReadItem>& items)`                                                            |
| `read(observation, item)`               | `read(&mut self, observation: &Value, item: impl Into<ReadItem>) -> Result<Value>`                   | `rlmesh_session_read(RLMeshSession*, const RLMeshValue*, const RLMeshReadItem*, RLMeshValue** out)`                                                                             | `Value read(const Value&, const ReadItem&)`                                                                    |
| `observation_roles()`                   | `observation_roles(&mut self) -> Result<adapters::ObservationRoles>`                                 | `rlmesh_session_observation_roles(RLMeshSession*, RLMeshObservationRoles* out)` (Adapters' form)                                                                                | `adapters::ObservationRoles observation_roles()`                                                               |
| `selected_workflow_edition` (property)  | `selected_workflow_edition(&mut self) -> Result<String>`                                             | `rlmesh_session_selected_workflow_edition(RLMeshSession*, RLMeshBytes* out)`                                                                                                    | `std::string selected_workflow_edition()`                                                                      |
| `close()`, `__enter__` / `__exit__`     | `close(&mut self) -> Result<()>`; `Drop` (R-17)                                                      | `rlmesh_session_close(RLMeshSession*)`; `rlmesh_session_free`                                                                                                                   | `void close()`; `~Session() noexcept`                                                                          |
| — (a session is a `RunContext`)         | `run_context(&mut self) -> Result<Arc<dyn RunContext>>` (connects)                                   | `rlmesh_session_run_context(RLMeshSession*, RLMeshRunContext** out)`                                                                                                            | `std::shared_ptr<RunContext> run_context()`                                                                    |
| — (KeyboardInterrupt, R-18)             | `cancel_handle(&self) -> ext::CancelToken`                                                           | `rlmesh_session_cancel_handle(const RLMeshSession*, RLMeshExtCancelToken** out)` (new reference)                                                                                | `ext::CancelToken cancel_handle() const`                                                                       |

Every Rust method that performs I/O has an `_async` twin (R-16): `reset`,
`predict`, `step`, `run`, `close`, `contract`, `num_envs`, `frame_sources`,
`reader`, `read`, `observation_roles`, `selected_workflow_edition`,
`run_context`. `done` and `cancel_handle` have none.

### `RunContext`

| Python                    | Rust                                                                    | C                                                                                                                                                         | C++                                                                  |
| ------------------------- | ----------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------- |
| `RunContext` (Protocol)   | `trait RunContext: Send + Sync`, shared as `Arc<dyn RunContext>` (R-12) | `RLMeshRunContext*`: library-made, or `rlmesh_run_context_new(const RLMeshRunContextVtable*, void* user_data, RLMeshRunContext** out)`; `_clone`, `_free` | abstract `class RunContext`, shared as `std::shared_ptr<RunContext>` |
| `contract` (property)     | `contract(&self) -> Result<Option<EnvContract>>`                        | `RLMeshStatus rlmesh_run_context_contract(const RLMeshRunContext*, RLMeshEnvContract** out)` (NULL, `RLMESH_OK` = None; new reference)                    | `std::optional<specs::EnvContract> contract() const`                 |
| `num_envs` (property)     | `num_envs(&self) -> Result<u64>`                                        | `RLMeshStatus rlmesh_run_context_num_envs(const RLMeshRunContext*, uint64_t* out)`                                                                        | `uint64_t num_envs() const`                                          |
| `read(observation, item)` | `read(&self, observation: &Value, item: &ReadItem) -> Result<Value>`    | `rlmesh_run_context_read(const RLMeshRunContext*, const RLMeshValue*, const RLMeshReadItem*, RLMeshValue** out)`                                          | `Value read(const Value&, const ReadItem&) const`                    |
| `frame_sources()`         | `frame_sources(&self) -> Result<FrameSources<'_>>`                      | `rlmesh_run_context_frame_sources(const RLMeshRunContext*, RLMeshFrameSources** out)`                                                                     | `FrameSources frame_sources() const`                                 |

`contract` and `num_envs` are fallible because Python's properties may raise
and an authored context's slot can fail; a library context's fail only once
its session has closed (RuntimeError, RUN-7), and a pre-connect context
answers RUN-6's values. The vtable is an
R-19 input vtable:

```c
typedef struct RLMeshRunContextVtable {
  size_t struct_size;
  RLMeshStatus (*contract)(void* user_data, RLMeshEnvContract** out);  /* *out NULL = None; caller owns */
  RLMeshStatus (*num_envs)(void* user_data, uint64_t* out);
  RLMeshStatus (*read)(void* user_data, const RLMeshValue* observation,
                       const RLMeshReadItem* item, RLMeshValue** out);
  RLMeshStatus (*frame_sources)(void* user_data, RLMeshFrameSources** out);
  void (*free_user_data)(void* user_data);                              /* NULL = none (R-20) */
} RLMeshRunContextVtable;
```

Python's `RunContext` is a Protocol with no defaults, so every member slot is
required: `rlmesh_run_context_new` refuses a NULL member slot with
`RLMESH_ERR_INVALID_ARGUMENT`. Slot errors follow R-12 (`RLMeshException`
from `rlmesh_callback_set_error`, any class from
`rlmesh_callback_set_error_class`). A context passed to a hook is borrowed for
the call; keep it with `_clone` (C) or the `Arc` / `shared_ptr` (RUN-7).
`RLMeshRunContext* rlmesh_run_context_clone(const RLMeshRunContext*)` returns a
new shared reference (as `rlmesh_value_clone`); `void
rlmesh_run_context_free(RLMeshRunContext*)` releases one. Every other C function and field in
this file that borrows a context takes `const RLMeshRunContext*`.

### `RunHooks`

| Python                               | Rust (`trait RunHooks: Send`, no-op defaults)                                   | C (`RLMeshRunHooksVtable` slot; NULL = no-op)                                                 | C++ (`class RunHooks`, virtual no-ops)                                        |
| ------------------------------------ | ------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| `on_run_start(context)`              | `fn on_run_start(&mut self, context: Arc<dyn RunContext>) -> Result<()>`        | `RLMeshStatus (*on_run_start)(void*, const RLMeshRunContext*)`                                | `virtual void on_run_start(std::shared_ptr<RunContext>)`                      |
| `on_episode_start(*, episode, seed)` | `fn on_episode_start(&mut self, episode: i64, seed: Option<i64>) -> Result<()>` | `RLMeshStatus (*on_episode_start)(void*, int64_t episode, const int64_t* seed)`               | `virtual void on_episode_start(int64_t episode, std::optional<int64_t> seed)` |
| `on_step(event)`                     | `fn on_step(&mut self, event: &StepEvent) -> Result<()>`                        | `RLMeshStatus (*on_step)(void*, const RLMeshStepEvent*)`                                      | `virtual void on_step(const StepEvent&)`                                      |
| `on_episode_end(result)`             | `fn on_episode_end(&mut self, result: &EpisodeResult) -> Result<()>`            | `RLMeshStatus (*on_episode_end)(void*, const RLMeshEpisodeResult*)`                           | `virtual void on_episode_end(const EpisodeResult&)`                           |
| `on_run_end(result)`                 | `fn on_run_end(&mut self, result: &RunResult) -> Result<()>`                    | `RLMeshStatus (*on_run_end)(void*, const RLMeshRunResult*)`                                   | `virtual void on_run_end(const RunResult&)`                                   |
| hooks object, called by hand         | any `impl RunHooks`                                                             | `rlmesh_run_hooks_new`, `_free` and one `rlmesh_run_hooks_on_<name>` per hook (C block below) | a `RunHooks` object                                                           |

Python's Experimental `transform_observation(observation, *, episode, step)`
and `transform_action(action, *, episode, step)` replace one lane's
observation before the model sees it and its action before the env receives it
(`None` keeps it), once per env step and on `run` only. Rust carries them to
the run as `#[doc(hidden)]` `RunHooks` binding plumbing (R-25), with the
runtime's batch-aware `RuntimeHooks::transform_*` underneath; C and C++ have
no counterpart in v0.2.

```c
typedef struct RLMeshRunHooksVtable {
  size_t struct_size;
  RLMeshStatus (*on_run_start)(void* user_data, const RLMeshRunContext* context);
  RLMeshStatus (*on_episode_start)(void* user_data, int64_t episode, const int64_t* seed);  /* NULL seed = None */
  RLMeshStatus (*on_step)(void* user_data, const RLMeshStepEvent* event);
  RLMeshStatus (*on_episode_end)(void* user_data, const RLMeshEpisodeResult* result);
  RLMeshStatus (*on_run_end)(void* user_data, const RLMeshRunResult* result);
  void (*free_user_data)(void* user_data);                              /* NULL = none (R-20) */
} RLMeshRunHooksVtable;                 /* RLMESH_RUN_HOOKS_VTABLE_INIT: every slot NULL */

RLMeshStatus rlmesh_run_hooks_new(const RLMeshRunHooksVtable* vtable, void* user_data,
                                  RLMeshRunHooks** out);   /* vtable copied */
RLMeshStatus rlmesh_run_hooks_on_run_start(RLMeshRunHooks*, const RLMeshRunContext* context);
RLMeshStatus rlmesh_run_hooks_on_episode_start(RLMeshRunHooks*, int64_t episode,
                                               const int64_t* seed /* NULL = None */);
RLMeshStatus rlmesh_run_hooks_on_step(RLMeshRunHooks*, const RLMeshStepEvent* event);
RLMeshStatus rlmesh_run_hooks_on_episode_end(RLMeshRunHooks*, const RLMeshEpisodeResult* result);
RLMeshStatus rlmesh_run_hooks_on_run_end(RLMeshRunHooks*, const RLMeshRunResult* result);
void rlmesh_run_hooks_free(RLMeshRunHooks*);
```

Hook slots are optional (NULL is Python's no-op default), unlike
`RLMeshRunContextVtable`'s. The `rlmesh_run_hooks_on_*` calls run the slot (or
the library hooks, for a `rlmesh_recorder_capture` handle) and return its
status; a NULL `context`, `event` or `result` fails with
`RLMESH_ERR_INVALID_ARGUMENT`, since the Rust parameters are not optional.
Every pointer a slot receives is borrowed for that call: the
`const RLMeshEpisodeResult*` (copy the struct to keep it), and the
`const RLMeshRunResult*` of `on_run_end`, which a hook keeps, as Python's
hook may keep its `RunResult`, with `rlmesh_run_result_clone` (a new shared
reference to the immutable value, released by `rlmesh_run_result_free`).

Hook errors follow R-12: Rust returns the author's `Error`; C fails with the
class the hook set, `RLMeshException` from `rlmesh_callback_set_error` (a run
hook is an "other" callback kind) or any R-21 class from
`rlmesh_callback_set_error_class`; C++ rethrows the captured
exception.

### Results

| Python                                                                                                                                      | Rust                                                                                                                                                                                                                                                                                                                             | C                                                                                                                                                                                                                                                                                             | C++                                                             |
| ------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------- |
| `RunResult(episodes=(), telemetry=(), advisories=())`                                                                                       | `struct RunResult { pub episodes: Vec<EpisodeResult>, pub telemetry: Vec<TelemetryRow>, pub advisories: Vec<adapters::Advisory> }`, `Clone`, `Debug`, `Default`, `PartialEq`, `Display`                                                                                                                                          | opaque immutable `RLMeshRunResult*`, shareable across threads; `rlmesh_run_result_new(const RLMeshRunResultOptions* /* NULL = INIT */, RLMeshRunResult** out)` (every field defaults, R-6; C block below), `rlmesh_run_result_clone` (new shared reference, as `rlmesh_value_clone`), `_free` | `struct RunResult` with the three `std::vector` fields          |
| `.episodes` / `.telemetry` / `.advisories`                                                                                                  | fields                                                                                                                                                                                                                                                                                                                           | `rlmesh_run_result_episodes_len` / `_get`, `_telemetry_len` / `_get`, `_advisories_len` / `_get` (C block below; advisories in Adapters' out-struct form)                                                                                                                                     | fields                                                          |
| `.num_episodes` / `.total_steps` / `.mean_reward`                                                                                           | `num_episodes() -> usize`, `total_steps() -> i64`, `mean_reward() -> f64`                                                                                                                                                                                                                                                        | `rlmesh_run_result_num_episodes`, `_total_steps`, `_mean_reward` (C block below)                                                                                                                                                                                                              | same-named `const` methods                                      |
| `.success_rate`                                                                                                                             | `success_rate() -> Option<f64>`                                                                                                                                                                                                                                                                                                  | `bool rlmesh_run_result_success_rate(const RLMeshRunResult*, double* out)` (false = None)                                                                                                                                                                                                     | `std::optional<double> success_rate() const`                    |
| `.format_telemetry()`                                                                                                                       | `format_telemetry(&self) -> String`                                                                                                                                                                                                                                                                                              | `rlmesh_run_result_format_telemetry(const RLMeshRunResult*, RLMeshBytes* out)`                                                                                                                                                                                                                | `std::string format_telemetry() const`                          |
| `__repr__`, `__eq__`                                                                                                                        | `Display` (Python's text), `Debug`, `PartialEq`                                                                                                                                                                                                                                                                                  | `rlmesh_run_result_repr`, `rlmesh_run_result_equals` (handle form, R-10)                                                                                                                                                                                                                      | `operator<<`, `to_string()`, `operator==`                       |
| `EpisodeResult(index, seed, steps, reward, terminated, truncated, success=None, duration_s=0.0, predict_ms=None, step_ms=None, trial=None)` | `struct EpisodeResult { pub index: i64, pub seed: Option<i64>, pub steps: i64, pub reward: f64, pub terminated: bool, pub truncated: bool, pub success: Option<bool>, pub duration_s: f64, pub predict_ms: Option<f64>, pub step_ms: Option<f64>, pub trial: Option<i64> }`, `Clone`, `Debug`, `Default`, `PartialEq`, `Display` | `RLMeshEpisodeResult` (below) + `RLMESH_EPISODE_RESULT_INIT`; `rlmesh_episode_result_repr`, `_equals` (status form, R-10, ADP-29; C block below)                                                                                                                                              | `struct EpisodeResult`, `std::optional` for the optional fields |
| `TelemetryRow(op, component, metric, unit, count, avg, p50, p95, p99)`                                                                      | `struct TelemetryRow { pub op: String, pub component: String, pub metric: String, pub unit: String, pub count: i64, pub avg: f64, pub p50: f64, pub p95: f64, pub p99: f64 }`, `Clone`, `Debug`, `PartialEq`, `Display`                                                                                                          | immutable value handle `RLMeshTelemetryRow*`: `rlmesh_telemetry_row_new` with every field positional (none defaults), one accessor per field, `_repr`, `_equals` (handle form), `_free` (C block below)                                                                                       | `struct TelemetryRow`, same fields                              |

Every value struct in this file (results, `View`, the recorder records)
derives `Clone`, `Debug` and `PartialEq` and implements `Display` with
Python's `repr` text (R-10, R-11); none implements `Hash`, because each has a
float field (`FrameSources`, which has none, does; below). `StepEvent` derives only `Clone`: its `read` (`ReadFn`) has no
`Debug` or `PartialEq`, so it implements `Debug` (printing `read` as
`<function>`) and `PartialEq` (`read` by `Arc::ptr_eq`) by hand, plus
`Display`; `FrameSources` is the other manual case (below). Integer fields are `i64`: the dataclasses validate nothing (R-5). Field names
and units are Python's: `duration_s` seconds, `predict_ms` / `step_ms`
milliseconds, all `f64` (RUN-10).

```c
typedef struct RLMeshEpisodeResult {
  size_t struct_size;
  int64_t index;
  bool has_seed;        int64_t seed;
  int64_t steps;
  double reward;
  bool terminated;
  bool truncated;
  bool has_success;     bool success;
  double duration_s;
  bool has_predict_ms;  double predict_ms;
  bool has_step_ms;     double step_ms;
  bool has_trial;       int64_t trial;
} RLMeshEpisodeResult;
/* RLMESH_EPISODE_RESULT_INIT: {sizeof(RLMeshEpisodeResult), 0, false, 0, 0, 0.0, false, false,
   false, false, 0.0, false, 0.0, false, 0.0, false, 0} */

RLMeshStatus rlmesh_episode_result_equals(const RLMeshEpisodeResult* a, const RLMeshEpisodeResult* b,
                                          bool* out);   /* status form (R-10, ADP-29) */
RLMeshStatus rlmesh_episode_result_repr(const RLMeshEpisodeResult*, RLMeshBytes* out);

typedef struct RLMeshRunResultOptions {
  size_t struct_size;
  const RLMeshEpisodeResult* const* episodes;  size_t episodes_len;    /* R-19 inputs */
  const RLMeshTelemetryRow* const* telemetry;  size_t telemetry_len;   /* handles, retained */
  const RLMeshAdvisory* const* advisories;     size_t advisories_len;  /* Adapters' inputs */
} RLMeshRunResultOptions;  /* RLMESH_RUN_RESULT_OPTIONS_INIT: {sizeof(RLMeshRunResultOptions), NULL, 0, NULL, 0, NULL, 0} */

RLMeshStatus rlmesh_run_result_new(const RLMeshRunResultOptions* options /* NULL = INIT */,
                                   RLMeshRunResult** out);
RLMeshRunResult* rlmesh_run_result_clone(const RLMeshRunResult*);   /* NULL -> NULL */
size_t rlmesh_run_result_episodes_len(const RLMeshRunResult*);      /* NULL -> 0 */
RLMeshStatus rlmesh_run_result_episodes_get(const RLMeshRunResult*, size_t i,
                                            RLMeshEpisodeResult* out);   /* R-19 out-struct */
size_t rlmesh_run_result_telemetry_len(const RLMeshRunResult*);
RLMeshStatus rlmesh_run_result_telemetry_get(const RLMeshRunResult*, size_t i,
                                             RLMeshTelemetryRow** out);  /* new handle */
size_t rlmesh_run_result_advisories_len(const RLMeshRunResult*);
RLMeshStatus rlmesh_run_result_advisories_get(const RLMeshRunResult*, size_t i,
                                              RLMeshAdvisory* out);      /* Adapters' out-struct */
size_t rlmesh_run_result_num_episodes(const RLMeshRunResult*);
int64_t rlmesh_run_result_total_steps(const RLMeshRunResult*);
double rlmesh_run_result_mean_reward(const RLMeshRunResult*);
bool rlmesh_run_result_success_rate(const RLMeshRunResult*, double* out);   /* false = None */
RLMeshStatus rlmesh_run_result_format_telemetry(const RLMeshRunResult*, RLMeshBytes* out);
RLMeshStatus rlmesh_run_result_repr(const RLMeshRunResult*, RLMeshBytes* out);
bool rlmesh_run_result_equals(const RLMeshRunResult* a, const RLMeshRunResult* b);  /* NULL -> false */
void rlmesh_run_result_free(RLMeshRunResult*);

RLMeshStatus rlmesh_telemetry_row_new(const char* op, const char* component, const char* metric,
                                      const char* unit, int64_t count, double avg, double p50,
                                      double p95, double p99, RLMeshTelemetryRow** out);
RLMeshStatus rlmesh_telemetry_row_op(const RLMeshTelemetryRow*, RLMeshBytes* out);
RLMeshStatus rlmesh_telemetry_row_component(const RLMeshTelemetryRow*, RLMeshBytes* out);
RLMeshStatus rlmesh_telemetry_row_metric(const RLMeshTelemetryRow*, RLMeshBytes* out);
RLMeshStatus rlmesh_telemetry_row_unit(const RLMeshTelemetryRow*, RLMeshBytes* out);
int64_t rlmesh_telemetry_row_count(const RLMeshTelemetryRow*);
double rlmesh_telemetry_row_avg(const RLMeshTelemetryRow*);
double rlmesh_telemetry_row_p50(const RLMeshTelemetryRow*);
double rlmesh_telemetry_row_p95(const RLMeshTelemetryRow*);
double rlmesh_telemetry_row_p99(const RLMeshTelemetryRow*);
RLMeshStatus rlmesh_telemetry_row_repr(const RLMeshTelemetryRow*, RLMeshBytes* out);
bool rlmesh_telemetry_row_equals(const RLMeshTelemetryRow* a, const RLMeshTelemetryRow* b);
void rlmesh_telemetry_row_free(RLMeshTelemetryRow*);
```

Each list in `RLMeshRunResultOptions` is a pointer plus a count: NULL with
count 0 is Python's `()`, NULL with a nonzero count or a NULL element fails
with `RLMESH_ERR_INVALID_ARGUMENT`. `rlmesh_run_result_new` copies the
episode and advisory structs and retains the telemetry handles. A `_get`
index at or past `_len` fails with `RLMESH_ERR_INVALID_ARGUMENT` (no
`IndexError` row, R-21). The scalar accessors of a NULL handle return 0 (0.0,
false); NULL `const char*` text in `rlmesh_telemetry_row_new` fails with
`RLMESH_ERR_INVALID_ARGUMENT`.

A struct the library fills and hands to a callback (`RLMeshEpisodeResult` in
`on_episode_end`, `RLMeshStepEvent` in `on_step`) carries the library's own
`sizeof` in `struct_size` (RUN-29). The callback reads a field only if
`offsetof(field) + sizeof(field) <= r->struct_size`; a field it knows that is
not covered means Python's default (its `_INIT` value). Every field at
`_MIN_SIZE` is always present. A struct the caller fills
(`rlmesh_run_result_new`, `rlmesh_run_hooks_on_*`) or receives
(`rlmesh_run_result_episodes_get`) follows R-19's input and out-struct rules.

### `StepEvent`

| Python                             | Rust                                                                                                                                                         | C (`RLMeshStepEvent` field)                                                                                                                                             | C++                                                                       |
| ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| `episode: int`                     | `pub episode: i64`                                                                                                                                           | `int64_t episode;`                                                                                                                                                      | `int64_t episode;`                                                        |
| `seed: int \| None`                | `pub seed: Option<i64>`                                                                                                                                      | `bool has_seed; int64_t seed;`                                                                                                                                          | `std::optional<int64_t> seed;`                                            |
| `step: int`                        | `pub step: i64`                                                                                                                                              | `int64_t step;`                                                                                                                                                         | `int64_t step;`                                                           |
| `observation`                      | `pub observation: Value`                                                                                                                                     | `const RLMeshValue* observation;`                                                                                                                                       | `Value observation;`                                                      |
| `action` (never None, RUN-21)      | `pub action: Value`                                                                                                                                          | `const RLMeshValue* action;`                                                                                                                                            | `Value action;`                                                           |
| `reward: float`                    | `pub reward: f64`                                                                                                                                            | `double reward;`                                                                                                                                                        | `double reward;`                                                          |
| `terminated` / `truncated`         | `pub terminated: bool`, `pub truncated: bool`                                                                                                                | `bool terminated; bool truncated;`                                                                                                                                      | `bool terminated, truncated;`                                             |
| `info: Mapping`                    | `pub info: InfoDict`                                                                                                                                         | `const RLMeshValue* info;` (DICT)                                                                                                                                       | `InfoDict info;`                                                          |
| `predict_ms` / `step_ms: float`    | `pub predict_ms: f64`, `pub step_ms: f64`                                                                                                                    | `double predict_ms; double step_ms;`                                                                                                                                    | `double predict_ms, step_ms;`                                             |
| `read: Callable[[object], object]` | `pub read: ReadFn` (`pub type ReadFn = Arc<dyn Fn(&ReadItem) -> Result<Value> + Send + Sync>`) and `read(&self, item: impl Into<ReadItem>) -> Result<Value>` | `const RLMeshRunContext* context;` + `rlmesh_step_event_read(const RLMeshStepEvent*, const RLMeshReadItem*, RLMeshValue** out)` (reads `observation` through `context`) | `ReadFn read;` (shared callable class, below)                             |
| `final_observation = None`         | `pub final_observation: Option<Value>`                                                                                                                       | `const RLMeshValue* final_observation;` (appended; NULL when none)                                                                                                      | `std::optional<Value> final_observation;`                                 |
| constructor, `__eq__`, `__repr__`  | struct literal; derived `Clone`; manual `Debug` (`read` as `<function>`) and `PartialEq` (`read` by `Arc::ptr_eq`); `Display`                                | caller fills from `RLMESH_STEP_EVENT_INIT`; `rlmesh_step_event_repr`, `rlmesh_step_event_equals` (status form, `context` by pointer; C block below)                     | aggregate; `operator==` (`read` by identity), `operator<<`, `to_string()` |

```c
typedef struct RLMeshStepEvent {
  size_t struct_size;
  int64_t episode;
  bool has_seed;        int64_t seed;
  int64_t step;
  const RLMeshValue* observation;
  const RLMeshValue* action;
  double reward;
  bool terminated;
  bool truncated;
  const RLMeshValue* info;        /* DICT */
  double predict_ms;
  double step_ms;
  const RLMeshRunContext* context;  /* NULL: rlmesh_step_event_read fails, RLMESH_ERR_INVALID_ARGUMENT */
  const RLMeshValue* final_observation;  /* appended; NULL unless the step ended the episode */
} RLMeshStepEvent;
/* RLMESH_STEP_EVENT_INIT: {sizeof(RLMeshStepEvent), 0, false, 0, 0, NULL, NULL, 0.0, false, false,
   NULL, 0.0, 0.0, NULL, NULL}; RLMESH_STEP_EVENT_MIN_SIZE: offsetof(RLMeshStepEvent, final_observation) */

RLMeshStatus rlmesh_step_event_read(const RLMeshStepEvent*, const RLMeshReadItem* item,
                                    RLMeshValue** out);
RLMeshStatus rlmesh_step_event_equals(const RLMeshStepEvent* a, const RLMeshStepEvent* b,
                                      bool* out);   /* status form (R-10, ADP-29) */
RLMeshStatus rlmesh_step_event_repr(const RLMeshStepEvent*, RLMeshBytes* out);
```

`final_observation` is the observation the step returned when it ended the
episode (`terminated` or `truncated`), the env's own value before any
`transform_observation`: the episode's final observation, which no action
follows. It is `None` (C: NULL) on every other step, and on a lane-served or
vector env each lane's step event carries its own lane's.

`rlmesh_step_event_equals` compares the values with `rlmesh_value_equals`
and `context` by pointer. A NULL `observation`, `action` or `info` fails
`_equals` and `_repr` with `RLMESH_ERR_INVALID_ARGUMENT`.

C++ `read` is a shared callable whose copies keep identity, as Adapters'
callables (ADP-6): `std::function` has no equality, and Python's dataclass
`__eq__` compares `read` by identity.

```cpp
class ReadFn {
 public:
  ReadFn() noexcept = default;                 // empty: calling throws rlmesh::ValueError (C's NULL context)
  template <class F>
    requires std::is_invocable_r_v<Value, F&, const ReadItem&>
  ReadFn(F f);                                 // non-explicit; wraps f once in a shared target
  Value operator()(const ReadItem& item) const;
  friend bool operator==(const ReadFn&, const ReadFn&) noexcept;  // same shared target (or both empty)
 private:
  std::shared_ptr<const std::function<Value(const ReadItem&)>> fn_;
};
```

Fields follow Python's order, with `read` replaced by `context`. The library's
`RLMeshStepEvent`, its values and its context are borrowed for the `on_step`
call; clone a value (`rlmesh_value_clone`) or the context
(`rlmesh_run_context_clone`) to keep it.

### `Reader`, `FrameSources`, read items

| Python                                                                                                   | Rust                                                                                                                                                                                                                                                     | C                                                                                                                                                                                                                                                                                                                                                                                                   | C++                                                                                                                                                                        |
| -------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| read item (role `str` or an Image/State/Text leaf)                                                       | `enum ReadItem { Role(String), Image(adapters::Image), State(adapters::State), Text(adapters::Text) }`; `From<&str>`, `From<String>`, `From` for each of the three leaves                                                                                | `RLMeshReadItem*` (copies its input): `RLMeshStatus rlmesh_read_item_role(const char* role, RLMeshReadItem** out)`, `rlmesh_read_item_image(const RLMeshImage*, RLMeshReadItem** out)`, `rlmesh_read_item_state(const RLMeshState*, RLMeshReadItem** out)`, `rlmesh_read_item_text(const RLMeshAdaptersText*, RLMeshReadItem** out)` (leaf structs: Adapters, R-19 inputs), `rlmesh_read_item_free` | `ReadItem`, implicit from `const char*`, `std::string`, `std::string_view`, `adapters::Image`, `adapters::State`, `adapters::Text`                                         |
| `Reader(adapter, roles, bridge)`                                                                         | `Reader::new(adapter: adapters::Adapter, roles: Vec<String>) -> Reader` (`bridge` dropped, R-24; Python validates nothing); also built by `Session::reader`                                                                                              | `RLMeshStatus rlmesh_reader_new(const RLMeshAdapter* adapter, const char* const* roles, size_t roles_len, RLMeshReader** out)` (the adapter is retained as a new reference, ADP-8; roles copied); also built by `rlmesh_session_reader`; `rlmesh_reader_free`                                                                                                                                       | `Reader(adapters::Adapter adapter, std::vector<std::string> roles)`; also built by `Session::reader`                                                                       |
| `Reader.roles`                                                                                           | `roles(&self) -> &[String]`                                                                                                                                                                                                                              | `size_t rlmesh_reader_roles_len(const RLMeshReader*)` (NULL → 0), `RLMeshStatus rlmesh_reader_roles_get(const RLMeshReader*, size_t i, RLMeshBytes* out)` (`i >= len`: `RLMESH_ERR_INVALID_ARGUMENT`)                                                                                                                                                                                               | `const std::vector<std::string>& roles() const`                                                                                                                            |
| `Reader.__call__(observation) -> dict`                                                                   | `call(&self, observation: &Value) -> Result<Metadata>`                                                                                                                                                                                                   | `rlmesh_reader_call(const RLMeshReader*, const RLMeshValue*, RLMeshValue** out)` (DICT)                                                                                                                                                                                                                                                                                                             | `Metadata operator()(const Value&) const`                                                                                                                                  |
| `FrameSources` (RUN-17)                                                                                  | `struct FrameSources<'a> { pub roles: Vec<String>, pub render_label: Option<String>, pub render: Option<RenderFn<'a>> }`; `labels(&self) -> Vec<String>`, `default_label(&self) -> Option<String>`                                                       | `RLMeshFrameSources*` (C block below)                                                                                                                                                                                                                                                                                                                                                               | `struct FrameSources { std::vector<std::string> roles; std::optional<std::string> render_label; RenderFn render; }` (empty `render` = None); `labels()`, `default_label()` |
| `FrameSources` `__eq__`, `__hash__`, `__repr__` (frozen dataclass, no float field; `render` by identity) | manual `PartialEq` + `Eq` (`roles`, `render_label`, and `render` both None or the same `RenderFn`, by its construction id) and `Hash` over the same three (`render` by its id, None as absent), `Debug`, `Display`; no `Clone` (`RenderFn` owns a `Box`) | `bool rlmesh_frame_sources_equals(const RLMeshFrameSources*, const RLMeshFrameSources*)` (handle form), `RLMeshStatus rlmesh_frame_sources_repr(const RLMeshFrameSources*, RLMeshBytes* out)`; no hash (R-10)                                                                                                                                                                                       | `operator==` (`render` by identity), `std::hash<FrameSources>` (`roles`, `render_label`, `render`'s shared target), `operator<<`, `to_string()`                            |

`RenderFn<'a>` is a struct with private fields, a
`Box<dyn FnMut() -> Result<Value> + 'a>` and a `u64` id drawn from a
process-wide atomic counter at construction: `RenderFn::new(f: impl FnMut() ->
Result<Value> + 'a) -> RenderFn<'a>`, `call(&mut self) -> Result<Value>`, and
`Debug` printing `<function>`. Equality uses the id, not the box address,
because `Box::new` of a capture-less (zero-sized) closure does not allocate
and every such box shares one dangling address; so two distinct closures
never compare equal, and a `RenderFn` equals only itself, as Python compares
the callable by identity. A session's sources borrow the session, a context's
borrow the context. C++ `RenderFn` is
a shared callable class like `ReadFn` (copies keep identity): `RenderFn()
noexcept` is empty (None), a non-explicit `template <class F> requires
std::is_invocable_r_v<Value, F&> RenderFn(F f)` wraps `f` once, `Value
operator()() const` calls it (empty: throws `rlmesh::ValueError`), `explicit
operator bool() const noexcept` tests for a target, `operator==` is true
for the same shared target or both empty, and `std::hash<RenderFn>` hashes
the shared target's address (0 when empty), so `std::hash<FrameSources>`
agrees with `==`. Rust `RenderFn` likewise implements `PartialEq`, `Eq` and
`Hash` by its id. A C++ `FrameSources` from
`Session::frame_sources()` or `RunContext::frame_sources()` borrows that
session or context for its `render` and must not outlive it, as in C. C
`_equals` compares `render` by source: both absent, the same
(`RLMeshRenderFn`, `user_data`) pair for caller-made sources, and for a
library-made source only the same handle. Python's repr prints a callable with
its address, which a native language cannot reproduce: native `repr` /
`Display` print a set `FrameSources.render` or `StepEvent.read` as
`<function>` (`None` when absent) and follow Python's text otherwise.

```c
typedef RLMeshStatus (*RLMeshRenderFn)(void* user_data, RLMeshValue** out);
RLMeshStatus rlmesh_frame_sources_new(const char* const* roles, size_t roles_len,
                                      const char* render_label /* NULL = None */,
                                      RLMeshRenderFn render /* NULL = None */, void* user_data,
                                      void (*free_user_data)(void*), RLMeshFrameSources** out);
size_t rlmesh_frame_sources_roles_len(const RLMeshFrameSources*);
RLMeshStatus rlmesh_frame_sources_roles_get(const RLMeshFrameSources*, size_t i, RLMeshBytes* out);
RLMeshStatus rlmesh_frame_sources_render_label(const RLMeshFrameSources*, RLMeshBytes* out, bool* out_has);
RLMeshStatus rlmesh_frame_sources_render(const RLMeshFrameSources*, RLMeshValue** out, bool* out_has);
size_t rlmesh_frame_sources_labels_len(const RLMeshFrameSources*);
RLMeshStatus rlmesh_frame_sources_labels_get(const RLMeshFrameSources*, size_t i, RLMeshBytes* out);
RLMeshStatus rlmesh_frame_sources_default_label(const RLMeshFrameSources*, RLMeshBytes* out, bool* out_has);
void rlmesh_frame_sources_free(RLMeshFrameSources*);
```

`out_has` false means None (`*out` untouched). Text is copied out as
`RLMeshBytes`. A library-made `RLMeshFrameSources*` from
`rlmesh_session_frame_sources` or `rlmesh_run_context_frame_sources` borrows
its session or context for its render source: free it before that session
(`rlmesh_session_free`) or context (`rlmesh_run_context_free`), and its
render follows RUN-7. `rlmesh_session_observation_roles` fills Adapters'
out-struct with arrays borrowed from the session's connected contract, valid
until `rlmesh_session_free` (the contract does not change once connected).

### `View`

`View` is plain data validated at the consuming call and by `validate()`
(RUN-12), with Python's checks (`py/_models/_view.py:132-158`).

| Python                         | Rust                                                                                   | C (`RLMeshView` field, `RLMESH_VIEW_INIT`)                                                                                                                                                                                                   | C++                                                               |
| ------------------------------ | -------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| `backend="terminal"`           | `backend: ViewBackend` (`Terminal`, `Http`, `Both`)                                    | `RLMeshViewBackend backend;` (`INVALID = 0`, INIT `TERMINAL`)                                                                                                                                                                                | `ViewBackend backend = ViewBackend::Terminal;`                    |
| `port=8008`                    | `port: u16`                                                                            | `uint16_t port;`                                                                                                                                                                                                                             | `uint16_t port = 8008;`                                           |
| `fps=30`                       | `fps: u64`                                                                             | `uint64_t fps;`                                                                                                                                                                                                                              | `uint64_t fps = 30;`                                              |
| `source=None`                  | `source: Option<String>`                                                               | `const char* source;`                                                                                                                                                                                                                        | `std::optional<std::string> source;`                              |
| `format="jpeg"`                | `format: ViewFormat` (`Jpeg`, `Png`)                                                   | `RLMeshViewFormat format;` (`INVALID = 0`, INIT `JPEG`)                                                                                                                                                                                      | `ViewFormat format = ViewFormat::Jpeg;`                           |
| `quality=75`                   | `quality: u8`                                                                          | `uint8_t quality;`                                                                                                                                                                                                                           | `uint8_t quality = 75;`                                           |
| `hold=False` (`bool \| float`) | `hold: ViewHold` (`Off`, `UntilQuit`, `For(Duration)`), `From<bool>`, `From<Duration>` | `RLMeshViewHold hold;` (`INVALID = 0`, `OFF`, `UNTIL_QUIT`, `SECONDS`; INIT `OFF`) + `double hold_seconds;`                                                                                                                                  | `std::variant<bool, std::chrono::duration<double>> hold = false;` |
| `step_hz=None`                 | `step_hz: Option<f64>`                                                                 | `bool has_step_hz; double step_hz;`                                                                                                                                                                                                          | `std::optional<double> step_hz;`                                  |
| validation in `__post_init__`  | `validate(&self) -> Result<()>`                                                        | `RLMeshStatus rlmesh_view_validate(const RLMeshView*)`                                                                                                                                                                                       | `void validate() const`                                           |
| `view=` shorthand string       | `View::parse(&str) -> Result<View>`, `FromStr`                                         | `RLMeshStatus rlmesh_view_parse(const char* text, RLMeshView* out)` (R-19 out-struct; `out->source` NULL)                                                                                                                                    | `static View parse(std::string_view)`                             |
| `__eq__`, `__repr__`           | `PartialEq`, `Debug`, `Display`                                                        | `RLMeshStatus rlmesh_view_equals(const RLMeshView* a, const RLMeshView* b, bool* out)` (status form, R-10, ADP-29: refuses an undersized struct and an `INVALID` enum), `RLMeshStatus rlmesh_view_repr(const RLMeshView*, RLMeshBytes* out)` | `operator==`, `operator<<`                                        |

`port` is `u16` and `quality` `u8` because Python bounds them to 1..65535 and
1..100. `parse` ignores surrounding whitespace, compares ASCII
case-insensitively, and accepts Python's spellings: `""`, `terminal`, `term`,
`tty` (terminal), `both`, `http` and `http:` (default port), and `http:PORT` where PORT is one or more
ASCII digits (RUN-P8) whose value then passes `View`'s 1..65535 check. Anything
else fails with ValueError (`py/_models/_view.py:162-187`).

### `Recorder`

| Python                                                                                                                                                      | Rust                                                                                                                                                                                                                                                                                                                             | C                                                                                                                                                                                                                                                              | C++                                                                                                                   |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| `Recorder(*, result_set_id=None, fps=30, quality=60, codec="av1", ffmpeg=None)`                                                                             | `Recorder::new(options: RecorderOptions) -> Result<Recorder>`; `RecorderOptions { result_set_id: Option<String>, fps: u64 (30), quality: u8 (60), codec: VideoCodec (Av1), ffmpeg: Option<PathBuf> }`                                                                                                                            | `rlmesh_recorder_new(const RLMeshRecorderOptions*, RLMeshRecorder** out)`, `_free` (AV1; no `codec`, D-47)                                                                                                                                                     | `Recorder(const RecorderOptions& = {})` (AV1; no `codec`, D-47)                                                       |
| `add(result, *, model, env, task=None, config=None, included_in_metrics=True)`                                                                              | `add(&mut self, result: &RunResult, model: &str, env: &str, options: RecorderAddOptions) -> Result<WorkloadRecord>`; `RecorderAddOptions { task: Option<String>, config: Option<Metadata>, included_in_metrics: bool (true) }`                                                                                                   | `rlmesh_recorder_add(RLMeshRecorder*, const RLMeshRunResult*, const char* model, const char* env, const RLMeshRecorderAddOptions*, RLMeshWorkloadRecord** out)`                                                                                                | `WorkloadRecord add(const RunResult&, std::string_view model, std::string_view env, const RecorderAddOptions& = {})`  |
| `capture(*, model, env, task=None, config=None, cameras=None, session=None, video_info_keys=DEFAULT_VIDEO_INFO_KEYS, included_in_metrics=True) -> RunHooks` | `capture(&mut self, model: &str, env: &str, options: RecorderCaptureOptions) -> Result<Box<dyn RunHooks>>`; `RecorderCaptureOptions { task, config, cameras: Option<Vec<String>>, session: Option<Arc<dyn RunContext>>, video_info_keys: Vec<String> (["video_artifact_path", "video_url"]), included_in_metrics: bool (true) }` | `rlmesh_recorder_capture(RLMeshRecorder*, const char* model, const char* env, const RLMeshRecorderCaptureOptions*, RLMeshRunHooks** out)` (RUN-14)                                                                                                             | `std::unique_ptr<RunHooks> capture(std::string_view model, std::string_view env, const RecorderCaptureOptions& = {})` |
| `to_dict(*, recorded_at=None) -> dict`                                                                                                                      | `to_dict(&self, options: RecorderToDictOptions) -> Metadata`; `RecorderToDictOptions { recorded_at: Option<String> }`                                                                                                                                                                                                            | `rlmesh_recorder_to_dict(const RLMeshRecorder*, const RLMeshRecorderToDictOptions*, RLMeshValue** out)`                                                                                                                                                        | `Metadata to_dict(const RecorderToDictOptions& = {}) const`                                                           |
| `export(path, *, archive=None, recorded_at=None) -> Path`                                                                                                   | `export_(&self, path: impl AsRef<Path>, options: RecorderExportOptions) -> Result<PathBuf>` (R-4); `RecorderExportOptions { archive: Option<bool>, recorded_at: Option<String> }`                                                                                                                                                | `rlmesh_recorder_export(const RLMeshRecorder*, const char* path, const RLMeshRecorderExportOptions*, RLMeshBytes* out_path)`; `has_archive` + `archive`                                                                                                        | `std::filesystem::path export_(const std::filesystem::path&, const RecorderExportOptions& = {}) const` (R-4)          |
| `result_set_id` (property)                                                                                                                                  | `result_set_id(&self) -> &str`                                                                                                                                                                                                                                                                                                   | `rlmesh_recorder_result_set_id(const RLMeshRecorder*, RLMeshBytes* out)`                                                                                                                                                                                       | `std::string result_set_id() const`                                                                                   |
| `workloads` (property)                                                                                                                                      | `workloads(&self) -> Vec<WorkloadRecord>`                                                                                                                                                                                                                                                                                        | `size_t rlmesh_recorder_workloads_len(const RLMeshRecorder*)` (NULL → 0), `RLMeshStatus rlmesh_recorder_workloads_get(const RLMeshRecorder*, size_t i, RLMeshWorkloadRecord** out)` (a new snapshot handle, RUN-18; `i >= len`: `RLMESH_ERR_INVALID_ARGUMENT`) | `std::vector<WorkloadRecord> workloads() const`                                                                       |
| `close()`, `with`                                                                                                                                           | `close(&mut self) -> Result<()>`, `Drop`                                                                                                                                                                                                                                                                                         | `RLMeshStatus rlmesh_recorder_close(RLMeshRecorder*)` (idempotent); `void rlmesh_recorder_free(RLMeshRecorder*)` (closes, errors swallowed; NULL no-op)                                                                                                        | `void close()`, `~Recorder() noexcept`                                                                                |

C option structs mirror the Rust fields: `RLMeshRecorderOptions`
(`result_set_id` NULL = None, `fps`, `quality`), `RLMeshRecorderAddOptions`
(`task`, `const RLMeshValue* config`, `included_in_metrics`),
`RLMeshRecorderCaptureOptions` (`task`, `config`, `cameras` + `cameras_len`
by R-13, `const RLMeshRunContext* session`, `video_info_keys` + `video_info_keys_len`
with NULL = Python's default pair (RUN-20), `included_in_metrics`),
`RLMeshRecorderExportOptions` (`has_archive`, `archive`, `recorded_at`),
`RLMeshRecorderToDictOptions` (`recorded_at`). C++ `cameras` is
`OptionalList<std::string>`. Each call copies its options' strings, lists and
`config` value before returning. `rlmesh_recorder_capture` also retains
`session` (a new context reference, as `rlmesh_run_context_clone`), which the
returned hooks handle holds for its life, as Python's hooks keep the session
(`py/recorder/hooks.py:107`), and releases at `rlmesh_run_hooks_free`; a
`config` that is not a DICT fails with `RLMESH_ERR_TYPE`.

`codec` picks the recorded videos' codec, for `capture` media and `record`
trees alike. `"av1"` (Rust `VideoCodec::Av1`, the default) is the in-process
rav1e encoder and needs nothing installed. `"h264"` plays in every browser
(Safari decodes AV1 only on recent hardware), but rlmesh ships no H.264
encoder: it runs the user's own ffmpeg, `ffmpeg` on `PATH` or the `ffmpeg`
path, as a subprocess and pipes raw RGB frames to it with these arguments (`-f
rawvideo -pix_fmt rgb24 -s WxH -r FPS -i pipe:0 -an -vf
pad=ceil(iw/2)*2:ceil(ih/2)*2 -c:v libx264 -preset ultrafast -tune zerolatency
-pix_fmt yuv420p -movflags +faststart`). Construction checks once per process
that the ffmpeg runs and lists libx264, and fails with RuntimeError naming
what to install; it never falls back to AV1, so a bundle's codec does not
depend on the machine. There is no `auto`. `quality` applies to AV1 only. Both
codecs write the same `.mp4` names. An odd frame side is cropped by AV1 and
padded by H.264. H.264 writes block while ffmpeg is behind: every frame is
kept. C and C++ record AV1 (D-47).

Python's Experimental `record(*, model, env, spec=None, task=None,
config=None, included_in_metrics=True) -> RunHooks` writes a per-episode
artifact tree into the bundle under `workloads/cNNNN/attempts/a001/`
(`artifactRoot` on the workload): `episodes/epNNNNNN/episode.json`
(`rlmesh.episode.v1`: seed, trial index, verdict, timing, invariant flags,
first-frame hash), `trajectory.parquet` (one row per step, a memory-budgeted
row group at a time) and `video/{camera}.{raw|perturbed|extra}.mp4`, plus
`telemetry/windows.jsonl`, the run's `warmup` phase mark (`phases`) and the
machine's hardware `stamp` on the document. `spec` configures recording (video
`raw` / `perturbed` / `extra` cameras, `fps`, `when`, `every`, `stride`;
trajectory `obs`, `obsImages`, `action`, `reward`, `info`, `stepTiming`,
`when`, `every`). Raw and perturbed come from the runtime's `raw_observation`
/ `raw_action`, so they differ only under a transform. Videos are the
recorder's AV1. Rust carries it as `#[doc(hidden)]`
`RecorderCaptureOptions::record` and `RunHooks::artifacts` (R-25), over
`rlmesh::binding::artifacts`, which a runner with its own `RuntimeHooks`
drives directly; C and C++ have no counterpart in v0.2.

`export` fails with builtin `OSError` in every language when it refuses its
target or a mkdir, write or copy fails (Python raises the subclass
`FileExistsError` for a refused target, `py/recorder/export.py:62-74`; Rust
`Error::Os`, C `RLMESH_ERR_OS`, C++ `rlmesh::OSError`; R-21). `export` after `close()` removed staged media fails with builtin
RuntimeError before writing anything (`Error::Runtime`, `RLMESH_ERR_RUNTIME`,
`rlmesh::RuntimeError`;
`py/recorder/recorder.py:203-207`); with nothing staged, export after
`close()` still writes the bundle, as in Python.

Capture records frames from a single env. With frames requested (`cameras`
None, or non-empty), its `on_episode_start` fails with ValueError when the
capture's context (its `session`, else the run's context) reports
`num_envs > 1`, in every language, with Python's text (`recorder captures
frames from a single env: a vector env's episodes interleave. Pass cameras=[]
to record metrics only.`, `py/recorder/hooks.py:136-146`); like any hook
error it aborts the run. `cameras=[]` records metrics only. A failing
`render()` source yields no frame for that step and no per-step warning, as
Python swallows the thunk's exception without disabling the camera
(`py/recorder/hooks.py:198-205`); a camera that never yielded a frame is then
named in `on_run_end`'s capture warning (`recorder: no frames captured for
[...] (role absent or not a 1/3/4-channel image)`,
`py/recorder/hooks.py:300-305`), which never aborts the run (RUN-19). So,
beside RUN-30's by-hand case, a capture under a Rust `_async` twin over a
remote env records no `render()` frames: the session context's
`frame_sources()` still lists the render source, every `render()` call fails
there with `Error::Runtime` (RUN-8) and is swallowed per step, and
`on_run_end` warns that no frames were captured for the render camera, as
Python does for a render source that always fails. This is a consequence of
RUN-8, not a capture error.

### Recorder records (RUN-17)

| Python                                                                                                                                             | Rust                                                                                                                                                                                                                                                               | C                                                                                                                                                  | C++                                                      |
| -------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------- |
| `WorkloadRecord(model, env, task, config={}, episodes=[])`                                                                                         | `struct WorkloadRecord { pub model: String, pub env: String, pub task: String, pub config: Metadata, pub episodes: Vec<EpisodeRecord> }`, a snapshot (RUN-18)                                                                                                      | `RLMeshWorkloadRecord*` (C block below): `_model`, `_env`, `_task` (`RLMeshBytes`), `_config` (`RLMeshValue**`), `_episodes_len` / `_get`, `_free` | `struct WorkloadRecord`                                  |
| `.mean_reward` / `.success_rate` / `.total_steps` / `.to_dict()`                                                                                   | `mean_reward() -> f64`, `success_rate() -> Option<f64>`, `total_steps() -> i64`, `to_dict() -> Metadata`                                                                                                                                                           | `rlmesh_workload_record_mean_reward`, `_success_rate(…, double* out) -> bool`, `_total_steps`, `_to_dict`                                          | same-named methods                                       |
| `EpisodeRecord(index, seed, steps, reward, terminated, truncated, success=None, duration_s=0.0, included_in_metrics=True, media=())`, `.to_dict()` | `struct EpisodeRecord { pub index: i64, pub seed: Option<i64>, pub steps: i64, pub reward: f64, pub terminated: bool, pub truncated: bool, pub success: Option<bool>, pub duration_s: f64, pub included_in_metrics: bool, pub media: Vec<MediaRef> }`, `to_dict()` | `RLMeshEpisodeRecord*` (C block below) with one accessor per field, `_media_len` / `_get`, `_to_dict`, `_free`                                     | `struct EpisodeRecord`                                   |
| `MediaRef(camera, kind, path, format, frame_count=None, width=None, height=None, fps=None)`, `.to_dict()`                                          | `struct MediaRef { pub camera: String, pub kind: String, pub path: String, pub format: String, pub frame_count: Option<i64>, pub width: Option<i64>, pub height: Option<i64>, pub fps: Option<f64> }`, `to_dict()`                                                 | `RLMeshMediaRef*` (C block below) with one accessor per field, `_to_dict`, `_free`                                                                 | `struct MediaRef`                                        |
| `__eq__`, `__repr__` (all three dataclasses)                                                                                                       | `PartialEq`, `Debug`, `Display` (value-struct rule above)                                                                                                                                                                                                          | `rlmesh_workload_record_equals` / `_repr`, `rlmesh_episode_record_equals` / `_repr`, `rlmesh_media_ref_equals` / `_repr`                           | `operator==`, `operator<<`, `to_string()` on each struct |
| `rlmesh.recorder.SCHEMA`                                                                                                                           | `rlmesh::recorder::SCHEMA: &str`                                                                                                                                                                                                                                   | `RLMESH_RECORDER_SCHEMA`                                                                                                                           | `rlmesh::recorder::SCHEMA`                               |

```c
typedef struct RLMeshMediaRefOptions {
  size_t struct_size;
  bool has_frame_count;  int64_t frame_count;
  bool has_width;        int64_t width;
  bool has_height;       int64_t height;
  bool has_fps;          double fps;
} RLMeshMediaRefOptions;  /* RLMESH_MEDIA_REF_OPTIONS_INIT: {sizeof(RLMeshMediaRefOptions),
                             false, 0, false, 0, false, 0, false, 0.0} (all None) */

typedef struct RLMeshEpisodeRecordOptions {
  size_t struct_size;
  bool has_success;      bool success;
  double duration_s;
  bool included_in_metrics;
  const RLMeshMediaRef* const* media;  size_t media_len;
} RLMeshEpisodeRecordOptions;  /* RLMESH_EPISODE_RECORD_OPTIONS_INIT: {sizeof(RLMeshEpisodeRecordOptions),
                                  false, false, 0.0, true, NULL, 0} */

typedef struct RLMeshWorkloadRecordOptions {
  size_t struct_size;
  const RLMeshValue* config;           /* DICT; NULL = {} */
  const RLMeshEpisodeRecord* const* episodes;  size_t episodes_len;
} RLMeshWorkloadRecordOptions;  /* RLMESH_WORKLOAD_RECORD_OPTIONS_INIT: {sizeof(RLMeshWorkloadRecordOptions),
                                   NULL, NULL, 0} */

RLMeshStatus rlmesh_media_ref_new(const char* camera, const char* kind, const char* path,
                                  const char* format,
                                  const RLMeshMediaRefOptions* options /* NULL = INIT */,
                                  RLMeshMediaRef** out);
RLMeshStatus rlmesh_media_ref_camera(const RLMeshMediaRef*, RLMeshBytes* out);
RLMeshStatus rlmesh_media_ref_kind(const RLMeshMediaRef*, RLMeshBytes* out);
RLMeshStatus rlmesh_media_ref_path(const RLMeshMediaRef*, RLMeshBytes* out);
RLMeshStatus rlmesh_media_ref_format(const RLMeshMediaRef*, RLMeshBytes* out);
bool rlmesh_media_ref_frame_count(const RLMeshMediaRef*, int64_t* out);   /* false = None */
bool rlmesh_media_ref_width(const RLMeshMediaRef*, int64_t* out);         /* false = None */
bool rlmesh_media_ref_height(const RLMeshMediaRef*, int64_t* out);        /* false = None */
bool rlmesh_media_ref_fps(const RLMeshMediaRef*, double* out);            /* false = None */
RLMeshStatus rlmesh_media_ref_to_dict(const RLMeshMediaRef*, RLMeshValue** out);   /* DICT */
bool rlmesh_media_ref_equals(const RLMeshMediaRef* a, const RLMeshMediaRef* b);
RLMeshStatus rlmesh_media_ref_repr(const RLMeshMediaRef*, RLMeshBytes* out);
void rlmesh_media_ref_free(RLMeshMediaRef*);

RLMeshStatus rlmesh_episode_record_new(int64_t index, const int64_t* seed /* NULL = None */,
                                       int64_t steps, double reward, bool terminated,
                                       bool truncated,
                                       const RLMeshEpisodeRecordOptions* options /* NULL = INIT */,
                                       RLMeshEpisodeRecord** out);
int64_t rlmesh_episode_record_index(const RLMeshEpisodeRecord*);
bool rlmesh_episode_record_seed(const RLMeshEpisodeRecord*, int64_t* out);   /* false = None */
int64_t rlmesh_episode_record_steps(const RLMeshEpisodeRecord*);
double rlmesh_episode_record_reward(const RLMeshEpisodeRecord*);
bool rlmesh_episode_record_terminated(const RLMeshEpisodeRecord*);
bool rlmesh_episode_record_truncated(const RLMeshEpisodeRecord*);
bool rlmesh_episode_record_success(const RLMeshEpisodeRecord*, bool* out);   /* false = None */
double rlmesh_episode_record_duration_s(const RLMeshEpisodeRecord*);
bool rlmesh_episode_record_included_in_metrics(const RLMeshEpisodeRecord*);
size_t rlmesh_episode_record_media_len(const RLMeshEpisodeRecord*);
RLMeshStatus rlmesh_episode_record_media_get(const RLMeshEpisodeRecord*, size_t i,
                                             RLMeshMediaRef** out);           /* new reference */
RLMeshStatus rlmesh_episode_record_to_dict(const RLMeshEpisodeRecord*, RLMeshValue** out);
bool rlmesh_episode_record_equals(const RLMeshEpisodeRecord* a, const RLMeshEpisodeRecord* b);
RLMeshStatus rlmesh_episode_record_repr(const RLMeshEpisodeRecord*, RLMeshBytes* out);
void rlmesh_episode_record_free(RLMeshEpisodeRecord*);

RLMeshStatus rlmesh_workload_record_new(const char* model, const char* env, const char* task,
                                        const RLMeshWorkloadRecordOptions* options /* NULL = INIT */,
                                        RLMeshWorkloadRecord** out);
RLMeshStatus rlmesh_workload_record_model(const RLMeshWorkloadRecord*, RLMeshBytes* out);
RLMeshStatus rlmesh_workload_record_env(const RLMeshWorkloadRecord*, RLMeshBytes* out);
RLMeshStatus rlmesh_workload_record_task(const RLMeshWorkloadRecord*, RLMeshBytes* out);
RLMeshStatus rlmesh_workload_record_config(const RLMeshWorkloadRecord*, RLMeshValue** out);  /* DICT, new reference */
size_t rlmesh_workload_record_episodes_len(const RLMeshWorkloadRecord*);
RLMeshStatus rlmesh_workload_record_episodes_get(const RLMeshWorkloadRecord*, size_t i,
                                                 RLMeshEpisodeRecord** out);  /* new reference */
double rlmesh_workload_record_mean_reward(const RLMeshWorkloadRecord*);
bool rlmesh_workload_record_success_rate(const RLMeshWorkloadRecord*, double* out);  /* false = None */
int64_t rlmesh_workload_record_total_steps(const RLMeshWorkloadRecord*);
RLMeshStatus rlmesh_workload_record_to_dict(const RLMeshWorkloadRecord*, RLMeshValue** out);
bool rlmesh_workload_record_equals(const RLMeshWorkloadRecord* a, const RLMeshWorkloadRecord* b);
RLMeshStatus rlmesh_workload_record_repr(const RLMeshWorkloadRecord*, RLMeshBytes* out);
void rlmesh_workload_record_free(RLMeshWorkloadRecord*);
```

The constructors take Python's required fields positionally, in order, and
every defaulted field in an R-6 options struct whose `_INIT` holds Python's
defaults (D-3); a NULL options pointer is the `_INIT` value. Each list is a
pointer plus a count: NULL with count 0 is Python's empty default, NULL with a
nonzero count or a NULL element fails with `RLMESH_ERR_INVALID_ARGUMENT`. They
copy their inputs (a list element is retained: record handles are immutable,
R-11), validate nothing beyond C's own (a NULL string fails with
`RLMESH_ERR_INVALID_ARGUMENT`, a non-DICT `config` with `RLMESH_ERR_TYPE`), as
the dataclasses validate nothing (R-5). A `_get` index at or past `_len` fails
with `RLMESH_ERR_INVALID_ARGUMENT`; the scalar accessors of a NULL handle
return 0 (0.0, false) and `_len` returns 0. The records are handles, so
`_equals` is R-10's handle form. Equality and repr are the dataclasses'
(`py/recorder/schema.py:25-44,64-84,131-144`).

### Behaviour (every language)

- **Which loop.** A local `Model` runs `run` / `Model.run` on the native
  runtime loop. A `RemoteModel` and `RANDOM_SAMPLE` run on the session loop,
  as does every `Session` (a sandbox model will too, when sandbox parity
  lands with Remote's sandbox clients). `prefetch_lead != 0` on the
  session loop fails with ValueError before anything dials
  (`py/_models/base.py:1807`).
- **Episode budget.** `resolve_episode_budget` (`py/_models/_eval.py:178-195`)
  runs first everywhere: no `episodes` and no `seeds` is 1 episode; only
  `seeds` is `len(seeds)` (`[]` is 0); `episodes` with `seeds` of another
  length fails with ValueError. Zero episodes returns an empty `RunResult`;
  `Model.run` then never dials the env, still fires `on_run_start` and
  `on_run_end`, and its context keeps `contract` None
  (`py/_models/base.py:1213-1219`).
- **Trials.** Episode i walks `trial_index_base + i`, delivered as
  `reset(options={"trial_index": ...})` only to an env that declares the
  option, and recorded on `EpisodeResult.trial` whether or not the env
  declares it (RUN-P14); `trial` is None only under `NEXT_STEP` on the native
  loop, where the env restarts its own lanes
  (`crates/rlmesh/src/run/runtime/driver.rs:470-484`). `Session.reset(trial_index=)`
  on an env that does not declare it resets without it and warns
  (`UserWarning`, R-23).
- **Step bound.** A cap hit marks the episode `truncated`. Without
  `max_episode_steps`, the session loop and a native run whose driver owns
  resets (autoreset `DISABLED` or `UNSPECIFIED`, the edition's driver-owned
  modes) truncate at the edition default of 100,000
  steps (`py/_models/_eval.py:65`; `crates/rlmesh/src/run/runtime/driver.rs:1897-1900`,
  `crates/rlmesh-proto/src/lib.rs:256-260`). Under `NEXT_STEP` autoreset the env
  owns lane resets: no default bound applies, and explicit caps, seeds and a
  non-zero `trial_index_base` are refused at connect with ValueError
  (`crates/rlmesh/src/run/runtime/spec.rs:256-281`).
- **Validation order (RUN-5).** Checks that need only the options run before
  anything dials, with ValueError: `episodes` / `seeds` agreement,
  `execution_horizon` in 1..=1024 and, for a local `Model`, at most its
  `native_chunk`; `max_episode_steps >= 1`; `max_episode_seconds > 0` and not
  NaN (`+inf` = no cap); `prefetch_lead` 0 on the session loop; the `View`.
  Checks that need the peer run when it answers: a `RemoteModel`'s
  `native_chunk` at route resolution (ModelException with the server's code,
  `crates/rlmesh/src/model/engine.rs:1272-1299`), a vector env on the session
  loop (`num_envs > 1`, ValueError at connect, `py/_models/_resolve.py:74-86`),
  the autoreset refusals above, and on the native loop the two vector-env
  refusals below (ValueError at connect, RUN-P1).
- **Vector envs (native loop).** The budget bounds episode starts; lanes
  rolled past it go unscored. Driver-owned resets on a vector env need a lane
  endpoint (`subset_step`), which is driven as one single-lane group per lane;
  without one, `num_envs > 1` under a driver-owned mode is refused at connect
  with ValueError (`crates/rlmesh/src/run/runtime/spec.rs:319-329`, RUN-P1).
  A lockstep vector env (`num_envs > 1`, no `subset_step`) replays chunks per
  lane: a lane predicts only when its own buffer drains or its episode ends,
  and each step assembles one action from every lane's buffer
  (`crates/rlmesh/src/run/runtime/driver/env_ops.rs`, `lane_action`). With a
  prefetch lead and `execution_horizon > 1` it is refused at connect with
  ValueError, because a prefetching vector replays whole-batch
  (`crates/rlmesh/src/model/local.rs:99-107`, RUN-P1). Seeds are consumed one per episode start, indexed by episode slot
  (`crates/rlmesh/src/run/runtime/driver.rs:559-565,595-605`), so any `seeds`
  list that matches the budget is covered; no multiple of `num_envs` is
  required (RUN-P10). On the session loop a connected `num_envs` is always 1.
- **Hook order.** `on_run_start(context)`, then per episode
  `on_episode_start(episode, seed)`, `on_step(event)` zero or more times,
  `on_episode_end(result)`, then `on_run_end(result)`; vector episodes
  interleave. Hooks run serially and the env is idle while one runs (RUN-8).
  A hook error aborts the run. `on_run_end` fires exactly once, also on an
  error or a token cancel, with the completed episodes (a dropped Rust
  `_async` future fires no hook, R-18). The first error wins on both loops:
  the run's own error over one raised by `on_run_end`, which is swallowed, as
  Python's native loop does today (`py/_models/base.py:1234-1241`); on the
  session loop that error also wins over `on_run_end`'s and the model's
  `on_episode_end` for the last episode, and `on_run_end`'s over that
  `on_episode_end`'s (RUN-P11). On success an `on_run_end` error fails the
  run.
- **Index.** `EpisodeResult.index` and `StepEvent.episode` are 0-based; the
  runtime's 1-based ordinal is converted (`py/_models/base.py:1250-1253`).
- **RunContext before connect (RUN-6).** On the native loop `on_run_start`
  fires before the env is dialed: `contract` is None, `num_envs` is 1,
  `frame_sources()` returns no roles and no render source in every language
  (Python binds the context's env only after its loopback server starts,
  `py/_models/base.py:1210-1213,1364-1367`), and `read` fails with
  AdapterResolutionError (`py/_models/_eval.py:1580-1617`,
  `py/_models/_read.py:179-182`). Render becomes reachable only after
  connect, under RUN-7. A session connects before `on_run_start`.
- **A local env's edition (RUN-37).** A local env or factory is a participant
  like a served one: before a run or binding builds or serves it, its own
  declaration resolves by Core's chain (COR-6): the call's `workflow_edition`,
  `RLMESH_WORKFLOW_EDITION`, then the factory's (Python: also an env class's)
  `workflow_edition`, then, in Python, its project's `pyproject.toml`. An
  edition this build cannot drive fails with the `ValueError` class and
  serving's message, before the factory makes anything. A local env that
  declares nothing carries the model's resolved declaration.
- **Borrowing (R-17, X-7).** A run never closes the model. It releases what it
  made (the env relay for a local env (RUN-25), a factory-built env, its
  internal session, a connection it dialed). `close_env` shuts the caller's
  env: the wire close op for an address, `shutdown` for a handle, `close()`
  for a local env (`py/_models/base.py:1398-1414`). A remote handle that holds
  the env's single session slot makes a run fail with RuntimeError
  (`py/_models/base.py:1389-1397`). In C, a run or session over an
  `RLMeshEnv*` / `RLMeshVectorEnv*` that is already being served or driven
  fails with `RLMESH_ERR_RUNTIME`, and the handle is marked driven until the
  run returns or the session is freed, so a server cannot take it meanwhile
  (ENV-28; Env's C handle rules). C++ `Env&` / `VectorEnv&` targets pass the
  same handle and fail with `rlmesh::RuntimeError`.
- **Served-model targets.** `RemoteModel.session` refuses a set
  `instruction` or `trust_entrypoints` with ValueError
  (`py/_client/_remote_model.py:109-118`), then takes its env as follows: an
  address is dialed at creation and owned by the session; an `EnvServer`
  (Rust `&EnvServer`, C `rlmesh_env_server_target`, C++ `const EnvServer&`)
  is accepted, the model is bound with the server's `env_contract` and no env
  offer, and the session dials the server's address at its first env use and
  owns and closes that connection; a remote handle is used as is; a local
  env, vector env or factory is TypeError (`py/_client/_remote_model.py:126-158`;
  details in [Remote](remote.md)). It dials the model at creation
  (ConnectionError on failure). `RANDOM_SAMPLE` accepts both keywords.
- **Workflow edition.** Resolved by Core's chain; the model-class tier
  applies only to a local `Model` (`py/_client/_remote_model.py:122-125`).
  `selected_workflow_edition` on a session over a local env object fails with
  RuntimeError (`py/_models/_eval.py:951-957`).
- **Viewer.** The skip key truncates the current episode; quit truncates it
  and `Session.run` returns the partial result successfully
  (`py/_models/_eval.py:1214-1224,1466-1467`).
- **Session lifetime.** `Session.run` leaves the session open. `close()` is
  Python's normal `__exit__`: it holds the viewer unless the last `run`
  failed, fires the model's `on_episode_end` for an open episode (not the run
  hook), releases the model client, owned source and env, and returns the
  first release error (`py/_models/_eval.py:1483-1533`). Its contexts'
  `contract`, `num_envs`, `read` and `frame_sources()` then fail with
  RuntimeError too (RUN-7). `Session.run` also fires the model's
  `on_episode_end` for its last episode before returning, on success or error
  (`py/_models/_eval.py:1469-1477`; its error never replaces an earlier one,
  RUN-P11). `close()` is idempotent; afterwards every method fails with
  RuntimeError except `done` and `cancel_handle`. Drop, the C++ destructor and
  `rlmesh_session_free` act as `__exit__` on an exception: no hold, errors
  swallowed, bounded as R-17's "Session Drop" states. Rust Drop inside an
  async execution context (R-16's condition, a `spawn_blocking` closure
  included) follows that rule: the model's `on_episode_end` is queued through
  the `Model` (MDL-7) and a borrowed env is not closed even with `close_env`.
  A cancelled run ends its open episode as on any other error (R-18).
  `rlmesh.run` over a session closes it the same two ways
  (`py/_models/base.py:1813-1836`).
- **Misuse.** `reader()` with no items is TypeError
  (`py/_models/_eval.py:1272-1275`).
- **One run per model (RUN-9).** A second `run` on a `Model` while one is in
  progress, from any thread, fails at once with RuntimeError. Predicts from
  runs and sessions serialize on the model; another session on the same model
  may predict from a hook mid-run. A hook cannot drive its own running
  session (RUN-28). A served model (`Model(address)`, a `SandboxModel`) and
  `RANDOM_SAMPLE` are not held: each run joins the served model from a
  session of its own, which is how one served model answers many runs.
- **Many routes (Experimental).** Python's `Model.run_routes(envs, ...)`
  drives one route per env target at once, each as `run` would, and returns
  per route its `RunResult` or the exception it failed with; `RunResult.merge`
  joins them. Routes start together once all have connected (or 180 s after
  the first did), an env connect that fails transiently is retried for up to
  60 s, and a failed route never stops the others. The episode total splits
  over the routes in order, each walking the next block of trial ordinals, so
  with a `base_seed` the routes draw the episodes one route would. An
  in-process `Model` drives one route. Rust reaches it as
  `rlmesh::binding::routes` (R-25); C and C++ have no counterpart in v0.2.
- **Hook dispatch (RUN-8).** The sync entry points (`rlmesh::run`,
  `Model::run`, `Session::run`, every C and C++ run, and Python's `Model.run`
  through the facade, RUN-P12) call hooks outside any async execution context:
  the calling thread polls the driver in R-17's segments (the library's
  parking executor inside `Handle::enter`, never tokio's `block_on`) until the
  next relay event, runs the hook on its own stack with the driving flag
  clear, acknowledges, and resumes polling. Sync rlmesh calls from a hook are
  therefore allowed (R-16), including a session context's `render()` of a
  remote env (RUN-7). Hooks of a Rust `*_async` twin run inside the caller's
  executor and must not make blocking rlmesh calls: they fail with
  `Error::Runtime` (R-16), a session context's remote `render()` included; a
  local env's `render()` is a direct call and works. A sync rlmesh call from a
  `spawn_blocking` closure a hook starts is refused the same way (R-16).
- **Threading (C, C++).** Hooks run serially on the thread that called
  `rlmesh_run`, `rlmesh_model_run` or `rlmesh_session_run`. Inside its own
  hooks the running session allows only what a Rust hook can reach (RUN-28):
  the `RunContext` members `contract`, `num_envs`, `read` and `frame_sources`
  (C `rlmesh_session_*` of those names), `run_context` and `cancel_handle`
  (whose results a Rust hook holds as the context it received and a token
  cloned before the run), plus every `rlmesh_run_context_*`,
  `rlmesh_step_event_*` and value call. `reset`, `step`, `predict`, `run`,
  `close`, `reader`, `observation_roles`, `selected_workflow_edition` and
  `done` on it fail with RuntimeError (RUN-28, RUN-P7), as does `run` on the
  running model (RUN-9); `rlmesh_session_free` on it from its own hook is a
  caller error, unchecked, as Env's rule against `_free` from a callback.
  Other handles, another session on the same model included, may be used.
  Those own-hook refusals are a separate case from overlap, below. Handles may
  move between threads. An `RLMeshSession` (C++ `Session`) call that overlaps
  another call on the same session from another thread, or re-enters it
  outside RUN-28's own-hook case, fails with `RLMESH_ERR_RUNTIME` /
  `rlmesh::RuntimeError` (R-18's refusal of overlapping calls, R-21's misuse
  row), never UB; the exceptions are `rlmesh_session_cancel_handle` and
  `rlmesh_session_done`, which read state kept outside the per-call guard and
  may overlap any call from any thread (`done` still fails inside the
  session's own hooks, RUN-28), as Remote's accessors and `cancel_handle` do.
  A run's calls on its own session from its hooks, on the dispatching thread,
  are RUN-28's, not overlap. A canceller thread therefore calls
  `rlmesh_session_cancel_handle` once and `rlmesh_ext_cancel_token_cancel` on
  the result at any time. `RLMeshReader` (`rlmesh_reader_call`) and
  `RLMeshRunHooks` (each `rlmesh_run_hooks_on_*`, and a run's dispatch to it)
  refuse an overlapping or re-entrant call on the same handle the same way;
  `rlmesh_reader_roles_len` / `_get` read immutable state and may overlap any
  call. `RLMeshRecorder` serializes its calls on the internal lock that also
  guards the state its capture handles share (RUN-14), so its calls and its
  captures' hooks may run on any threads at once. `RLMeshRunResult`,
  `RLMeshRunContext` and the record and telemetry handles are immutable or
  internally synchronized and shareable. Model callbacks follow
  [Model](model.md).

## Python changes

| ID      | Change                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Justification                                                                                                                                                                                         |
| ------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| RUN-P1  | `Model.run` validates before dialing, with ValueError: `execution_horizon <= 1024` and `<= native_chunk` (today a model error at route resolve, `crates/rlmesh/src/model/engine.rs:1272-1299`; Python checks only `>= 1`, `py/_models/base.py:1179-1184`), `max_episode_steps >= 1`, `max_episode_seconds > 0` (today runtime-spec errors, `crates/rlmesh/src/run/runtime/spec.rs:242-249`, skipped when `episodes=0`), `prefetch_lead <= u32::MAX` (today `OverflowError` from the `u32` extraction, `pyrs/model.rs:833`), `max_episode_steps <= i64::MAX` (today `OverflowError` from the `Option<i64>` extraction, `pyrs/model.rs:829`; `Session.run` also refuses it, where today a larger int passes as an unreachable cap, `py/_models/_eval.py:1356`). The autoreset refusals (`spec.rs:256-281`), the vector-env refusal without `subset_step` (`spec.rs:319-329`) and the lockstep vector-env refusal of a prefetch lead with `execution_horizon > 1` (`Error::Internal` directly, `crates/rlmesh/src/model/local.rs:99-107`) raise ValueError at connect instead of `RuntimeError` (`InvalidSpec` falls to `Error::Internal`, `crates/rlmesh/src/model/local.rs:191`). `Session.run` resolves the budget before connecting (`py/_models/_eval.py:1364-1365`). | One validation order on both loops (RUN-5); native options structs validate at the call (R-6).                                                                                                        |
| RUN-P2  | `max_episode_seconds=NaN` fails with ValueError instead of meaning "no cap" (`py/_models/_eval.py:1358`, `crates/rlmesh/src/run/runtime/spec.rs:245`).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | C and Rust cannot tell NaN from a typo; `+inf` stays "no cap".                                                                                                                                        |
| RUN-P3  | A second `Model.run` while one is in progress fails with RuntimeError (RUN-9). Today overlapping runs share `_instruction`, `_trust_entrypoints` and `_native_run` (`py/_models/base.py:1206-1211`).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | Silent state corruption today; native languages need the same guard.                                                                                                                                  |
| RUN-P4  | The native relay's `action=None` fallback (`py/_models/_eval.py:1696`) becomes an internal error; `StepEvent.action` is never None.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | The runtime always sends an action (`crates/rlmesh/src/run/runtime/driver.rs:1040`).                                                                                                                  |
| RUN-P5  | Promote `FrameSources` (`py/_models/_view.py:29`) to a Stable `rlmesh` export, and register `rlmesh.recorder` (`WorkloadRecord`, `EpisodeRecord`, `MediaRef`, `SCHEMA`; `py/recorder/__init__.py:13-22`) as Stable in the surface snapshot; `ResultSet` and `EpisodeRecord.from_result` are labelled Internal. User (accepted default) (RUN-17).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | Stable members return these types; a native mapping needs a Stable target.                                                                                                                            |
| RUN-P6  | Served-model sessions validate before dialing, with ValueError (TypeError for a `view` of the wrong type, as `resolve_view`): `RemoteModel.session` (and `rlmesh.session` / `rlmesh.run` over a served model) checks `execution_horizon` in 1..=1024 and resolves `view` before dialing the env or the model. Today `execution_horizon` goes unchecked to `PyModelClient` as a `u32` (0 accepted, a negative is `OverflowError`; `py/_client/_remote_model.py:126-134`, `pyrs/model.rs:989-994`) and `view` is resolved in `Session._create` after both dials (`py/_models/_eval.py:860`). `rlmesh.run` on the session loop checks `episodes` / `seeds` agreement, `max_episode_steps`, `max_episode_seconds` and `trial_index_base` before creating the session; today `Session.run` checks them after `session()` has dialed (`py/_models/base.py:1813-1831`, `py/_models/_eval.py:1356-1365`).                                                                                                                                                                                                                                                                                                                                                                       | One validation order on both loops (RUN-5).                                                                                                                                                           |
| RUN-P7  | Inside its own `Session.run` hooks a session offers only the `RunContext` protocol: `contract`, `num_envs`, `read` and `frame_sources` keep working, and every other member (`reset`, `step`, `predict`, `run`, `close`, `reader`, `observation_roles`, `selected_workflow_edition`, `done`) fails with RuntimeError. Today `on_run_start` receives the session itself (`py/_models/_eval.py:1383`) and nothing guards re-entry, so a hook can step the env under the loop or query any member (RUN-28).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | Rust cannot reach a `&mut`-borrowed session from its hooks, which get only `Arc<dyn RunContext>`; the loop's state is corrupted today, and the hook protocol is `RunContext` (D-16).                  |
| RUN-P8  | `view="http:PORT"` accepts only ASCII digits for PORT. Today `int()` also takes a sign, `_` separators, inner whitespace and non-ASCII digits (`py/_models/_view.py:177-183`).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | One port grammar natively; `int()`'s leniency is incidental (D-16).                                                                                                                                   |
| RUN-P9  | `rlmesh.run`'s local-model guard resolves `view` first and refuses only a resolved view: `resolve_view(view) is not None` instead of `view is not None` (`py/_models/base.py:1779-1784`), so `view=False` is accepted as None is; a value of the wrong type stays TypeError (from `resolve_view`).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | `False` and None are one value natively (C NULL, `std::nullopt`); the guard's `is not None` is incidental (D-16).                                                                                     |
| RUN-P10 | Drop "a multiple of `num_envs`" from `Model.run`'s `seeds` docstring (`py/_models/base.py:1137-1138`): nothing enforces it, and seeds are consumed one per episode start by slot (Behaviour, Vector envs).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | Documentation states a rule no language has.                                                                                                                                                          |
| RUN-P11 | Two changes to `Session.run`'s `finally:` (`py/_models/_eval.py:1469-1481`): (1) when the run fails, an error from the model's `on_episode_end` for the last episode (`_end_episode()`) is swallowed and the run's own error re-raised, as `Model.run` does (`py/_models/base.py:1234-1241`); (2) on success, `on_run_end`'s error wins over `_end_episode()`'s. Today, when the run fails, `on_run_end`'s error is already swallowed (caught into `run_end_error`, which is raised only after the `finally:` completes normally), but an error from `_end_episode()` in the `finally:` replaces the run's, which survives only as `__context__`; on success, `_end_episode()`'s error, raised inside the `finally:`, replaces `on_run_end`'s.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | One first-error-wins rule on both loops (RUN-8); the two loops disagree by accident (D-16).                                                                                                           |
| RUN-P12 | `Model.run`'s hooks run on the thread that called `Model.run`, through the facade's sync relay (RUN-8), instead of on a tokio blocking-pool thread (`tokio::task::spawn_blocking`, `pyrs/hooks.rs:45-62`). Serial, awaited, first-error delivery is unchanged.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | Once Python's clients move onto the facade (P-8), a sync rlmesh call from a `spawn_blocking` closure is refused (R-16), so a hook's `RemoteModel` or `RemoteEnv` call, which works today, would fail. |
| RUN-P13 | `max_episode_seconds=float('inf')` means no cap on the native loop too: `Model.run` passes None to the runtime instead of `Some(inf)` (`py/_models/base.py:1226`, `pyrs/model.rs:830`), so a `NEXT_STEP` env accepts it as it accepts None. Today it is refused there, since the runtime refuses any set cap under `NEXT_STEP` (`crates/rlmesh/src/run/runtime/spec.rs:273-280`).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | `+inf` is "no cap" (RUN-P2) and natively maps to None; the refusal is incidental (D-16).                                                                                                              |
| RUN-P14 | Drop "and its `EpisodeResult.trial` stays `None`" from `Session.run`'s docstring (`py/_models/_eval.py:1342-1343`): `trial` is recorded whether or not the env declares the option (`py/_models/_eval.py:1391-1393,1450`), and is None only under `NEXT_STEP` on the native loop.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | Documentation states a rule no language has (Behaviour, Trials).                                                                                                                                      |

Unchanged: `Model.run` keeps no `view` keyword (RUN-4). The native-loop hook
relay keeps its semantics (RUN-8); only the thread its hooks run on changes
(RUN-P12).

## Current differences

### Rust

- No `run`, `session`, `Session`, `RunContext`, `RunHooks`, results, `Reader`,
  `FrameSources`, `View` or `Recorder` on the facade (G-7, G-12;
  the live viewer is on no facade; the recorder is Python-only,
  `py/recorder/`).
- `ModelWorker::run_local(self)` consumes the worker and closes the handler
  (`rs/model/worker.rs:263-324`; X-7, G-2), panics inside a runtime
  (`:270-277`; G-10) and needs `H: 'static` (`:263`; R-17). Becomes
  `Model::run(&self)` / `run_async`.
- `RunLocalOptions` (`rs/model/worker.rs:40-111`): `env_address` + `token`
  become `EnvTarget` (tokens: [Remote](remote.md)); `max_episodes` (None =
  until the env ends, G-1) becomes `episodes`; `base_seed` is removed and
  `episode_seeds` becomes `seeds` (G-4, G-5), with the `len(seeds)` check;
  `trial_index_base: Option<u64>` becomes `u64`; `max_episode_steps:
Option<i64>` becomes `Option<u64>` (ValueError above `i64::MAX`); `max_episode_seconds: Option<f64>`
  becomes `max_episode: Option<Duration>`; `prefetch_lead: u32` (`:83`)
  becomes `u64` (ValueError above `u32::MAX`, the runtime's bound);
  `close_model` is removed; add
  `hooks`, `instruction`, `trust_entrypoints`, `view`, `cancel`.
- `RuntimeReport` (`crates/rlmesh/src/run/runtime/spec.rs:436`) becomes
  `RunResult`; `EpisodeSummary` (`:403`): 1-based `episode_index` → 0-based
  `index`, `step_count` → `steps`, `cumulative_reward` → `reward`,
  `trial_index` → `trial`, `duration_ms: i64` → `duration_s: f64`,
  `env_index` dropped. `telemetry::Row`
  (`crates/rlmesh/src/run/runtime/telemetry/mod.rs:176`) flattens to
  `TelemetryRow`.
- `RuntimeHooks` (`crates/rlmesh/src/run/runtime/hooks/traits.rs:37`: async, 15
  callbacks, lifecycle errors best-effort) moves to `binding` (R-25); the
  facade adds the sync `RunHooks` and its relay (RUN-8).
- `Model` needs `&mut handler` (`rs/model/local.rs:29-36`): add the run slot
  and predict lock (RUN-9).
- `RemoteModel` is the per-env client (`rs/model/remote.rs:49,135`); its
  `session` / `session_async` and the env-agnostic handle are
  [Remote](remote.md)'s change.

### C

- `rlmesh_model_run_local(RLMeshModel*, const char* env_address, ...,
RLMeshRunReport*)` (`h:478`) becomes `rlmesh_model_run` and `rlmesh_run`
  taking targets and returning `RLMeshRunResult*`; it closes the model today
  (G-2).
- `RLMeshRunOptions` (`h:449-463`): add `struct_size` and
  `RLMESH_RUN_OPTIONS_INIT` (G-23); replace 0-sentinels with `has_*` (G-24);
  rename `max_episodes` / `episode_seeds` / `num_episode_seeds` and drop
  `seeded`, `base_seed`, `trial_indexed` (G-4, G-5); `execution_horizon` 0 is
  refused; `max_episode_steps` becomes unsigned; add `prefetch_lead`, `hooks`,
  `instruction`, `trust_entrypoints`, `view`, `workflow_edition`, `cancel`.
- `RLMeshRunReport` (`h:466-473`) is removed; `total_reward`,
  `terminated_episodes`, `truncated_episodes` have no replacement.
- `rlmesh_model_cancel` is terminal (`h:503-512`; X-8); overlapping runs are
  forbidden only by comment (`h:438-441`).
- Add targets, `RLMeshSession`, hooks, run context, results, step events,
  reader, frame sources, view and recorder (G-7, G-12).

### C++

- `Model::run_local` returns `Result<RunReport>` (`hpp:1011`) and becomes
  `Model::run` throwing (D-5).
- `RunOptions` (`hpp:887-909`) defaults `max_episodes = 0` and
  `execution_horizon = 0` (`hpp:891,899`); it takes Python's defaults and the
  C fields above.
- `RunReport` (`hpp:912`) is removed.
- Add `OptionalList<T>` (R-13) and everything C adds.

## Decisions

| ID     | Decision                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | Status                  |
| ------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------- |
| RUN-1  | Options structs are named for the call: `RunOptions` (`run`, `Model.run`), `SessionOptions` (`session`, `Model.session`, `RemoteModel.session`), `SessionRunOptions`, and `Recorder{,Add,Capture,Export,ToDict}Options`. One struct per Python signature family keeps the field names Python's.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | Settled                 |
| RUN-2  | Fields follow Python's keyword order except `episodes` before `seeds`, so `{.episodes = 2, .seeds = {0, 1}}` compiles under C++ designated-initializer order ([rules](rules.md#shapes)).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | Settled                 |
| RUN-3  | Rust `EnvTarget` has one blanket `From<&mut E: Env>`; a vector env and a factory use `EnvTarget::vector` / `EnvTarget::factory`. Coherence rejects a second blanket impl over another trait; the common single-env call stays `model.run(&mut env, ..)`. C and C++ use one constructor or overload per kind.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | Settled                 |
| RUN-4  | `Model.run` keeps Python's surface: the native loop has no viewer; a set `view` with a local `Model` fails with TypeError, as `rlmesh.run` does today (`py/_models/base.py:1780-1784`). The alternative, a native-loop viewer in every language, is a new feature.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | User (accepted default) |
| RUN-5  | Validate what the options alone decide before dialing; validate what the peer decides (remote `native_chunk`, vector or autoreset env) when it answers, with the class the peer's failure has.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | Settled                 |
| RUN-6  | A pre-connect `RunContext` behaves as Python's: `contract` None, `num_envs` 1, empty `frame_sources`, `read` AdapterResolutionError.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | Settled                 |
| RUN-7  | Contexts are shared handles (`Arc`, `shared_ptr`, C `_clone`) that stay valid for the handle's whole life, so a kept clone never dangles. A native run's context (`Model::run`, or `run` over a local `Model`) answers `contract`, `num_envs` and `read` for its whole life, also after its run returns, as Python's `NativeRunContext` does. A session's context answers them while its session is open; once the session has closed or been dropped / freed, `contract`, `num_envs`, `read` and `frame_sources()` on it fail with RuntimeError, as Python's session, which is the context it passes (`py/_models/_eval.py:1383`), raises `session is closed` from `_require_open` / `_ensure_connected` (`:881-887,1238-1251,1293`). Render reach follows Python's two loops. A session's context reaches a remote env (an address, `EnvServer` or remote handle) by a wire call on the session's connection whenever it is open and no run op is in flight on it: during a hook dispatch of its `Session::run`, and at any time the session is not running, as Python's `Session` renders whenever it is not running (`py/_models/_eval.py:1248-1251`). A native run's context (`Model::run`, or `run` over a local `Model`) has a render source only for a local env object: over an address, `EnvServer` or remote handle its `frame_sources()` lists none, as Python binds `NativeRunContext`'s env only on the local-env path (`py/_models/base.py:1364-1367`) and documents it (`py/_models/_eval.py:441-444`, `py/recorder/hooks.py:9-10`, `py/recorder/recorder.py:166-168`). A local env object (a native run's relay or a session's borrowed env) is reached only during a hook dispatch and only from the dispatching thread, through the env relay's lent borrow (RUN-25, RUN-30). Elsewhere `render` fails with RuntimeError (a run's own op in flight, a session that has closed, a local env outside a dispatch or from another thread, RUN-25), and `frame_sources()` called on an open session's context or on a run's context where render is unreachable returns no render source (`render_label` and `render` None), as Python's protocol lists the thunk "when one is reachable" (`py/_models/_eval.py:441-444`). `Session::run_context` connects first.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | Settled                 |
| RUN-8  | Native hooks run serially on the caller: the driver gets a `'static` relay holding a channel sender and waits for each event's acknowledgement. The sync entry points poll the driver in R-17's segments (the library's parking executor inside the library runtime's `Handle::enter`, never tokio's `block_on`) only until the next event, then run the hook outside any runtime context and acknowledge, so a hook may make sync rlmesh calls (R-16, R-17); an `*_async` twin runs the hooks inside its own future, in the caller's executor, where blocking rlmesh calls fail with `Error::Runtime`. Every Running `_async` future (`run_async`, `session_async`, each `Session::*_async`) wraps each poll in the library runtime's `Handle::enter` (R-17, as Remote's RMT-7), because the driver spawns env ops on a `JoinSet` and arms `tokio::time::timeout` (`crates/rlmesh/src/run/runtime/driver.rs:697,969-971`), which panic when polled outside a tokio context; so the twins run under any executor (`futures::executor::block_on` included), and the `JoinSet`'s abort-on-drop gives R-18's drop semantics. The first error cancels the driver and wins. Python's `Model.run` uses the same sync relay: the binding calls the facade's sync `Model::run` with the GIL released and runs each Python hook on the thread that called `Model.run`, between segments, reattaching the GIL, so a Python hook's sync rlmesh calls (a `RemoteModel` session's `predict`, a `RemoteEnv.render`) pass R-16's check once Python's clients move onto the facade (P-8). Today's `spawn_blocking` delivery (`pyrs/hooks.rs:45-62`) would be refused there (R-16), so it goes (RUN-P12); the serial, awaited, first-error semantics are unchanged.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | Settled                 |
| RUN-9  | One run per `Model` at a time (RuntimeError, never queued); predicts serialize instead of failing, so other sessions on the model keep working mid-run, from hooks too (RUN-P3). A hook re-entering its own session is RUN-28.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | Settled                 |
| RUN-10 | Result fields keep Python's names and units (`duration_s`, `predict_ms`, `step_ms` as `f64`); R-3's Duration row covers `*_seconds` inputs only, hence `max_episode`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | Settled                 |
| RUN-11 | `View.backend`, `View.format` are R-9 enums; `hold` is `ViewHold` (Rust, C) or `std::variant<bool, duration>` (C++); `archive` is `Option<bool>` (`"zip"` = true, `"folder"` / `"dir"` = false, `py/recorder/export.py:25-35`). `TelemetryRow` text fields stay `String`: its constructor accepts any text (R-9).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Settled                 |
| RUN-12 | `View` is plain data: `validate()` plus validation at the consuming call, before dialing, with Python's ValueError. A struct literal cannot validate.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | Settled                 |
| RUN-13 | `Recorder` is in scope (R-26): the bundle writer and AV1 stager move behind the facade; Python keeps its API.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | Settled                 |
| RUN-14 | C hooks are a handle (`rlmesh_run_hooks_new`, R-20) so `Recorder.capture` can return one. The capture handle holds a strong reference to the recorder's shared state; freeing the recorder leaves it valid, and `rlmesh_run_hooks_free` releases it. C++ `capture` wraps that handle. The `rlmesh_run_hooks_on_*` calls drive any hooks by hand, as Python can.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | Settled                 |
| RUN-15 | `Reader.__call__` returns the shared dict (`Metadata`, C DICT value); its iteration order is Core's; `roles()` keeps declaration order.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | Settled                 |
| RUN-16 | Runtime per-op deadlines (`RuntimeLimits`, `crates/rlmesh/src/run/runtime/spec.rs`) stay off the shared surface; Python exposes only `max_episode_seconds`. If exposed natively they go in `ext` (R-25).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | Settled                 |
| RUN-17 | `FrameSources` and the recorder records become Stable in Python (RUN-P5).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | User (accepted default) |
| RUN-18 | Native `WorkloadRecord` values are snapshots; Python's mutable dataclass shares state with the recorder, which a C copy cannot.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | Settled                 |
| RUN-19 | Recorder capture warnings never abort a run, even when the handler fails: Python swallows them on purpose (`py/recorder/hooks.py:72-83`). The one exception to R-23's warnings-as-errors.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | Settled                 |
| RUN-20 | C `video_info_keys` NULL means Python's default pair (the parameter has no None); non-NULL with count 0 is `()`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | Settled                 |
| RUN-21 | `StepEvent.action` is never optional (RUN-P4).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | Settled                 |
| RUN-22 | Python's "pass a `Model` subclass class" source (`py/_models/base.py:1703-1735`) has no counterpart: types are not values natively.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | Settled                 |
| RUN-23 | Rust hook errors are plain `rlmesh::Error` (R-12); no `Error::Hook` wrapper.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | Settled                 |
| RUN-24 | `Session.reset(trial_index=)` is signed (`Option<i64>`, C `const int64_t*`): Python passes any int through (`py/_models/_eval.py:1043-1045`), and Env keeps `trial_index` signed.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Settled                 |
| RUN-25 | Implementation note (user, 2026-10-15): the Rust facade relays a borrowed local env through an in-process loopback `EnvServer` whose lane runs each op back on the caller; this is accepted, as it is observably identical to the relay described next. Original design: a local env reaches the native driver through an env relay, never a loopback server: the driver requires `E: RuntimeEnv + Clone + 'static` and spawns env ops on a `JoinSet` (`crates/rlmesh/src/run/runtime/driver.rs:443-446,697,969`), and `EnvServer::new` needs `'static` (Env), so neither can hold `&'a mut E` or a C `RLMeshEnv*` borrowed for the call. The relay is a `'static`, `Clone` `RuntimeEnv` holding a channel sender; each `reset`, `step`, `close` and `render` is a request with a one-shot reply. The calling side (the sync caller between driver segments (R-17), or the `_async` future) receives env requests and hook events on one queue and runs them on the borrowed env one at a time, in arrival order: vector lanes and in-flight lane ops wait in the queue, so a borrowed env never runs two ops at once and is idle while a hook runs. During a hook dispatch the caller lends the borrowed env to the library context, whose `render()` calls the env directly on the caller's thread (RUN-7). The lent borrow is reachable only from the dispatching thread while that dispatch runs: the context's lend slot holds the dispatch's thread id and the env pointer under a lock; `render()` reads both under that lock and fails with RuntimeError, before touching the env, when the slot is empty or the calling thread is not the dispatching one (a clone handed to a scoped thread, a C++ `std::thread` or another C thread), and it takes the pointer out of the slot for the call and puts it back after, so a render re-entered from inside the env's own `render` finds it empty and fails the same way. The library fills the slot just before calling the hook and clears it on its own control path right after, also when the hook panics or unwinds (Rust `catch_unwind` around the hook; the C++ trampoline catches before returning to C), never through a guard the hook could leak (RUN-30). So `&mut E` is never reached from two threads, and `E: Send` suffices. The same rule holds for a C or C++ library context. The relay's contract is derived once from the env's own members (spaces, `render_mode`, `metadata`, `id`; a factory's captured tags and `reset_options`, RUN-26), with no wire round trip. An env error surfaces as it would through Python's loopback server (`py/_models/base.py:1342-1360`): R-21's `EnvironmentException` with Env's code (`INTERNAL` unless recoverable). A factory-built env uses the same relay. Addresses, `EnvServer` and remote handles need no relay: the driver uses the connection's own `'static` channel. Python keeps its loopback server. | Settled                 |
| RUN-26 | `EnvTarget<'a>` and `ModelTarget<'a>` are structs with private representation, built only by the `From` impls and constructors in the targets table. `EnvTarget` holds one of: an owned address `String`; `&'a EnvServer`; `&'a mut RemoteEnv`; `&'a mut RemoteVectorEnv`; `&'a mut (dyn Env + Send + 'a)`; `&'a mut (dyn VectorEnv + Send + 'a)`; or an erased factory. `EnvFactory: Sized` with associated functions is not dyn-compatible (Env), so `EnvTarget::factory` erases `F` at construction: it captures `F::tags()`, `F::tag_params()`, `F::reset_options()`, `F::workflow_edition()` and the fn pointer `F::tags_for`, and boxes `&'a mut F` as a private object-safe `prepare` / `make_env` (stamping) trait object (`Box<dyn ErasedFactory + Send + 'a>`). It calls `make_env` only when the run needs an env, so zero episodes builds none. A run or session never calls the factory's `close()`, as Python's `run` / `session` do not (`py/_models/base.py:1407-1414`, `py/_models/_connect.py:97-100,161-169`); it closes only the env it built, so the erased object has no `close`. Every borrowed variant is `Send`, so `run_async` / `session_async` futures are `Send`. `ModelTarget` holds `&'a Model`, `&'a RemoteModel` or `RandomSample`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | Settled                 |
| RUN-27 | C targets are frozen by-value structs (R-19's by-value rule), with no `struct_size`: `typedef struct RLMeshModelTarget { RLMeshModelTargetKind kind; const void* handle; } RLMeshModelTarget;` and `typedef struct RLMeshEnvTarget { RLMeshEnvTargetKind kind; const void* handle; const char* address; } RLMeshEnvTarget;`. `RLMeshModelTargetKind` is `INVALID = 0`, `MODEL = 1`, `REMOTE_MODEL = 2`, `RANDOM_SAMPLE = 3`; `RLMeshEnvTargetKind` is `INVALID = 0`, `ADDRESS = 1`, `ENV_SERVER = 2`, `REMOTE_ENV = 3`, `REMOTE_VECTOR_ENV = 4`, `ENV = 5`, `VECTOR_ENV = 6`, `ENV_FACTORY = 7` (constants `RLMESH_MODEL_TARGET_KIND_*`, `RLMESH_ENV_TARGET_KIND_*`, R-9). `handle` is NULL for `ADDRESS` and `RANDOM_SAMPLE`; `address` is used only by `ADDRESS`. A zeroed target (`INVALID`), a NULL handle or address, or an unknown kind fails the consuming call with `RLMESH_ERR_INVALID_ARGUMENT`. The `_target` constructors cannot fail and copy nothing: the address and handles are borrowed until the consuming call returns, and a session copies the address at creation. `RLMESH_RANDOM_SAMPLE` is `((RLMeshModelTarget){RLMESH_MODEL_TARGET_KIND_RANDOM_SAMPLE, NULL})` in C and `(RLMeshModelTarget{RLMESH_MODEL_TARGET_KIND_RANDOM_SAMPLE, nullptr})` under `__cplusplus`. A new kind is additive; the layout changes only with an ABI generation.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | Settled                 |
| RUN-28 | On its own running session a hook may use only what a Rust hook can reach, in every language: the `RunContext` members (`contract`, `num_envs`, `read`, `frame_sources`), and in C and C++ `run_context` and `cancel_handle`, whose results a Rust hook already holds (the context it received, a token cloned before the run). Every other member (`reset`, `step`, `predict`, `run`, `close`, `reader`, `observation_roles`, `selected_workflow_edition`, `done`) fails with RuntimeError (C, C++, Python by RUN-P7); Rust gets this by construction, since `Session::run(&mut self)` holds the session and the hook receives only `Arc<dyn RunContext>`. C `rlmesh_session_done` is therefore fallible. Python's ability to drive or query the session object under its own loop is accidental; its hook protocol is `RunContext` (D-16).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | Settled                 |
| RUN-29 | Structs the library fills for a callback (`RLMeshEpisodeResult`, `RLMeshStepEvent`) set `struct_size` to the library's own `sizeof`; the callback reads only covered whole fields and treats an uncovered known field as its `_INIT` value. This is R-19's "Lent structs" bullet.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Settled                 |
| RUN-30 | A library context reaches a local env object's `render()` only during a hook dispatch and only from the dispatching thread (RUN-25), in every language; Python's contexts render a local env at any time and from any thread (`py/_models/_eval.py:1248-1251,1616-1617`). A context is a `'static` shared handle (`Arc<dyn RunContext>`, R-12) and cannot hold a session's or run's `&'a mut` env borrow outside the lent window (RUN-25); lending it through a shared slot cleared on Drop is unsound under `mem::forget`. C and C++ follow Rust, since the C ABI is the same session (D-2). Consequence: `Recorder.capture(session=ctx)` driven by hand outside a run over a local env records image roles but no `render()` frame natively, because the context's `frame_sources()` omits the unreachable render source (RUN-7); recording the render frame needs the hooks dispatched by `Session::run` / `run`. `Session::frame_sources()` itself, which borrows the session, renders a local env at any time the session is not running. A session's context over a remote env renders outside a dispatch; a native run's context over a remote env has no render source (RUN-7).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | Settled                 |
| RUN-37 | A run or binding resolves a local env's or factory's own edition declaration (COR-6) before it builds or serves it, and refuses one this build cannot drive with serving's error, in every language; declaring nothing carries the model's declaration. Before, the loopback server took only the model's, so a factory's retired edition ran unrefused.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | Settled                 |

### Review notes

- Applied r1-run 1 (RUN-3), 2 (R-16, R-17: no owned-env or `Arc<Mutex<E>>`
  `_async` input, no spawn of borrowed state, Drop detaches only owned
  cleanup), 3 (RUN-5), 4 (RUN-6), 5 (Recorder option structs, `task`,
  `config`, `session`, `recorded_at`, the `EpisodeResult` / `StepEvent` C
  layouts and the record types), 6 (RUN-14), 7 (step bound qualified), 8
  (RUN-8: the relay is new; Python uses `spawn_blocking`).
- Applied r1-run defaults: `&mut` local envs; validate when consumed plus
  `validate()` (RUN-12); overlap guard in Python too (RUN-P3); export
  `FrameSources` and the records (RUN-17, promoted by the user); closed choices as
  enums (RUN-11); Python's result units (RUN-10); runtime deadlines in `ext`
  (RUN-16); Recorder in scope (RUN-13); reserved words take `_` (R-4,
  `export_`).
- Rejected review (r1-run default "shared sync refs remote"): R-11 and R-17
  make `RemoteEnv` and `RemoteVectorEnv` exclusive, borrowed `&'a mut`; only
  `RemoteModel` and `EnvServer` are shared `&'a`.
- Consistency pass: `num_envs` is `u64` / `uint64_t`, as on `EnvContract`
  and `VectorEnv` (R-5: counts); `EnvContract` links to Env, its owner.
- Removed open questions answered by rules: env borrowing (R-17), keyword
  collisions (R-4), `*args` (R-6), union and closed-string parameters (R-9,
  RUN-11).
- Applied r2-run: 1 (hook dispatch outside the runtime context, RUN-8),
  2 (no re-entry of the running session, RUN-28, RUN-P7), 3 (env relay,
  RUN-25; loopback dropped), 4 (`EnvTarget` representation and `Send`
  constructors, RUN-26), 5 (C target layouts, borrowed address, RUN-27),
  6 (sandbox targets deferred with Remote's sandbox clients), 7 (RUN-P6),
  8 (15 `RuntimeHooks` callbacks), 9 (citations; `RANDOM_SAMPLE` repr),
  10 (C++ `std::optional<ext::CancelToken>`), 11 (callback-struct sizing,
  RUN-29; `RLMeshStepEvent` layout), 12 (`parse` whitespace, port grammar,
  RUN-P8; `False` = None), 13 (`INVALID = 0` on `RLMeshViewFormat` and
  `RLMeshViewHold`), 14 (`Session.run` ends its last episode), 15
  (`prefetch_lead` `u64` with bound, RUN-P1; C Shape failure branch).
  Rules r2 cross-file notes applied: Rust `export_` (R-4) and `export`'s
  `OSError`; `on_run_end` on a token cancel only (R-18).
- Cross-file (r2): rules.md — R-19: add a rule for structs the library fills
  and passes to a callback (`struct_size` = the library's `sizeof`; the
  callee reads only covered whole fields, uncovered known fields are `_INIT`),
  as RUN-29 states.
- Cross-file (r2): rules.md — R-17 "Borrowed futures are driven on the
  caller": the sync method blocks on the library runtime in segments; hooks
  and relayed env ops run on the caller between segments, outside any runtime
  context, so a hook may make sync calls (RUN-8, RUN-25).
- Cross-file (r2): core.md — COR-7 cites "the loopback server `run` stands
  up"; natively the env relay (RUN-25) takes that role: a local env reached by
  `run` is resolved by the caller and does not warn.
- Applied r3-run: 1-2 (C++ `EnvTarget` from `const char*`, `const
std::string&`, `std::string_view`, and `EnvFactoryBase&`), 3 (Env's r2
  cross-file note: `EnvFactoryBase&`; C run or session refuses an env handle
  already served or driven and marks it driven, ENV-28, Borrowing bullet),
  4 (`RemoteModel.session` accepts `EnvServer`), 5 (no pre-connect render,
  RUN-6), 6 (vector-env seeds: no multiple of `num_envs`; RUN-P10), 7 (`_async`
  futures poll inside `Handle::enter`, RUN-8), 8 (remote render outside a
  dispatch when idle; local-env limit and the Recorder by-hand case, RUN-7,
  RUN-30), 9 (C++ `ReadFn` with identity equality), 10 (calls allowed inside
  a session's own hooks), 11 (`view=False`, RUN-P9), 12 (session `cancel`
  retained, `cancel_handle` semantics; C++ `cancel` is
  `std::optional<ext::CancelToken>`, which model.md now matches), 13 (full C
  prototypes: read items, `RLMeshRunContextVtable`, fallible `contract` /
  `num_envs`, `RLMeshFrameSources`, lifetimes), 14 (`max_episode_steps` above
  `i64::MAX` is ValueError, RUN-P1), 15 (value-struct traits; record field
  types), 16 (`Reader::new` / `rlmesh_reader_new`), 17 (`DISABLED` or
  `UNSPECIFIED`), 18 (`export` after `close()` is RuntimeError).
  Rules r3 cross-file notes applied: RUN-29 cites R-19 "Lent structs"; C
  token `RLMeshExtCancelToken`; Session Drop inside a runtime and a cancelled
  run's episode (Session lifetime); C hook error classes (R-12); RUN-8's
  segment executor.
- Cross-file (r3): remote.md — `RemoteModel.session` `env` row (line 248):
  C++ `const EnvServer&` (not `EnvServer&`), matching Running's `EnvTarget`.
- Cross-file (r3): rules.md — R-18: record that every C++ `cancel` options
  field is `std::optional<ext::CancelToken>` (copy shares the token), and
  that a `SessionOptions.cancel` token is retained by the session and is what
  `cancel_handle()` returns, while a per-call `cancel` also applies to its
  call (Running, `SessionOptions` notes).
- Applied r4-run: 1 (first error wins on the session loop too: RUN-P11, Hook
  order and Session lifetime bullets), 2 (native-loop contexts have no render
  source over a remote target, as Python's `NativeRunContext`; wire render
  only for session contexts: RUN-7, RUN-30, Hook dispatch bullet), 3 (inside
  its own hooks a session offers only what a Rust hook reaches: `RunContext`
  members, plus C/C++ `run_context` and `cancel_handle`; `reader`,
  `observation_roles`, `selected_workflow_edition` and `done` fail with
  RuntimeError; C `rlmesh_session_done` fallible: RUN-28, RUN-P7, Threading),
  4 (record constructors, `_equals` / `_repr`, C++ operators), 5
  (`FrameSources` equality and repr, C++ `RenderFn`, C++ lifetime; native
  callable repr `<function>`), 6 (`cancel_handle` works after `close()`), 7
  (`+inf` = Rust `None`; oversize finite durations saturate; `View` hold), 8
  (capture retains `session`, copies the rest), 9 (`RLMeshRunHooksVtable` and
  exact hook prototypes; `const RLMeshRunContext*` throughout, incl.
  `RLMeshStepEvent.context` and capture `session`), 10 (RUN-25 "driver
  segments"), 11 (citations `spec.rs:242-249`, `:245`, `h:449-463`).
- Applied r5-run: 1 (Python's `Model.run` hooks move off `spawn_blocking`
  onto the facade's sync relay on the calling thread: RUN-8, RUN-P12, Hook
  dispatch bullet), 2 (lockstep vector env with `execution_horizon > 1` is
  ValueError at connect: Vector envs and Validation order bullets, RUN-P1),
  3 (`+inf` = no cap on Python's native loop too, RUN-P13), 4 (negative `View`
  hold is ValueError), 5 (`StepEvent` derives only `Clone`; `Debug` and
  `PartialEq` by hand), 6 (`RenderFn` is a struct whose equality uses a
  construction id, not a ZST box address), 7 (`on_run_end` result borrowed;
  `rlmesh_run_result_clone`), 8 (`Session.run` `trial` docstring, RUN-P14;
  Trials bullet), 9 (capture's vector-env ValueError; no `render()` frames and
  no per-step warning under an `_async` twin over a remote env, by RUN-8;
  the run-end warning corrected in r6).
  Rules r4 cross-file note applied: Session lifetime names R-16's condition
  (a `spawn_blocking` closure included) for Rust Drop; Hook dispatch refuses
  a sync call from a `spawn_blocking` closure.
- Cross-file (r5): rules.md — E-3 "Sync and async": add that a Python hook
  under `Model.run` that makes a sync `RemoteModel` call (a session
  `predict`) runs, on the thread that called `Model.run` (RUN-P12).
- Applied r6-run: 1 (record and `RunResult` C constructors take required
  fields positionally and defaulted ones in R-6 options structs with `_INIT`:
  `RLMeshMediaRefOptions`, `RLMeshEpisodeRecordOptions`,
  `RLMeshWorkloadRecordOptions`, `RLMeshRunResultOptions`; "C has no
  defaults" removed), 2 (Threading: a `Session` call overlapping another
  from another thread is `RLMESH_ERR_RUNTIME` / `rlmesh::RuntimeError`, never
  UB, except `cancel_handle` and `done`; `RLMeshReader` and `RLMeshRunHooks`
  refuse overlap; `RLMeshRecorder` serializes internally), 3 (RUN-25, RUN-7,
  RUN-30: the lent local env is reachable only from the dispatching thread
  during the dispatch; other threads and re-entry fail with RuntimeError
  before touching the env; the library clears the slot on its own control
  path, unwinds included), 4 (RUN-7: a session's context fails `contract`,
  `num_envs`, `read`, `frame_sources()` with RuntimeError once its session
  has closed or been freed, as Python's session does; a native run's context
  keeps working; `RunContext` note and Session lifetime bullet), 5 (capture
  under an `_async` twin over a remote env: no per-step warning, but
  `on_run_end` warns that the render camera captured no frames, RUN-19), 6
  (RUN-P11 states today's behaviour and the two changes exactly), 7
  (`FrameSources` `Eq` + `Hash`, C++ `std::hash<FrameSources>` and
  `std::hash<RenderFn>`; C none), 8 (RUN-26: the erased factory has no
  `close`; a run never closes the factory), 9 (full C prototypes for
  results, telemetry rows, records, `View`, `StepEvent`, reader roles and
  recorder `workloads` / `close`; sized-struct `_equals` for
  `RLMeshEpisodeResult`, `RLMeshStepEvent`, `RLMeshView` take the status
  form, ADP-29). Adapters' r5 cross-file request (sized-struct `_equals`)
  is done.
- Rejected review (r6, rules.md cross-file note asking that
  `rlmesh_workload_record_equals`, `rlmesh_episode_record_equals` and
  `rlmesh_media_ref_equals` take the status form): the records are opaque
  immutable handles (`RLMeshWorkloadRecord*`, `RLMeshEpisodeRecord*`,
  `RLMeshMediaRef*`, read through accessors; Recorder records C block), not
  sized structs, so R-10's own text gives them the handle form, `bool` with
  NULL → false; only `RLMeshEpisodeResult`, `RLMeshStepEvent` and
  `RLMeshView` are sized structs here and now take the status form.
- Cross-file (r6): rules.md — the r6 cross-file note to running.md (Review
  notes) lists `rlmesh_workload_record_equals`, `rlmesh_episode_record_equals`
  and `rlmesh_media_ref_equals` among sized-struct `_equals`; they are handle
  `_equals` (opaque record handles) and stay `bool` per R-10; drop them from
  that list and add `rlmesh_view_equals`.
