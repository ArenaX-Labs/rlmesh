# Language parity

Status: Reviewed (Opus rounds 2–6); user decisions settled 2026-10-15;
implemented in Python, Rust, C (ABI 5) and C++17 (tested also at C++20; D-5
amended 2026-10-16).

RLMesh is one library in four languages: Python (the reference), Rust (the
`rlmesh` facade crate), C (`crates/rlmesh-capi/include/rlmesh.h`) and C++
(`rlmesh.hpp`, wrapping C one to one).

Python's Stable surface
(`python/rlmesh/tests/api_surface/snapshots/api_surface.json`, labels in
[compatibility](https://rlmesh.dev/docs/releases/compatibility/)) defines the nouns, verbs, defaults and
field names. The wire contract is the realtime session protocol in
`crates/rlmesh-session-core/proto/`, and this spec does not change it.

## Sessions in 0.2

Python 0.2 serves and dials envs and models only on v2 session addresses
(`[host/][session/]participant`, the protocol's lockstep clock). The C ABI
follows it in the shared Rust core, so C, C++ and Unreal do too:

- An env server and `rlmesh_model_serve` take a participant address
  (`:0/env`, `host:port/session/name`); with no address an env server is
  `:0/env`, as Python's `EnvServer` is. A run, a remote env and a remote
  model dial session addresses; a run refuses a v1 endpoint and an open
  remote env handle with Python's errors. An env's builtin exception class
  (`ValueError`) arrives as a Python env's does.
- Arrays in metadata (info, reset options) travel as arrays in every
  language: a NumPy array, an `rlmesh.Tensor` and a native `Tensor` alike
  (COR-P10, COR-26).
- V1 endpoint addresses and their options are removed in every language:
  remote shutdown, idle and drain timeouts, endpoint tokens, TLS CA files
  and endpoint API keys. The platform HTTP client retains its own key.
- C ABI 6 takes Python 0.2's names: a model bound to one env is a `Binding`
  (`rlmesh_model_bind`, `rlmesh_bind` for `RANDOM_SAMPLE`, C++
  `Model::bind`), stepped with `reset(seed, options)` and `step(action)` (no
  action: the model's); a served model is a `Model` built from its
  participant address (`rlmesh_model_from_address`, `Model::from_address`).
  A binding has no predict, run, hooks, view or cancel token; Python's
  `Model.bind` hooks and view have no native user yet. The area files still
  describe 0.1's `Session` and `RemoteModel`, and their samples v1 endpoints.
- `python/rlmesh/tests/conformance/native_gate.py` runs the Gymnasium gate's
  rows over each language's env, model and clients against Python 0.2:
  `test:cxx` for C++ and the Unreal plugin's game-thread env.

## How to read

1. Start with [rules](language-parity/rules.md): the translation table, the
   options-struct and async rules, C struct sizing, the one error matrix,
   warnings, fencing, decisions, Python changes, shapes, known gaps and the
   enforcement.
2. Then read the area you work on. Each area maps every Stable Python symbol
   it owns to Rust, C and C++, and lists its own Python changes and current
   differences. A symbol shared by several areas has one owner (rules R-27);
   the others link to it.
3. IDs are stable: `R-n` rules, `D-n` decisions, `P-n` Python changes, `X-n`
   cross-cutting changes, `G-n` gaps, `E-n` enforcement. Area files use
   `<AREA>-n` for decisions and `<AREA>-P<n>` for Python changes (`COR`, `SPC`,
   `ENV`, `MDL`, `RUN`, `RMT`, `ADP`). Cite them in code review and commit
   messages.
4. "User (accepted default)" marks a default the user accepted on
   2026-10-15. Every one is listed under
   [Decisions accepted by the user](#decisions-accepted-by-the-user).

## Files

| File                                       | Covers                                                                                                                            |
| ------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------- |
| [rules.md](language-parity/rules.md)       | Rules, decisions, error matrix, warnings, Python changes, shapes, known gaps, enforcement                                         |
| [core.md](language-parity/core.md)         | `Value`, `Metadata`, error detail fields, workflow editions, describe, build info                                                 |
| [spaces.md](language-parity/spaces.md)     | Spaces, `SpaceSpec`, space values and `Tensor`                                                                                    |
| [env.md](language-parity/env.md)           | Env authoring and serving: `Env`, `VectorEnv`, `EnvFactory`, `Variant`, `EnvServer`, `ServeOptions`, `EnvContract`, `trial_index` |
| [model.md](language-parity/model.md)       | Model authoring: `Policy`, `Model`, `PredictContext`, `SpecArg`, `NO_ADAPTER`                                                     |
| [running.md](language-parity/running.md)   | `run`, `session`, `Session`, run and env targets, `RunContext`, `RunHooks`, results, `View`, `Recorder`, `RANDOM_SAMPLE`          |
| [remote.md](language-parity/remote.md)     | `RemoteEnv`, `RemoteVectorEnv`, `RemoteModel`, their options, sandbox clients                                                     |
| [adapters.md](language-parity/adapters.md) | `EnvTags`, `ModelSpec`, `ObservationRoles`, transforms, `tag`, `resolve`, `Adapter`                                               |

## Decisions accepted by the user

On 2026-10-15 the user accepted every default below as implemented. They are
settled; reversing one is a spec change.

| ID     | Question                                                                                                                  | Default                                                       |
| ------ | ------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------- |
| D-9    | Is `sanitize_metadata` relabelled Bridge, with no native counterpart?                                                     | Yes (P-7)                                                     |
| COR-2  | Does `Metadata` keep insertion order like a Python `dict`, rather than sorting keys?                                      | Insertion order                                               |
| COR-4  | Is `is_recoverable` false for every class but Environment and Model (no transport retry flag)?                            | Yes                                                           |
| COR-14 | Keep `kind` on native describe as a cross-check, and make Python refuse a contradicting `kind`?                           | Yes (COR-P1)                                                  |
| SPC-6  | Does `Box.contains` check the shape exactly?                                                                              | Yes (SPC-P7)                                                  |
| SPC-7  | Are non-integral bounds on integer or bool Box dtypes refused instead of truncated?                                       | Refused (SPC-P6)                                              |
| SPC-8  | Does a typed-uniform Box read `low` / `high` back as one number?                                                          | Yes (SPC-P5)                                                  |
| SPC-18 | Keep identity equality for `SpaceSpec` and `Tensor` (no native `==` except Rust `Tensor`), deferring structural `__eq__`? | Yes                                                           |
| SPC-21 | Does `RANDOM_SAMPLE` seed its sampler with each episode's reset seed?                                                     | Yes (SPC-P8)                                                  |
| SPC-22 | Defer per-element Box construction to fenced `ext` builders?                                                              | Yes                                                           |
| SPC-23 | Keep Experimental space constructors, deferring their attribute accessors?                                                | Yes                                                           |
| ENV-13 | Does only `EnvFactory.serve` publish the describe envelope, not a bare `EnvServer`?                                       | Yes; C keeps it via `ext.publish_describe`                    |
| ENV-15 | Do native factories declare `TagParam { name, default_, choices }` for the branch table?                                  | Yes                                                           |
| ENV-23 | Serve `!Send` Rust envs through a fenced foreground-only `ext::LocalEnvServer`?                                           | Yes                                                           |
| MDL-7  | Serialize corner and hook calls on one Model across all sessions, Python's local sessions included?                       | Yes (MDL-P3)                                                  |
| MDL-8  | Drop env-tagged episode entries silently on evict-all and release?                                                        | Yes (MDL-P4)                                                  |
| MDL-11 | Keep `trust_entrypoints` natively, backed by a fenced entrypoint registry?                                                | Yes (ADP-11)                                                  |
| RUN-4  | Keep `Model.run` without a viewer (a set `view` with a local `Model` is TypeError)?                                       | Yes                                                           |
| RUN-17 | Promote `FrameSources` and the recorder records to Stable in Python?                                                      | Yes (RUN-P5)                                                  |
| RMT-2  | Keep the client `address` in the options struct rather than adding it to R-7 as a positional?                             | Options field                                                 |
| RMT-4  | Does a zero client timeout mean "no timeout", as Python reads it?                                                         | Yes                                                           |
| RMT-5  | Keep endpoint tokens off the shared surface, in fenced `ext` constructors?                                                | Retired: endpoint tokens removed in 0.2                       |
| RMT-22 | Share v1 API key and TLS CA options?                                                                                      | Retired: removed in 0.2; remote clients use session addresses |
| RMT-23 | Let a served model drive a plain local env with no `EnvServer`?                                                           | Yes (local vector env refused)                                |
| RMT-13 | Does I/O on a closed remote client raise `RuntimeError` instead of `ConnectionError`?                                     | `RuntimeError` (RMT-P2)                                       |
| ADP-15 | Give unexported Literal types native names derived from their annotation?                                                 | Yes                                                           |
| ADP-16 | Relabel `Adapter.__init__` / `serve_route` Internal and the `*_value` transforms Bridge?                                  | Yes (ADP-P4)                                                  |
| ADP-17 | Keep the core resolution code in `binding`, exposing only the message on `AdapterResolutionError`?                        | Yes                                                           |

## C ABI additions for v0.2

Five additive changes land in v0.2 because the user asked for them for C and
C++ hosts (2026-10-19): X-12, X-13 and X-15 let a C or C++ engine host cancel
one session or remote-client call from a worker, keep the factory envelope
while serving in the background, and serve a model from its own thread without
signal handlers. No in-repo code calls them yet: the Unreal plugin serves a
plain `EnvServer`
(`integrations/unreal/RLMesh/Source/RLMeshUnreal/Private/RLMeshEnvComponent.cpp`),
so their consumers are external C and C++ hosts, and a
future Unreal host. X-14
fixes a live misreport (a C++ factory serve reports language `"c"`), and X-16
lets an unloading plugin remove only its own registrations. The
original approvals below referred to the unreleased ABI 5 layout. The 0.2 C
ABI is fenced and will ship later as ABI 7; its development structs now omit
the v1 endpoint fields. All five additions remain **Approved by the user,
2026-10-19**; C++ gains each one
in the same release, and Rust gains what it lacks (X-16 only). A rejected
addition drops the feature that needs it from v0.2 (R-16), not its safety.

### X-12 Per-call cancel inputs

```c
/* Fenced (R-25). Each is its unfenced call plus `cancel`: NULL = exactly the
 * unfenced call; otherwise borrowed for the call and watched beside the
 * handle's own token, subscribed once at admission. */
RLMESH_API RLMeshStatus rlmesh_ext_session_reset(RLMeshSession* session, const int64_t* seed,
                                                 const int64_t* trial_index,
                                                 const RLMeshExtCancelToken* cancel,
                                                 RLMeshValue** out_observation,
                                                 RLMeshValue** out_info);
RLMESH_API RLMeshStatus rlmesh_ext_session_predict(RLMeshSession* session,
                                                   const RLMeshValue* observation,
                                                   const RLMeshExtCancelToken* cancel,
                                                   RLMeshValue** out_action);
RLMESH_API RLMeshStatus rlmesh_ext_session_step(RLMeshSession* session, const RLMeshValue* action,
                                                const RLMeshExtCancelToken* cancel,
                                                RLMeshValue** out_observation, double* out_reward,
                                                bool* out_terminated, bool* out_truncated,
                                                RLMeshValue** out_info);
RLMESH_API RLMeshStatus rlmesh_ext_remote_env_reset(RLMeshRemoteEnv* remote_env,
                                                    const int64_t* seed, const RLMeshValue* options,
                                                    const RLMeshExtCancelToken* cancel,
                                                    RLMeshValue** out_observation,
                                                    RLMeshValue** out_info);
RLMESH_API RLMeshStatus rlmesh_ext_remote_env_step(RLMeshRemoteEnv* remote_env,
                                                   const RLMeshValue* action,
                                                   const RLMeshExtCancelToken* cancel,
                                                   RLMeshValue** out_observation, double* out_reward,
                                                   bool* out_terminated, bool* out_truncated,
                                                   RLMeshValue** out_info);
RLMESH_API RLMeshStatus rlmesh_ext_remote_vector_env_reset(
    RLMeshRemoteVectorEnv* remote_vector_env, const int64_t* seed, size_t seed_len,
    const RLMeshValue* options, const RLMeshExtCancelToken* cancel,
    RLMeshValue** out_observation, RLMeshValue** out_info);
/* A short capacity fails before I/O and leaves ALL outputs untouched. */
RLMESH_API RLMeshStatus rlmesh_ext_remote_vector_env_step(
    RLMeshRemoteVectorEnv* remote_vector_env, const RLMeshValue* actions,
    const RLMeshExtCancelToken* cancel, RLMeshValue** out_observation, double* out_rewards,
    bool* out_terminated, bool* out_truncated, size_t capacity, size_t* out_len,
    RLMeshValue** out_info);
```

- **Contract** (R-18 "Per-call cancel"). Each variant behaves as its
  unfenced call, which stays as it is. A non-NULL `cancel` is watched at
  exactly the points where the call watches its handle's `cancel_handle()`
  token; the call fails with R-21's cancellation class when either fires,
  with R-18's single-call state rule (the episode stays open, later calls
  are allowed). The token is borrowed: the caller may free it once the
  call returns. Which call reports a firing follows R-18's firing rule: the
  call in flight on the token when it fires, or, when none is, the next
  call made with that token, at its start.
- **Subscribed once, at admission.** The call subscribes its handle token
  and `cancel` together, once, after native admission: after the NULL,
  closed, busy and overlap checks pass (the capi handle's `try_lock`,
  `Session::call`'s `context.busy()` in `rs/run/session.rs`) and before any
  env, model or network work. A call refused at admission subscribes
  nothing, so a firing pending on its token stays pending for that token's
  next call (R-18's idle `cancel()`); subscribing earlier would lose it,
  because `CancelToken::subscribe` takes the pending flag (`rs/ext.rs`).
- **Carried explicitly.** The subscription is made on the calling thread and
  moved into the call's own watcher (`CancelWatch`, `rs/run/drive.rs`),
  which the call's tokio work owns until it returns. A firing between
  admission and the watcher's first poll is not lost: the subscription
  records the token's generation when it is taken. Nothing is read from or
  left in thread-local state, so a worker thread reused for another call
  carries nothing over, and a callback sees no caller token.
- **Completion boundary.** After native result processing, the call checks each
  captured subscription and detaches it atomically under the token lock. A
  firing before that boundary reports `Cancelled`, even when the polling
  watcher has not run; a firing afterward is pending when the token is idle.
  No separate final check followed by unsubscribe may discard a firing.
- **Released on return**, on success, failure or cancel. A firing after
  that reaches no call in flight; with no subscriber left it is pending
  (R-18's idle `cancel()`), so the next call made with the same token fails
  at its start, once, while a call with NULL or another token is
  unaffected. A per-operation token that is never reused
  therefore has no completion race. A second call refused at admission
  never subscribed, so firing its token cannot reach the first call (no
  admission race). A C caller that passes one token to two concurrent
  calls cancels both, as R-18 says of `cancel` fields: a firing while
  either is subscribed advances the token's generation, which every live
  subscription sees.
- **Why these seven, explicit.** Every other cancellable call already has
  an explicit input: `rlmesh_run`, `rlmesh_model_run`, the session
  constructors, `rlmesh_session_run`, `rlmesh_env_factory_serve`,
  X-13's start and `rlmesh_model_serve` carry a `cancel` options field. The
  single calls with fixed signatures are the gap, and v0.2's consumers need
  only these seven: an engine host stepping a session or a remote env from a
  worker and cancelling that one step. Other handle calls (`contract`, the edition reads, remote
  `render`, `close`, `shutdown`; dials stay uncancellable, RMT-6) keep only
  their handle token. Round 1's thread-local scope is withdrawn: it had to
  capture the subscription at admission and carry it through every watcher
  anyway, so it only hid an explicit argument, while
  adding ambient state that callbacks and reused workers had to save and
  clear (Lessons, "no ambient TLS").
- **Implementation note.** The capi passes `cancel` to crate-private
  `binding` entry points beside the public facade calls: `Session::call`
  already takes `cancel: Option<CancelToken>` and chains it after the
  session's token (`rs/run/session.rs`; `reset`, `predict` and `step` pass
  `None` today); the remote clients' `cancellable` builds its `CancelWatch`
  from the handle token alone (`rs/env/client.rs`) and gains the extra
  token. A session over a factory makes its env lazily inside the call
  today; that make moves behind admission and the subscription, so a
  firing during it cancels the call like any other, and a call refused at
  admission makes nothing. No public Rust API changes (Rust cancels by
  dropping futures and through `cancel` fields), and `CallbackFrame` needs
  no change, since no thread state exists.
- **Sizing (R-19), conventions (R-20).** No struct and no `user_data`;
  `cancel` follows the last input that precedes the first output, so
  `rlmesh_ext_remote_vector_env_step` keeps `capacity` (an input) after
  the outputs, where its unfenced call has it.
- **Consumers.** C and C++ hosts through the C++ `rlmesh::ext` overloads
  (below; no in-repo caller yet).

  ```cpp
  namespace rlmesh::ext {
  ResetResult reset(Session&, const CancelToken&, std::optional<int64_t> seed = {},
                    std::optional<int64_t> trial_index = {});
  Value predict(Session&, const CancelToken&, const Value& observation);
  StepResult step(Session&, const CancelToken&, const Value& action);
  ResetResult reset(RemoteEnv&, const CancelToken&, std::optional<int64_t> seed = {},
                    const std::optional<InfoDict>& options = {});
  StepResult step(RemoteEnv&, const CancelToken&, const Value& action);
  ResetResult reset(RemoteVectorEnv&, const CancelToken&, std::optional<VectorSeed> seed = {},
                    const std::optional<InfoDict>& options = {});
  VectorStepResult step(RemoteVectorEnv&, const CancelToken&, const Value& actions);
  }
  ```

- **Tests** (E-3 Cancellation, in C and C++), each driven by a scripted
  env blocking on a barrier: a `cancel` fired mid-call fails
  `rlmesh_ext_session_step` and leaves the session usable; a `cancel` fired
  after the call returned leaves a next call with NULL or another token
  unaffected and fails the next call with the same token at its start,
  once (completion, R-18's idle firing); a second thread's overlapping call
  is refused with the RuntimeError class, its token then fired, and the
  first call completes normally (admission);
  a token fired before an overlapping call that is then refused still fails
  that token's next admitted call at its start (no lost firing); a token
  fired between admission and the watcher's start, through a test hook,
  cancels the call; a call that fails with another error releases its
  subscription; one worker thread running a call with token A and then a
  call with none is unaffected by firing A; the handle token and `cancel`
  each cancel when fired alone; a NULL `cancel` behaves as the unfenced
  call; the remote variants cancel a blocked remote `step` with the
  connection still usable.

### X-13 Background factory serve

```c
/* Fenced (R-25; Python's EnvFactory has no start). Steps 0-5 of
 * EnvFactory.serve, then rlmesh_env_server_start. */
RLMESH_API RLMeshStatus rlmesh_ext_env_factory_start(
    RLMeshEnvFactory* factory, const char* address,
    const RLMeshEnvFactoryServeOptions* options /* NULL = INIT */, RLMeshEnvServer** out);
```

- **Contract.** Runs steps 0 to 5 of Env's `EnvFactory.serve` on the
  calling thread, under the factory's exclusive admission (the factory's
  callbacks run there, ENV-34): the pre-fired `cancel` check, the branch
  check, `prepare`, `num_envs` `make_env` calls, the edition, the server
  with `tags` per ENV-18, the describe envelope published on the handshake
  (ENV-13) with X-14's host runtime, and the `RLMesh serving env on …`
  line. It then starts the server as `rlmesh_env_server_start` does (every
  lane on library threads, no signal handlers, ENV-11) and returns it in
  `*out`, owned by the caller. `rlmesh_env_server_wait`, `_shutdown`,
  `_address`, `_env_contract`, `_free` and
  `rlmesh_ext_env_server_describe_json` apply as to any server.
- **Nothing of the factory survives the return.** The call makes its own
  gate collection for the envs it makes, instead of the factory's one
  `serve_gates` slot that the foreground serve and a session's factory
  borrow use (`capi/env_factory.rs` `ServeDrain`): the `make` callback
  routes made envs into the collection of the call that is running (its
  `Scope` frame), not into the factory's data. On success the collection moves into the returned
  `RLMeshEnvServer`, as `output()` moves lanes, the vector env and
  `_claims` (`capi/env_server.rs`), and the server stops and closes those
  envs once when it is shut down or freed. Before returning, the call
  releases the factory's exclusive admission and pops its thread-local
  factory scope (`CURRENT`), so the caller may make, serve again or free
  the factory at once (never closed, as Python's `serve` never closes it),
  and nothing the server runs later calls the factory. Starting while the
  factory is busy (a foreground serve, a session borrowing it, another
  start in progress) is refused at admission with `RLMESH_ERR_RUNTIME`
  (ENV-34).
- **Cancel: one subscription for the whole serve.** The options,
  `ext` included (X-14), are validated first, so an invalid call consumes
  no firing. Then, right after the factory's admission succeeds (a call
  refused there subscribes nothing, as in X-12), the call subscribes
  `cancel` once (`CancelToken::subscribe`, `rs/ext.rs`), and that one
  subscription lives through the serve's drain and close. A firing pending
  from an idle `cancel()` is taken by the subscription and fails the call
  before the branch check. The subscription records the token's generation, so any
  later firing is seen through it whether or not other calls share the
  token: a token's `cancel()` sets the pending flag only when it has no
  subscriber (`rs/ext.rs` `cancel`), so a check of that flag alone
  (`CancelToken::take`, which today's foreground `CancelWatcher` polls,
  `rs/env/factory.rs`) would miss a firing made while an X-12 call or
  another started server holds the same token, and two pollers would race
  for one flag; X-13 does neither. The call checks the subscription once
  the server is built, before starting it; a firing during steps 1-5 then
  shuts the built server down, closes the envs made so far and fails with
  the cancellation class. On success the subscription moves into a watcher
  that the returned server owns (with its own token reference, a clone, so
  the caller may free its own) for as long as it serves; on every failure
  path, and when the server stops, it is released.
- **Which call reports it.** A firing counts only when its watcher wins
  the shutdown trigger race. That winning trigger selects cancellation
  for the shared background serve result and starts the drain (stop, close
  the made envs). Local shutdown and drop sample the same subscription
  synchronously before competing for the trigger, so a firing just before
  shutdown is not lost between watcher polls. There is no final sample
  that changes the selected result after a different stop has won. Of
  `rlmesh_env_server_wait` and `rlmesh_env_server_shutdown`, whichever first
  observes the stop returns that result, once, as either returns a
  background serve error today
  (`h:2750`; `rs/env/server.rs` `shutdown`, `poll_wait`), and the other
  then reports success; this is the foreground serve's cancellation
  (ENV-33) in background form. The caller's own `shutdown` before any
  firing reports success, and a firing after the stop began changes
  nothing. Facade change: today a started server stopped by
  `trigger("cancelled")` joins with `Ok(())`, and only the foreground
  `serve_host` maps a fired watcher to `Error::Cancelled`
  (`rs/env/factory.rs`); X-13's watcher records only a winning cancellation,
  which `EnvServer::spawn_background` maps into the shared join result.
- **Failure.** On any failure `*out` is NULL, every env made so far is
  closed and freed exactly once, the factory's admission and scope are
  released, and the factory is usable.
- **Name.** `rlmesh_ext_` because Python's `EnvFactory` has no start (R-25);
  the user's working name `rlmesh_env_factory_start` would put a
  language-only extra on the shared surface.
- **Implementation note.** The facade has the pieces: the private
  `prepare_serve` that `serve_host` runs before `EnvServer::serve`
  (`rs/env/factory.rs`) plus `EnvServer::start`; the capi reaches them
  through a `binding` entry point beside `env_factory_native_serve`
  (`rs/binding.rs`), which also carries the watcher.
- **Sizing (R-19).** Reuses `RLMeshEnvFactoryServeOptions` (with X-14).
- **Consumers.** C++ `rlmesh::ext::start` (below; an Unreal host that keeps
  the factory envelope, ENV-13); C. Rust has `EnvFactoryExt::serve_async` and
  gains nothing.

  ```cpp
  EnvServer rlmesh::ext::start(EnvFactoryBase& factory, std::string_view address,
                               const EnvFactoryServeOptions& options = {});
  ```

- **Tests** (E-3 Serving, C and C++): a Python client drives a started
  factory server and reads the describe envelope a foreground
  `rlmesh_env_factory_serve` publishes; SIGINT and SIGTERM dispositions are
  unchanged while it serves (`sigaction` before and after); a pre-fired
  `cancel` runs no `prepare`; a firing during `prepare` fails the call
  after building, with every made env closed once; failure on the Nth
  `make`, a stamping failure, a bind failure and a start failure each
  leave `*out` NULL, close exactly the envs made and release the
  subscription (a later firing reaches nothing of it); an invalid `ext`
  consumes no pending firing; after success the
  factory is made from again, served in the foreground and freed while the
  server serves, and the server calls none of its callbacks (the factory's
  `current()` scope would panic); a second start while one is in progress
  is refused; a `cancel` fired while serving stops the server and `wait`
  reports the cancellation class once, or `shutdown` does when called
  first, the other then reporting success; a `shutdown` before any firing
  reports success; one token shared with an X-12 call in flight, and with
  another started factory server, cancels the call and stops both servers
  on one firing, including a firing during `prepare`;
  `rlmesh_env_server_shutdown` and `_free` close every made env once.

### X-14 Factory serve host runtime

```c
typedef struct RLMeshExtEnvFactoryServeOptions { /* fenced (R-25) */
  size_t struct_size;
  const char* host_runtime_json; /* NULL = legacy runtime (language "c"), as today */
} RLMeshExtEnvFactoryServeOptions;
/* As RLMESH_EXT_ENV_SERVER_OPTIONS_INIT: supplies the caller's RLMESH_HOST_RUNTIME_JSON;
 * on MSVC valid only for automatic storage. */
#define RLMESH_EXT_ENV_FACTORY_SERVE_OPTIONS_INIT \
  {sizeof(RLMeshExtEnvFactoryServeOptions), RLMESH_HOST_RUNTIME_JSON}
#define RLMESH_EXT_ENV_FACTORY_SERVE_OPTIONS_MIN_SIZE sizeof(RLMeshExtEnvFactoryServeOptions)

typedef struct RLMeshEnvFactoryServeOptions {
  size_t struct_size;
  int64_t num_envs;               /* 1; <= 1 serves one env */
  const char* workflow_edition;   /* NULL/""/blank = None */
  const RLMeshValue* make_kwargs; /* DICT; NULL = {} */
  RLMeshExtCancelToken* cancel;   /* NULL = none, borrowed for the call */
  /* Appended after ABI 5: _reserved (0) starts exactly at the ABI-5 sizeof. */
  uint64_t _reserved;
  const RLMeshExtEnvFactoryServeOptions* ext; /* NULL = none: legacy runtime */
#if UINTPTR_MAX == UINT32_MAX
  uint8_t _reserved1[4]; /* Explicit tail for 32-bit ABIs with 8-byte uint64 alignment. */
#endif
} RLMeshEnvFactoryServeOptions;
#define RLMESH_ENV_FACTORY_SERVE_OPTIONS_MIN_SIZE offsetof(RLMeshEnvFactoryServeOptions, _reserved)
/* _INIT appends 0, NULL, and on 32-bit targets {0} for _reserved1. */
```

- **Contract.** `rlmesh_env_factory_serve` and `rlmesh_ext_env_factory_start`
  read `ext->host_runtime_json` with the validator that
  `RLMeshExtEnvServerOptions.host_runtime_json` uses (`capi/describe.rs`
  `host_runtime`): a JSON object whose every field is optional,
  `language` and `language_version` non-empty text, `framework_versions` an
  object of non-empty names and versions, `toolchain` checked only when
  present (exactly `name` and `version`, `name` gcc, clang or msvc,
  `version` `major.minor`), and any other field refused. An invalid value
  fails with `RLMESH_ERR_INVALID_ARGUMENT` with the rest of the options'
  validation, before step 0's cancel check, so it consumes no firing. The
  value is the handshake's PeerInfo and the published envelope's
  `runtime` host fields (COR-25), where today a factory serve always
  reports C's (`rs/binding.rs` `env_factory_native_serve`, language `"c"`).
  NULL `ext` or NULL `host_runtime_json` keeps today's legacy runtime.
- **Sizing (R-19).** The ABI-5 `sizeof` (40 bytes on 64-bit targets) stays
  the minimum; `_reserved` starts exactly there on every target, so the
  appended pointer never overlaps an ABI-5 caller's tail padding, and an
  ABI-5 caller's struct reads as `ext` NULL. `_reserved` must be zero, as in
  the structs that already check theirs (`capi/describe_api.rs`).
  The new 64-bit size is 56 bytes with no tail padding. On 32-bit targets
  `_reserved1[4]` makes the tail explicit, including ARM's 8-byte uint64
  alignment: x86 minimum/size is 24/40 and ARM minimum/size is 32/48.
  `RLMeshExtEnvFactoryServeOptions` is new, so its minimum is its `sizeof`.
- **Consumers.** C++: `EnvFactoryServeOptions` gains no member; the wrapper
  always passes an `ext` carrying `RLMESH_HOST_RUNTIME_JSON`, as for env
  servers (ENV-12). C. Rust passes its own runtime and has no field.
- **Tests** (E-3 Serving): a C factory serve with NULL `ext` reports
  `"c"`, a C++ one `"c++"`; an invalid JSON value and an unknown field are
  refused before `prepare`; a struct of `_MIN_SIZE` is accepted with the
  legacy runtime; a nonzero `_reserved` is refused.

### X-15 Model serve without signal handlers

```c
typedef struct RLMeshExtModelServeOptions {
  size_t struct_size;
  const char* token;
  size_t predict_concurrency;
  bool has_predict_concurrency;
  uint8_t _reserved[sizeof(size_t) - 1];
  /* Appended after ABI 5; starts exactly at the ABI-5 sizeof. */
  bool no_signal_handlers;                /* false: install ENV-11's handlers, as today */
  uint8_t _reserved1[sizeof(size_t) - 1];
} RLMeshExtModelServeOptions;
#define RLMESH_EXT_MODEL_SERVE_OPTIONS_INIT \
  {sizeof(RLMeshExtModelServeOptions), NULL, 0, false, {0}, false, {0}}
#define RLMESH_EXT_MODEL_SERVE_OPTIONS_MIN_SIZE \
  offsetof(RLMeshExtModelServeOptions, no_signal_handlers)
```

- **Contract.** With `no_signal_handlers` true, `rlmesh_model_serve`
  installs no SIGINT / SIGTERM handler (ENV-11, MDL-20); it still blocks
  the calling thread and stops on its `cancel` token, the idle timeout, a
  remote shutdown or `rlmesh_model_close`. The facade already has this
  switch: `serve_blocking`'s `foreground` flag, false for
  `Model::serve_async` (`rs/model/facade.rs`). False, the zero value, keeps
  today's behaviour (R-19: zero is the default).
- **Why a field, not `rlmesh_model_start`.** No language has a model server
  handle: Python's `Model.serve` is foreground only and Rust's twin is a
  future. A start call would invent a handle type (address, wait,
  shutdown, free) with no Python counterpart for R-1 to map, while the
  field maps onto an existing facade switch, and a blocking serve on a
  worker thread with a `cancel` token already gives Rust's `serve_async`
  semantics (no handlers, stops on cancel).
- **Sizing (R-19).** The struct's `sizeof` is a multiple of `sizeof(size_t)`
  with no tail padding, so the field starts at the ABI-5 `sizeof`, which
  stays the minimum; an ABI-5 caller reads as false.
- **Consumers.** C++ `ext::ModelServeOptions::no_signal_handlers = false` (an
  engine host serving a model from its own thread); C. Rust has `serve_async`
  and gains nothing.
- **Tests** (E-3 Serving, C and C++): with the field set, SIGINT / SIGTERM
  dispositions are unchanged while serving and a `cancel` stops the serve
  with the cancellation class; unset, the existing signal tests still pass;
  an ABI-5-sized struct reads as unset.

### X-16 Entrypoint unregistration

```c
/* Fenced (R-25). Removes entrypoint's registration only if it is expected's
 * (NULL = whatever is registered); routes already resolved keep theirs. */
RLMESH_API RLMeshStatus rlmesh_ext_unregister_entrypoint(const char* entrypoint,
                                                         const RLMeshObsTransform* expected,
                                                         bool* out_removed);
```

- **Contract.** Removes `entrypoint` from the process-wide registry that
  `rlmesh_ext_register_entrypoint` fills (MDL-11) when the registered
  transform is `expected`'s, by construction identity (the facade's
  `ObsTransform` compares by `Arc::ptr_eq`, `rs/adapters/callable.rs`), and
  releases the registry's reference; `expected` NULL removes whatever is
  registered. So a C++ plugin that unloads removes only what
  it registered, never a newer registration another owner made under the
  same name (the registry is one process-wide map, `ENTRYPOINTS` in
  `rs/adapters/execute.rs`). The check and the removal happen under one
  write lock; the removed value is dropped after the lock is released, so a
  transform's `free_user_data` that resolves or registers again cannot
  deadlock on it. `rlmesh_ext_register_entrypoint`'s replace path changes
  the same way (today the replaced value is dropped while the write guard
  is still held). The transform's `free_user_data` runs once its last
  reference (a resolved route of a live model or adapter, which holds its
  own clone) is released. `*out_removed` is false when the name was not
  registered or was registered by another transform; NULL or empty
  `entrypoint` (empty is refused as `register` refuses it,
  `rs/adapters/execute.rs`) or NULL `out_removed` is
  `RLMESH_ERR_INVALID_ARGUMENT`. `expected` is only
  compared; the caller keeps owning its handle.
- **Sizing (R-19), conventions (R-20).** No struct; no new `user_data`.
- **Consumers.** C++ (a plugin that unloads, such as an Unreal module) and
  Rust (the facade function the export wraps), below; C.

  ```cpp
  bool rlmesh::ext::unregister_entrypoint(std::string_view name,
                                          const ObsTransform* expected = nullptr);
  ```

  ```rust
  // rlmesh::ext
  pub fn unregister_entrypoint(name: &str, expected: Option<&ObsTransform>) -> Result<bool>;
  ```

- **Tests:** register, resolve with `trust_entrypoints`, unregister: a new
  resolve fails with `AdapterResolutionError` as for an unknown name
  (ADP-11), the existing route keeps working, and `free_user_data` runs
  exactly once, after the route's model is freed; unregistering an unknown
  name returns false; owner A registers, owner B replaces, A's
  unregister by identity returns false and B's registration stays;
  resolution racing unregistration on another thread sees either the old
  transform or an unknown name, never a crash; a `free_user_data` that
  registers a name during the drop completes (no deadlock), for
  unregistration and for replacement alike.

## Lessons for the v2 C ABI

Requirements the v2 core's C ABI must meet from its first draft, learned
from an earlier managed-runtime binding design. They are binding-agnostic: C++
(Unreal), Python and later bindings all need them.
Concepts are the v2 draft's (`session-core-v0`): sessions, participants,
channels, samples, action chunks, leases, epochs and the edge runtime.

1. **Native-thread callbacks into managed runtimes.**
   - Every callback is a named C function-pointer typedef taking its
     `user_data` first, with a `free_user_data` beside it; no closures, no
     varargs, no by-value unions, no callback that must unwind. A
     generator then produces one delegate type per typedef, and static
     trampolines (`[MonoPInvokeCallback]`, IL2CPP, NativeAOT) suffice.
   - The ABI documents, per callback kind, the thread it runs on (the
     calling thread, one owned core thread, or any core thread, several at
     once). The core reuses a bounded set of threads: attaching a thread to
     Mono or IL2CPP has a cost, and a thread per call (per sample, per
     chunk) is not acceptable.
   - High-rate data never needs a reverse call per item: channel samples are
     also readable by polling a channel's latest value or a history window,
     and sample callbacks may deliver batches, so a 1 kHz channel does not
     mean 1,000 managed transitions a second.
2. **Game and main-thread dispatch** (Unity, Unreal, Godot).
   - Everything an engine must do on its main thread can be driven from
     that thread by a non-blocking call: an engine embodiment publishes
     samples and drains its applied-action queue from its tick, and the
     Gym view's lockstep or virtual tick is a call the engine makes, not a
     callback it must answer.
   - A callback that needs the main thread may complete later: it returns
     "pending" and the binding completes it through a completion call, so a
     core thread never blocks on the main thread. The core hands the
     callback an owned completion identifier; exactly one of completion,
     cancellation (the operation's context fired) and host shutdown wins,
     arbitrated by the core, so a late completion is a harmless no-op and
     never touches freed state; and a pending callback counts as in flight
     for the host's shutdown accounting (lesson 7) until it is resolved.
   - When a call already runs on the thread a callback needs, the core
     calls it inline. No core call waits for a callback that can only run on
     the calling thread (a deadlock).
   - The edge runtime's watchdog and fallback never wait on a binding: an
     Editor pause, a GC or a reload stalls the embodiment's managed side,
     and the edge holds and falls back on its own (lease lapse → hold → SAFE).
3. **Explicit per-operation cancellation.**
   - Every blocking or long-running call takes an operation context: a
     sized struct with any number of cancel sources and a deadline. No
     ambient thread-local cancel state (X-12's lesson).
   - The core subscribes the sources once, at admission, after its busy and
     overlap checks; a call refused at admission consumes no firing; the
     subscription is carried explicitly through every task and released on
     return. Several sources compose natively, so a binding never has to
     choose between the caller's token and its own.
   - Tokens fire from any thread without blocking. Session verbs (attach,
     lease request, reset, swap) each cancel on their own context; e-stop
     is never a cancellation and never queues behind one.
4. **Exception containment and error text.**
   - Callbacks return a status and report text, class and an opaque payload
     through an error object passed to the callback, not a thread-local
     slot: managed continuations change threads, and TLS errors
     force a binding to read them on the same thread before any other call.
   - Calls report their errors the same way: every fallible call takes an
     optional out error object (class, code, text, payload) that the
     binding owns, rather than leaving the error only in a thread-local
     last-error slot, which forces every wrapper to read it on the same OS thread
     before any other call.
   - The core accepts any UTF-8 error text and repairs it (U+0000 and
     invalid sequences replaced) rather than refusing it, keeps the payload
     channel (in-process rethrow of the author's object), and has a
     reporting path that cannot fail.
   - Free callbacks (`free_user_data` and its kin) are a separate kind: they
     return nothing, report nothing and may run from any destructor, so the
     core never runs them inside another callback's error scope.
5. **Ownership of strings, tensors and samples.**
   - Every output is owned or borrowed by type, never by convention: owned
     text is one bytes type with one free; borrowed text states the call
     that invalidates it (R-5's split, which round 1 found missing).
   - Sample and tensor buffers are leases: an explicit acquire and release
     with a reference the binding owns, so no API returns memory whose
     lifetime is a wrapper's reachability. Zero-copy channel samples
     (shared memory) use the same lease.
   - Foreign-buffer import (DLPack) takes the descriptor or leaves it with
     the caller, never anything between, and the core never runs the
     producer's deleter re-entrantly inside the import call (ABI 5 does,
     `h:704-707`). That removes one hazard, not the binding's state machine:
     a binding must still reserve the descriptor exclusively for the
     duration of the import, because its owner can be
     disposed or finalized concurrently from another thread whatever the
     core does.
6. **Consuming transfers.** A call that takes ownership takes it exactly on
   success and leaves it with the caller on failure, the same rule for
   callback outputs as for arguments, marked in the signature (ABI 5's
   factory `make` takes its outputs even on failure, `h:2758-2761`).
   Chunk and sample publication follow it. A binding still needs an
   exclusive reservation for the duration of the call, since another thread may use or dispose the object
   meanwhile; success-only transfer makes the reservation's failure path a
   plain restore instead of a reconstruction.
7. **Editor reload and shutdown.**
   - A binding registers a host context (one per domain or load context),
     and every `user_data`, registry entry and subscription it creates
     belongs to it. Process-wide registries are keyed by owner and removed
     by identity (X-16).
   - `shutdown(host, deadline)`: closes admission for that host, cancels
     its operations, releases its registrations, and returns within the
     deadline with a report; it never blocks past it. Blocking teardown runs
     on core threads.
   - The core does the completion accounting: it counts reverse calls into
     the host in flight, decremented after each callback returns to native,
     and reports quiescence only when that count is zero and no native
     object holds the host's pointers (a binding otherwise has to infer this by joining
     frees).
   - A preflight query (`quiescent(host)`) lets the host refuse or defer a
     reload; unload notifications are only a fallback. A host shutdown is a
     participant detach: the session host sees its heartbeats end, its
     leases lapse and the edge falls back, so an Editor reload is a clean
     detach, not a fault.
8. **No implicit process-wide changes.** The core installs no process-wide
   signal handler unless a console host asks for it with an explicit call;
   library mode, the default, installs none (ABI 5's foreground default
   needed X-13 and X-15 to opt out). Nor does creating a handle change
   process state: ABI 5 sets SIGPIPE to ignored on the first model or env
   handle (`h:401-404`); v2 uses per-socket no-SIGPIPE options
   (`MSG_NOSIGNAL`, `SO_NOSIGPIPE`) or an explicit host call instead.
9. **Describe and host runtime.** The binding reports its runtime once, at
   host registration: language, runtime (CoreCLR, Mono, IL2CPP), versions
   and scripting backend as free-form text, with no language-specific
   validation such as ABI 5's `toolchain` check. It travels in
   the participant's identity and the session's evidence log.
10. **ABI and feature discovery.** The ABI exports one query returning its
    generation and the features it implements (a list or bitset), called
    once at load. ABI 5's check is a `static inline` header helper
    (`rlmesh_abi_check`, `h:397`), which no foreign binding can call, so a
    managed binding needs a hand-written gate; and additions appended without a
    bump (X-12 to X-16) are invisible to a generation check, so a binding
    finds a missing one only as `EntryPointNotFoundException` mid-call.
11. **Generator-friendly declarations.** Every binding generates its raw
    layer from the header, so the header holds only what generators
    translate:
    - every struct's all-zero value is its default, or the ABI exports an
      `_init()` function per struct; no `_INIT` macro carries a value a
      binding must copy by hand;
    - no non-constant macros (MSVC's `RLMESH_HOST_RUNTIME_JSON` is a
      function call, `h:2587`), no compound literals
      (`RLMESH_RANDOM_SAMPLE`, `h:3167-3169`) and no `static inline`
      functions; constants are enums or exported getters;
    - blittable types only, in every parameter, return and field: fixed-width
      integers, `size_t`, pointers, doubles and enums, with no C `bool`
      (`uint8_t` instead; .NET's `bool` is not blittable) and no
      struct or union passed by value (`rlmesh_box_new` takes two
      `RLMeshBound` unions by value, `h:953`).
12. **Concurrency contract per function.** For each handle the ABI states
    which calls may run concurrently on it from different threads and what
    each does then: `shutdown` racing `wait`, either racing `free`, a
    callback calling `shutdown` on its own server, `free` while a callback
    is in flight. ABI 5 leaves some of this to the implementation
    (`capi/env_server.rs`), so a binding has to
    assume the worst.
