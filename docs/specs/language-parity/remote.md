# Remote clients

RLMesh 0.2 reaches a served simulated env over the pair channel: one link to the
env's server, one handshake, then sealed requests from one driver at a time,
with nothing sent between them but a keep-alive. A run's env in the same process
is a direct call, with no listener. A served model is reached over the pair
channel too, by many drivers at once, each on a connection of its own, and a
driver process shares one connection to a model across its routes. Robots are
realtime session participants, and the robot session is an opt-in preview. The reviewed
member and parameter mappings live in [manifest.toml](manifest.toml).
The following replaces the 0.1 transport design, including its authentication,
endpoint helpers, shutdown RPC and wire deadlines.

## Addresses and options

`RemoteEnv`, `RemoteVectorEnv` and `RemoteModel` take a session address such as
`:0/env`, `host:port/env`, or the address returned by a server. For an env
(`RemoteEnv`, `RemoteVectorEnv`, a run's or binding's env address), a bare
`host:port` is short for `host:port/env`; a `RemoteModel`'s address names its
model. A driver dials the pair channel first and attaches to a robot session
when a session host answers there instead, so one address form reaches both. A
peer at the address that speaks neither (an RLMesh 0.1 gRPC server answers
HTTP/2) fails the connect at once as `ProtocolException`, saying it doesn't
speak the RLMesh session protocol. TCP, Unix and HTTPS v1 endpoint
addresses fail with ValueError and the migration hint:
`v1 endpoints need RLMesh 0.1; serve with rlmesh.serve / pass the session address`.
There are no host, port, path, transport, api_key or tls_ca_file constructor
helpers. The platform HTTP client retains its own credentials.

Env options contain address, connect timeout, request timeout and workflow
edition. Model options contain address and the two timeouts. Timeouts are local
bounds: no request deadline header is sent. Zero and None mean no bound;
negative or non-finite seconds fail with ValueError. C uses explicit presence
flags, C++ optional durations, and Rust Option<Duration>.

## Client lifecycle

Env construction connects and caches the env contract, spaces, metadata and
identity. Model construction validates its address and options; the model is
reached when a run or binding opens a session. Scalar and vector clients check
the endpoint's lane count. An env serves one driver. Another driver is told
the env is held. A driver that gives the id of the live connection (Rust
`ConnectOptions.id`, a controller's name) takes the connection over, so a
restarted driver that keeps its id need not wait for its old connection to
time out.

`close` releases a client locally. It does not shut down the serving process.
Remote shutdown is absent. A server owner uses EnvServer.shutdown, cancellation
or its local lifecycle controls. Session call cancellation and request timeout
abandon the caller's wait while the session owns completion of an in-flight op.
The env close waits up to request_timeout, or a five-second grace when unset.

Native stubs, the Python API snapshot, header extraction, and behavioural parity fixtures check these mappings. C and C++
remain fenced; the C ABI will be released later as ABI 7.

## 0.2 behaviour

What 0.2 does here, in every language. Each change from 0.1 is named against the sealed [2026.06](../../editions/2026.06.md) edition. 2026.06 remains the baseline for anything a section here does not restate.

### Gymnasium Results

A `RemoteEnv` or `RemoteVectorEnv` connected to a served Gymnasium env is a Gymnasium env with the served env's own spaces, and `reset`, `step` and `render` return what the env itself returns on the same seeds and actions: types, dtypes, shapes and values. Arrays stay arrays (NumPy, or the torch and JAX clients' tensors), including in `info` and reset `options`. The accepted differences are that a reward is a Python `float` (`float64` per lane for a vector env), a `Discrete` observation is the space's NumPy integer, tuples in `info` arrive as lists, and an env's exception arrives as an `EnvironmentException` that is also its builtin class. Values the wire cannot carry are refused by name, naming their key path, instead of being converted. `python/tests/conformance/test_gym_conformance.py` is the reference for this section.

## Decisions

| ID     | 0.2 behavior                                                                                |
| ------ | ------------------------------------------------------------------------------------------- |
| RMT-1  | Env construction connects.                                                                  |
| RMT-2  | Address is an options field in native APIs.                                                 |
| RMT-3  | Scalar and vector envs share RemoteEnvOptions.                                              |
| RMT-4  | Connect and request timeouts are local bounds.                                              |
| RMT-5  | Retired: endpoint tokens are removed.                                                       |
| RMT-6  | Cancellation abandons a call's wait.                                                        |
| RMT-7  | Async twins use the library runtime; remote shutdown twins are removed.                     |
| RMT-8  | Implicit teardown performs bounded client close.                                            |
| RMT-9  | Cached contract and space accessors survive client close.                                   |
| RMT-10 | Native autoreset metadata stays a string; Python restores its Gymnasium enum.               |
| RMT-11 | Retired: port helpers are removed.                                                          |
| RMT-12 | Invalid options and arity fail with ValueError; failed dials with ConnectionError.          |
| RMT-13 | I/O on a closed client is RuntimeError; close remains idempotent.                           |
| RMT-14 | Rust-only remote plumbing belongs to binding.                                               |
| RMT-15 | Vector rewards and flags use native arrays with explicit C capacities.                      |
| RMT-16 | Render returns a decoded uint8 Value or None; malformed frames fail with ProtocolException. |
| RMT-17 | C text accessors return owned RLMeshBytes and explicit optional presence flags.             |
| RMT-18 | Env info wins over runtime episode keys, with one log message per client.                   |
| RMT-19 | Retired: contradictory transport helpers are removed.                                       |
| RMT-20 | Workflow edition selection belongs to the session.                                          |
| RMT-21 | Retired: no request deadlines travel on a v1 wire.                                          |
| RMT-22 | Retired: gRPC API keys and TLS CA options are removed.                                      |
| RMT-23 | A served model can drive a local env.                                                       |
