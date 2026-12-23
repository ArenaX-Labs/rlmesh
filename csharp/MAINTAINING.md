# C# maintenance

C#, Unity and Unreal distributions are fenced for 0.2, and release publishing
is disabled. CI runs `test:csharp`, which covers Unity too, and
`test:csharp:aot` on pull requests that change a file under `csharp/` or the C
header `rlmesh.h`. It does not run them for a change to the shared Rust or
`integrations/unity` alone. The repository has no build of the NuGet or Unity
package in 0.2. Packaging returns when the C# and Unity packages are released.

## Tools

C# tools are scoped in `csharp/mise.toml` with a separate lock. Root `check`
does not install dotnet or run C# tasks, and `test`, `test:affected` and
`test:ci` do not run C#. `mise -C csharp install --locked dotnet zig` verifies
the tool lock. Every C# task enters through `csharp/tools/run.py`. The
C#-scoped zig 0.13.0 is also used for the generated interop and the C layout
tests.

Python integration uses the root `uv.lock` csharp dependency group, a
non-editable package, and `uv run --no-sync` in an isolated environment, so it
leaves the developer's editable extension intact. Both native artifacts are
release builds. Scratch goes under `~/.cache`.

## Checks

```sh
mise run generate:csharp     # Native.g.cs from rlmesh.h: what C# and Unity call, and its types
mise run check:csharp        # the interop and the public API are current
mise run test:csharp         # everything below, but NativeAOT
mise run test:csharp:aot     # the lifetime checks under NativeAOT
mise run bench:csharp        # step timings beside C++, never failing on time
```

`generate:csharp` reads the C# and Unity sources, so write the call to a new C function first and then
run it.

`test:csharp` builds the C library into `target/csharp-native` and a Python package into
`target/csharp-python`. Then it runs:

| Part                                             | What it proves                                                                                                |
| ------------------------------------------------ | ------------------------------------------------------------------------------------------------------------- |
| `tests/RLMesh.Tests`, for both target frameworks | Python drives each kind of member, value and error. Every struct has the C header's layout on four platforms. |
| `tests/Harness`                                  | No native thread reaches a collected or closed environment, and every way to stop closes it once              |
| `tests/Gate`                                     | The Gymnasium gate's environment rows                                                                         |
| The loader cases in `tools/test.py`              | A missing or mismatched library is refused by name                                                            |
| `tests/Benchmark`                                | The bytes one step allocates stay within the budget                                                           |
| `integrations/unity/Tests~`                      | The Unity component on a fake of Unity's object lifecycle, compiled as C# 9                                   |

`mise run check` does not compile C#. After you change the public API on purpose, write the list
in `surface/public-api.txt` anew:

```sh
python csharp/tools/run.py check --update
```

Never edit `Interop/Native.g.cs`. The generator accepts its known visibility warnings and fails on
any other message.

## How lifetimes work

- The native server calls C# from its own threads. A `GCHandle` for each environment keeps it alive
  for them.
- `ServerHandle` is a `SafeHandle`, so its native free waits for the calls in progress.
  `rlmesh_env_server_free` then waits for every callback, however long it takes. Only after it does
  C# release the environments' handles.
- `Callbacks.Inside` marks a thread that runs an environment's call. Waiting for a server to stop there
  would wait for that same call, so `Shutdown` and `Dispose` return at once instead.
- Unity drops each call that still waits for the main thread when its server stops. The C interface does
  not say which calls are the parts of one, as when a client steps several copies at once, so such a call
  would be cut in half. No Unity component serves several copies today. For one that does, the next ABI
  has to tell the host what belongs together.
- One thread shuts a server down, and another frees it. No caller does either itself, so a `Close` that
  hangs holds up only those who wait for that server.
- An `EnvServer` that nobody disposed stops from its finalizer. A process that exits normally stops its
  servers first, for up to 5 seconds.
- A `Value`, `Tensor` or `EnvSpace` owns one native reference and frees it in its finalizer. A method
  that passes the pointer on ends with `GC.KeepAlive(this)`.
- `Native`'s static constructor checks the library's version before the first call.

The version stands in `RLMesh.csproj`, which `tools/release/bump_version.py` keeps equal to Cargo's
workspace. The build writes it into `obj/` for the check above.
