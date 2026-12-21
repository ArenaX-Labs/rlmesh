# RLMesh for C# (experimental)

Write an environment in C# and run a model on it from Python, Rust, C or C++. The API is
experimental and can change in any release.

## Serve an environment

Derive from `Env`, and give it to an `EnvServer`:

```csharp
using RLMesh;

using var server = new EnvServer(new Cart(), ":5555");
Console.WriteLine($"Serving at {server.Address}");
server.Serve();

sealed class Cart : Env
{
    float position, velocity;
    int steps;

    public override EnvSpace ObservationSpace { get; } = new BoxSpace(-10, 10, [2]);
    public override EnvSpace ActionSpace { get; } = new DiscreteSpace(2);

    public override ResetResult Reset(long? seed, IReadOnlyDictionary<string, Value> options)
    {
        var random = seed is { } s ? new Random((int)s) : new Random();
        (position, velocity, steps) = (random.NextSingle() - 0.5f, 0, 0);
        return new(Observe());
    }

    public override StepResult Step(Value action)
    {
        velocity += action == 1 ? 0.1f : -0.1f;
        position += velocity;
        bool fell = Math.Abs(position) > 2.4;
        return new(Observe(), Reward: 1, Terminated: fell, Truncated: ++steps == 200);
    }

    float[] Observe() => [position, velocity];
}
```

Run a model on it from Python:

```python
import rlmesh

result = rlmesh.Model(lambda observation: 1).run("localhost:5555", episodes=10)
```

`Serve` returns when the server stops. Ctrl-C and a termination signal stop it and close the
environment first.

`[2]` is C# 12. In an older version, write `new[] { 2 }`.

## Let other machines in

`":5555"` listens on this machine only. To serve on every address, use `"0.0.0.0:5555"` and give the
server an identity, which is a secret:

```sh
rlmesh host-identity new --out cart.id --address 192.168.1.20:5555/env
RLMESH_HOST_IDENTITY="$(cat cart.id)" dotnet run
```

The first command prints `address=`, which a client opens. Put in the address the other machine
reaches yours at. Anyone who has the printed address can use the server.

## Serve several copies

Pass a function that makes the environment, and how many you want:

```csharp
using var server = new EnvServer(() => new Cart(), 8, ":5555");
```

Each copy steps on its own thread, so a slow one does not hold the others. Python opens them
together with `rlmesh.numpy.RemoteVectorEnv("localhost:5555")`, and `Model.run` runs an episode
on each.

## Override what you need

| Member                                     | When you leave it out                                   |
| ------------------------------------------ | ------------------------------------------------------- |
| `void Close()`                             | Nothing is released                                     |
| `string? Id`                               | The name is `UnknownEnv-v1`                             |
| `Value? Render()` and `string? RenderMode` | There are no frames to watch                            |
| `double? TickHz`                           | A run takes its timing in steps only                    |
| `int? Chunk` and `void Plan(actions)`      | The environment is not told of actions ahead of time    |
| `EnvTags? Tags`                            | Only a model written for this environment can run on it |
| `Metadata`                                 | There is no metadata                                    |

- For frames, return an image from `Render` and `"rgb_array"` from `RenderMode`. Then
  `Model.run(..., view=True)` in Python shows them.
- `TickHz` is how many steps make a second of simulated time. It lets a run say
  `replan_every="150ms"`. It does not slow your steps down.
- With `Chunk => 5`, a run calls `Plan` with the next 5 actions, and then `Step` with each of them.
  It needs a model that has `predict_chunk`.

The server reads the properties once, when you build it. It calls one environment from one thread
at a time, but not from the thread that built it.

## Observations and actions

Gymnasium's `Box` is `BoxSpace`, and every other space has the same ending. .NET and Unity already
use the plain names.

| Space                                                  | A value                                                         | Reading one               |
| ------------------------------------------------------ | --------------------------------------------------------------- | ------------------------- |
| `new BoxSpace(-1, 1, [3])`                             | `new float[] { 0, 0, 0 }`                                       | `action.AsArray<float>()` |
| `new BoxSpace(0, 255, [64, 64, 3], DType.UInt8)`       | `Tensor.From(pixels, 64, 64, 3)`                                | `action.AsArray<byte>()`  |
| `new DiscreteSpace(4)`                                 | `2`                                                             | `action.AsInt()`          |
| `new MultiDiscreteSpace(3, 5)`                         | `new long[] { 2, 4 }`                                           | `action.AsArray<long>()`  |
| `new MultiBinarySpace(4)`                              | `new byte[] { 1, 0, 0, 1 }`                                     | `action.AsArray<byte>()`  |
| `new TextSpace(12)`                                    | `"pick it up"`                                                  | `action.AsText()`         |
| `new DictSpace(new() { ["pos"] = a, ["camera"] = b })` | `new Dictionary<string, Value> { ["pos"] = x, ["camera"] = y }` | `action.AsDict()["pos"]`  |
| `new TupleSpace(a, b)`                                 | `Value.Tuple(x, y)`                                             | `action.AsList()[0]`      |

A `BoxSpace` holds `float` numbers unless you give another `DType`, and its values must have that
type. Its bounds can be infinite. `Sample`, `Seed` and `Contains` work on every space.

Read reset options the same way. Python's `reset(options={"start": [1, 2]})` arrives so:

```csharp
if (options.TryGetValue("start", out var start)) cell = start.AsArray<int>();
```

Report whether an episode succeeded in the info of its last step. RLMesh reads `is_success` only
there:

```csharp
return new(Observe(), Reward: 1, Terminated: true, Info: new() { ["is_success"] = true });
```

## Say what the numbers mean

Tags let a model that was written for other environments run on yours. This is the cart with a push
between -1 and 1 as its action, and its tags:

```csharp
using RLMesh.Adapters;

public override EnvSpace ActionSpace { get; } = new BoxSpace(-1, 1, [1]);

public override EnvTags? Tags => new(
    Observation: new Split(new Field(Roles.JointPos, 1), new Field(Roles.JointVel, 1)),
    Action: new Actuator(Roles.ActionJointVel, 1));

public override StepResult Step(Value action)
{
    velocity += 0.1f * action.AsArray<float>()[0];
    ...
}
```

A Python model that names the same roles then runs on it, in its own order and format:

```python
from rlmesh import adapters

class Push(rlmesh.Model):
    spec = adapters.ModelSpec(
        input=adapters.State(adapters.JOINT_VEL),
        output=adapters.Action(adapters.Actuator(adapters.ACTION_JOINT_VEL, 1)),
    )

    def predict(self, velocity):
        return [0.5]
```

| Tag                                                  | For                                      |
| ---------------------------------------------------- | ---------------------------------------- |
| `new ImageTag(Roles.ImagePrimary)`                   | A camera                                 |
| `new StateTag(Roles.EefPos) { Frame = Frame.World }` | Numbers that mean one thing              |
| `new Split(new Field(...), ...)`                     | One array that holds several things      |
| `new TextTag(Roles.Instruction)`                     | Text                                     |
| `new DictTag(new() { ["camera"] = ... })`            | A `DictSpace`, with a tag for each entry |

The server refuses tags that do not fit the spaces, and names the place that is wrong. It warns about
a word it does not know, on the error output or in Unity's Console.

## Errors

An exception from an environment reaches the client with its message. Throw an `ArgumentException`
for a reset option you do not know. Throw `RecoverableEnvironmentException` when a reset puts things
right, which Python reads as `error.is_recoverable`.

Python sees the closest class of its own:

| .NET                        | Python                        |
| --------------------------- | ----------------------------- |
| `ArgumentException`         | `ValueError`                  |
| `InvalidCastException`      | `TypeError`                   |
| `InvalidOperationException` | `RuntimeError`                |
| `IOException`               | `OSError`                     |
| `SocketException`           | `ConnectionError`             |
| `TimeoutException`          | `TimeoutError`                |
| Any other                   | `rlmesh.EnvironmentException` |

The message starts with the .NET type's name when Python has no class for it, as in
`NullReferenceException: Object reference not set to an instance of an object.`

RLMesh throws the same .NET exceptions at you, and `RLMeshException` for a failure of its own.

## Serve beside your own main loop

`Start` serves in the background and returns at once. `Wait(TimeSpan.Zero)` asks whether the server
has stopped:

```csharp
using var server = new EnvServer(new Cart(), ":5555");
server.Start();
while (!server.Wait(TimeSpan.Zero))
{
    DrawFrame();
    if (Console.KeyAvailable) server.Shutdown();
}
```

Handle Ctrl-C yourself in such a program, with `Console.CancelKeyPress` and `Shutdown`. Otherwise it
ends the process before your environment closes.

The server owns its environment and closes it exactly once, also when the constructor throws.

| Call                             | What it does                                                                                                        |
| -------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `Shutdown()`                     | Finishes the call in progress, stops, and throws if `Close` failed                                                  |
| `Dispose()`                      | Does the same and frees the address. It never throws, and you can call it twice.                                    |
| `EnvServer.ShutdownAll(timeout)` | Stops every server. Call it before you unload an assembly that uses RLMesh, and unload only when it returns `true`. |

You can call `Shutdown` and `Dispose` inside `Step` too. They return at once there, and the server
stops after the step.

Give each server an environment of its own.

## Options

Pass `new EnvServerOptions { ... }` as the last argument of `EnvServer`:

| Option                 | Default                                                            |
| ---------------------- | ------------------------------------------------------------------ |
| `CloseTimeout`         | 5 seconds for `Close` to return                                    |
| `Protection`           | `Integrity` when it listens on this machine only, else `Encrypted` |
| `Suites`               | `classical`                                                        |
| `PostQuantumIntegrity` | `false`                                                            |

`RLMESH_PAIR_PROTECTION`, `RLMESH_PAIR_SUITES` and `RLMESH_PAIR_ALLOW_PQ_INTEGRITY` set the last
three for a server that leaves them out.

## Install

0.2 does not publish a package. Build the library from source, and reference
`csharp/src/RLMesh.csproj` from your project:

```sh
cargo build -p rlmesh-capi --release
export LD_LIBRARY_PATH="$PWD/target/release"   # DYLD_LIBRARY_PATH on macOS
```

You can also copy `librlmesh_capi.so`, `librlmesh_capi.dylib` or `rlmesh_capi.dll` beside your
program. It must come from the same version as `RLMesh.dll`, and the first call throws when it does
not.

RLMesh targets `net10.0` and `netstandard2.1` on 64-bit machines, works with NativeAOT, and needs
C# 9.

See [the maintainer guide](MAINTAINING.md) to work on RLMesh for C# itself.
