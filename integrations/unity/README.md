# RLMesh for Unity (experimental)

Serve a Unity scene as an environment, and run a model on it from Python. The Unity package is
experimental and 0.2 does not publish it. It has not been run in the Unity Editor or in an IL2CPP
player yet.

## Serve a scene

Derive a component from `EnvBehaviour`, and add it to an object in your scene:

```csharp
using System.Collections.Generic;
using RLMesh;
using RLMesh.Unity;
using UnityEngine;

public sealed class ReachTarget : EnvBehaviour
{
    public Transform target;
    int steps;

    public override EnvSpace ObservationSpace => new BoxSpace(-10, 10, new[] { 1 });
    public override EnvSpace ActionSpace => new DiscreteSpace(3);

    public override ResetResult ResetEnv(long? seed, IReadOnlyDictionary<string, Value> options)
    {
        steps = 0;
        transform.position = Vector3.zero;
        return new ResetResult(Observe());
    }

    public override StepResult StepEnv(Value action)
    {
        transform.position += Vector3.right * 0.1f * (action.AsInt() - 1);
        float distance = Mathf.Abs(Observe()[0]);
        return new StepResult(Observe(), Reward: -distance, Terminated: distance < 0.1f, Truncated: ++steps == 200);
    }

    float[] Observe() => new[] { target.position.x - transform.position.x };
}
```

Press Play. The component logs the address it serves at, `127.0.0.1:7447` unless you change it in
the Inspector. Run a model on it from Python:

```python
import rlmesh

result = rlmesh.Model(lambda observation: 2).run("localhost:7447", episodes=10)
```

RLMesh calls every member on Unity's main thread, one call a frame. The scene serves from the frame
after the next one, once you enable the component, until you disable it, also when the window has no focus. Your `Awake`
and `Start` run first, and the spaces and other properties are read after them.

`EnvBehaviour` uses `OnEnable` and `OnDisable`. Call the base method when you override one.

Each component serves one environment at its own address. For several, add several components and
give each a port.

## Step the physics

A frame has no fixed length, so a scene with a `Rigidbody` should move its physics on in `StepEnv`:

```csharp
void Awake() { Physics.simulationMode = SimulationMode.Script; }

public override double? TickHz => 1 / Time.fixedDeltaTime;

public override StepResult StepEnv(Value action)
{
    body.AddForce(action.AsArray<float>()[0] * force, 0, 0);
    Physics.Simulate(Time.fixedDeltaTime);
    ...
}
```

The mode holds for the whole project while it plays.

## Send a camera image

Give the space the image's size, and return `Tensor.From(pixels, height, width, 3)`. The top row
comes first. `Texture2D.GetRawTextureData` gives you the bottom row first, so turn the rows around, here
of an `RGB24` texture:

```csharp
static Tensor Upright(Texture2D image)
{
    byte[] pixels = image.GetRawTextureData();
    int row = image.width * 3;
    var upright = new byte[row * image.height];
    for (int y = 0; y < image.height; y++)
        System.Buffer.BlockCopy(pixels, y * row, upright, upright.Length - (y + 1) * row, row);
    return Tensor.From(upright, image.height, image.width, 3);
}
```

## Override what you need

`EnvBehaviour` has the members of `Env` in [RLMesh for C#](../../csharp/README.md). Its methods end
in `Env`, because Unity calls `Reset` itself:

| `Env`                                               | `EnvBehaviour`                     |
| --------------------------------------------------- | ---------------------------------- |
| `Reset`, `Step`                                     | `ResetEnv`, `StepEnv`              |
| `Plan`, `Render`, `Close`                           | `PlanEnv`, `RenderEnv`, `CloseEnv` |
| `Id`                                                | The `envId` field in the Inspector |
| `RenderMode`, `TickHz`, `Chunk`, `Tags`, `Metadata` | The same names                     |

The signatures are those of `Env`, so `RenderEnv` returns a `Value`. `CloseEnv` runs each time the
component stops serving, before Unity destroys it. An error goes to the client, and one that stops
the server is logged to the Console.

## Requirements

Unity 6 on 64-bit Linux, Windows or macOS. The component needs `RLMesh.dll` for netstandard2.1 and
the `rlmesh_capi` library for your platform.

See [the maintainer guide](../../csharp/MAINTAINING.md) for how it is tested without Unity.
