# RLMesh for Unreal Engine

An Unreal Engine 5 plugin that serves game state as an [RLMesh](https://github.com/ArenaX-Labs/rlmesh) environment. While the game plays, any RLMesh model, in Python, Rust, C or C++, on this machine or across the network, can connect and call `reset` and `step`.

It runs on Win64 and Linux and uses the prebuilt RLMesh C/C++ library.

## Install

1. Copy this `RLMesh` folder into your project's `Plugins/` folder.
2. Build the RLMesh C/C++ package from a checkout of this repository. The 0.2 releases do not publish it. `mise run release:cpp:package` builds it for Linux, and `mise run release:cpp:package --target windows` cross-builds it for Win64. Each writes `target/capi-pkg/rlmesh-<version>-<platform>.tar.gz`. Unpack it into `Plugins/RLMesh/Source/ThirdParty/rlmesh/`:

   ```bash
   tar -xzf rlmesh-<version>-<platform>.tar.gz --strip-components=1 -C Plugins/RLMesh/Source/ThirdParty/rlmesh
   ```

   That folder then holds `include/`, `lib/` and, on Windows, `bin/`. The build stages the library beside your game binary.

3. Enable the plugin (Edit > Plugins > RLMesh), and add `"RLMeshUnreal"` to `PublicDependencyModuleNames` in your game module's `.Build.cs`. Set `bEnableExceptions = true` in that `.Build.cs` too: RLMesh reports failures as C++ exceptions.

## Try the example

Add an **RLMesh Reach Target** component to any actor and press Play. The log shows `Serving Unreal-v0` with the address, `127.0.0.1:7447/env`. Each episode asks a model to move the actor along X to a hidden target: the observation is the offset to the target, the action is `Discrete(3)` (back, stay, forward), and the reward is minus the remaining distance.

Drive it from Python:

```python
import rlmesh

result = rlmesh.run(rlmesh.RANDOM_SAMPLE, "127.0.0.1:7447", episodes=3)
print(result)
```

## Serve your own env

Subclass `URLMeshEnvComponent` in C++ and give it the four members of any RLMesh env:

```cpp
#include "RLMeshEnvComponent.h"

#include "MyEnvComponent.generated.h"

UCLASS(ClassGroup = (Game), meta = (BlueprintSpawnableComponent))
class UMyEnvComponent : public URLMeshEnvComponent
{
	GENERATED_BODY()

protected:
	rlmesh::spaces::Space ObservationSpace() const override { return rlmesh::spaces::Box(-1.0, 1.0, {3}); }
	rlmesh::spaces::Space ActionSpace() const override { return rlmesh::spaces::Discrete(4); }

	rlmesh::ResetResult ResetEnv(std::optional<int64_t> Seed, const std::optional<rlmesh::InfoDict>& Options) override
	{
		// Put the world back to a start state.
		return {Observe(), {}};
	}

	rlmesh::StepResult StepEnv(const std::optional<rlmesh::Value>& Action) override
	{
		// Apply Action->as_int() to the world.
		return {Observe(), Reward(), bTerminated, bTruncated, {}};
	}
};
```

`ResetEnv` and `StepEnv` run on the game thread, from the component's tick, so they may read and change actors freely. At BeginPlay the component makes its actor's root Movable, so steps can move it; turn off **Make Owner Movable** for an env that only observes a static scene, to keep its baked lighting. Draw randomness from the component's `Random` stream: each reset with a seed reseeds it before `ResetEnv` runs, so a seed replays the same random draws (physics and other engine state can still differ). An action that does not fit `ActionSpace()` structurally (wrong dtype or shape, a `Discrete` value out of range) is refused before `StepEnv` runs; a `Box` value outside its bounds follows `RLMESH_VALIDATION_POLICY`, which by default delivers it with a warning. A step takes at least one frame; for faster episodes, lower the frame time or run with a fixed time step. Set **Address** on the component to serve elsewhere (port 0 picks a free port, which `GetServedAddress` returns) and **Env Id** to name the env.

Throw `rlmesh::RecoverableEnvironmentException` from `ResetEnv` or `StepEnv` to fail one request and keep the environment usable. Any other exception ends the client's run. The component catches every RLMesh exception at the Unreal boundary and logs it under `LogRLMesh`.

See the [C++ guide](https://rlmesh.dev/docs/languages/cpp/) for spaces, values and the rest of the API.

### Optional members

Override these to give the environment a rendered frame, metadata and adapter tags. An environment that overrides none of them serves its spaces, `ResetEnv` and `StepEnv` only.

| Member           | Default     | What it does                                                                                                                                  |
| ---------------- | ----------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| `PlanEnv()`      | Nothing     | Takes the next chunk of actions before the first one reaches `StepEnv`. It runs on the game thread, for an environment that declares a chunk. |
| `RenderMode()`   | No mode     | Names the render mode clients see, such as `"rgb_array"`.                                                                                     |
| `RenderEnv()`    | No frame    | Returns the current frame for a client's `render` call. It runs on the game thread, and only when `RenderMode()` returns a mode.              |
| `EnvMetadata()`  | No metadata | Returns metadata that clients receive with the spaces. Declare the reset options that `ResetEnv` reads here.                                  |
| `Tags()`         | No tags     | Says what each observation key and action component means.                                                                                    |
| `ServeOptions()` | Unset       | Sets how the server protects its traffic and which crypto suites it accepts.                                                                  |

`EnvMetadata()` also declares the environment's timing, which a run's clock reads:

| Key                       | Value                                                                                                                                                   |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `rlmesh::ENV_TICK_HZ_KEY` | How many times the environment steps per second of the world it simulates. A run turns a time such as 100 ms into steps with it.                        |
| `rlmesh::ENV_CHUNK_KEY`   | How many upcoming actions the environment takes at once, from 1 to 1024. A run hands each chunk to `PlanEnv` and asks the model for at least that many. |

A model that declares a spec needs no code for an environment with tags. RLMesh resolves an adapter from the tags and the spec, and the adapter resizes images, packs state vectors and maps the action back.

This environment renders a frame, reads the `trial_index` reset option, and tags a camera image, a position and a position command:

```cpp
	std::optional<std::string> RenderMode() const override { return "rgb_array"; }
	std::optional<rlmesh::Value> RenderEnv() override { return Frame(); }

	std::optional<rlmesh::Metadata> EnvMetadata() const override
	{
		return rlmesh::Metadata{
			{std::string(rlmesh::ENV_RESET_OPTIONS_KEY), rlmesh::Value::list({"trial_index"})}};
	}

	std::optional<rlmesh::adapters::EnvTags> Tags() const override
	{
		return rlmesh::adapters::EnvTags::from_json(R"({
			"observation": {
				"camera": {"type": "image", "role": "image/primary"},
				"eef_pos": {"type": "state", "role": "proprio/eef_pos"}
			},
			"action": {"components": [{"role": "action/delta_eef_pos", "dim": 3}]}
		})");
	}
```

`ResetEnv` reads the option with `rlmesh::trial_index(Options)`.

## Layout

```
RLMesh.uplugin
Source/RLMeshUnreal/              the RLMeshUnreal runtime module
  Public/RLMeshEnvComponent.h     serve an env from an actor component
  Public/RLMeshReachTargetComponent.h   the example env
  Public/RLMeshGameThreadEnv.h    serves an env whose calls run on the game thread (no Unreal headers)
  Public/RLMeshIncludes.h         includes rlmesh.hpp as a third-party header
Source/ThirdParty/rlmesh/         the unpacked RLMesh package (not committed)
Tests/                            standalone tests of RLMeshGameThreadEnv.h
```

The module is named `RLMeshUnreal` rather than `RLMesh` because Unreal defines a `<MODULE>_API` export macro per module, and `RLMESH_API` is already the RLMesh C library's own.
