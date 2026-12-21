using System;
using RLMesh.Interop;

namespace RLMesh.Tests;

/// <summary>A client in this process that plays random actions, through the C API.</summary>
internal static unsafe class NativeClient
{
    internal static void Run(string address, ulong episodes = 1)
    {
        var options = new RLMeshRunOptions { struct_size = (UIntPtr)sizeof(RLMeshRunOptions), has_episodes = 1, episodes = episodes };
        RLMeshRunResult* result = null;
        fixed (byte* text = Utf8.Encode(address))
            Status.Check(Native.rlmesh_run(new RLMeshModelTarget { kind = RLMeshModelTargetKind.RLMESH_MODEL_TARGET_KIND_RANDOM_SAMPLE },
                Native.rlmesh_address_target((sbyte*)text), &options, &result));
        Native.rlmesh_run_result_free(result);
    }
}
