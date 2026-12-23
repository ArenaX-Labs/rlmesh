#nullable enable
using System;
using System.Runtime.InteropServices;
using RLMesh.Interop;

namespace RLMesh.Tests;

/// <summary>A client in this process that plays random actions, through the C API.</summary>
internal static unsafe class NativeClient
{
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate RLMeshStatus OnStepFn(IntPtr user, RLMeshStepEvent* step, RLMeshFlow* flow);

    /// <param name="onStep">Called with each step's answer, before that lane is stepped again.</param>
    internal static void Run(string address, ulong episodes = 1, Action? onStep = null)
    {
        OnStepFn call = (_, _, _) => { onStep?.Invoke(); return RLMeshStatus.RLMESH_OK; };
        RLMeshRunHooks* hooks = null;
        if (onStep != null)
        {
            var table = new RLMeshRunHooksVtable { struct_size = (UIntPtr)sizeof(RLMeshRunHooksVtable), on_step = Marshal.GetFunctionPointerForDelegate(call) };
            Status.Check(Native.rlmesh_run_hooks_new(&table, null, &hooks));
        }
        try { Run(address, episodes, hooks); }
        finally { if (hooks != null) Native.rlmesh_run_hooks_free(hooks); GC.KeepAlive(call); }
    }

    private static void Run(string address, ulong episodes, RLMeshRunHooks* hooks)
    {
        var options = new RLMeshRunOptions { struct_size = (UIntPtr)sizeof(RLMeshRunOptions), has_episodes = 1, episodes = episodes, hooks = hooks };
        RLMeshRunResult* result = null;
        fixed (byte* text = Utf8.Encode(address))
            Status.Check(Native.rlmesh_run(new RLMeshModelTarget { kind = RLMeshModelTargetKind.RLMESH_MODEL_TARGET_KIND_RANDOM_SAMPLE },
                Native.rlmesh_address_target((sbyte*)text), &options, &result));
        Native.rlmesh_run_result_free(result);
    }
}
