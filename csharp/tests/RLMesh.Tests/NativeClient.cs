using System;
using RLMesh.Interop;

namespace RLMesh.Tests;

internal sealed unsafe class NativeClient : IDisposable
{
    private readonly byte[] address;
    private RLMeshRemoteEnv* remote;
    internal NativeClient(string address) { this.address = Utf8.Encode(address, true); }
    private RLMeshRemoteEnv* Remote()
    {
        if (remote != null) return remote;
        fixed (byte* text = address)
        {
            var options = new RLMeshRemoteEnvOptions { struct_size = (UIntPtr)sizeof(RLMeshRemoteEnvOptions), address = (sbyte*)text };
            RLMeshRemoteEnv* output = null;
            Status.Check(Native.rlmesh_remote_env_new(&options, &output));
            remote = output;
        }
        return remote;
    }
    internal void Run() => NativeGate.Call(() =>
    {
        var options = new RLMeshRunOptions
        {
            struct_size = (UIntPtr)sizeof(RLMeshRunOptions), has_episodes = 1, episodes = 1, execution_horizon = 1,
        };
        RLMeshRunResult* result = null;
        try
        {
            fixed (byte* text = address)
                Status.Check(Native.rlmesh_run(new RLMeshModelTarget { kind = RLMeshModelTargetKind.RLMESH_MODEL_TARGET_KIND_RANDOM_SAMPLE },
                    Native.rlmesh_address_target((sbyte*)text), &options, &result));
        }
        finally { Native.rlmesh_run_result_free(result); }
    });
    public void Dispose() { if (remote != null) Native.rlmesh_remote_env_free(remote); }
    internal bool RawResetFails()
    {
        RLMeshValue* observation = null; RLMeshValue* info = null;
        try
        {
            RLMeshRemoteEnv* client;
            try { client = Remote(); }
            catch (Exception) { return true; }
            return Native.rlmesh_remote_env_reset(client, null, null, &observation, &info) != RLMeshStatus.RLMESH_OK;
        }
        finally { Native.rlmesh_value_free(observation); Native.rlmesh_value_free(info); }
    }
}
