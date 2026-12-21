using RLMesh.Interop;

namespace RLMesh;

/// <summary>Experimental. Metadata keys an environment declares, and readers for what a run sends it.</summary>
public static unsafe class RLMeshApi
{
    /// <summary>The metadata key of an environment's step rate: how many times it steps per second of the world it simulates.</summary>
    public const string EnvTickHzKey = "rlmesh.env.v1.tick_hz";
    /// <summary>The metadata key of the reset options an environment asks for, a list of names. The one name defined is "trial_index".</summary>
    public const string EnvResetOptionsKey = "rlmesh.env.v1.reset_options";
    /// <summary>
    /// Which of the run's episodes a reset starts, counted from 0, so an environment can walk a fixed list of starting states.
    /// Null when the run sent none: it sends one only to an environment that asked for "trial_index".
    /// </summary>
    public static long? TrialIndex(Metadata? options)
    {
        if (options is null) return null;
        Value value = Value.Dict(options);
        return NativeGate.Call<long?>(() =>
        {
            using var call = value.Handle.Acquire(value);
            bool has = false; long index = 0;
            Status.Check(Native.rlmesh_trial_index(call.Value, null, &has, &index));
            return has ? index : null;
        });
    }
}
