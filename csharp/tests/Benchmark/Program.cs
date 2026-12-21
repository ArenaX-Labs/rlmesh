using System;
using System.Collections.Generic;
using System.Diagnostics;
using RLMesh;
using RLMesh.Interop;

sealed class Still : Env
{
    private readonly Value observation = new float[4];
    public override EnvSpace ObservationSpace { get; } = new BoxSpace(-1, 1, [4]);
    public override EnvSpace ActionSpace { get; } = new DiscreteSpace(2);
    public override ResetResult Reset(long? seed, IReadOnlyDictionary<string, Value> options) => new(observation);
    public override StepResult Step(Value action) => new(observation, 0);
}

static unsafe class Program
{
    private const int Measured = 10000, Budget = 256;

    private static void Steps(RLMeshBinding* binding, int count)
    {
        Value action = 0;
        for (int i = 0; i < count; i++)
        {
            RLMeshValue* observation = null; RLMeshValue* info = null;
            double reward; bool terminated, truncated;
            Status.Check(Native.rlmesh_binding_step(binding, action.Pointer, &observation, &reward, &terminated, &truncated, &info));
            Native.rlmesh_value_free(observation); Native.rlmesh_value_free(info);
        }
        GC.KeepAlive(action);
    }

    private static void Main(string[] args)
    {
        var (env, _) = ServerHandle.Wrap(new Still());
        var options = new RLMeshBindOptions { struct_size = (UIntPtr)sizeof(RLMeshBindOptions) };
        RLMeshBinding* binding = null;
        Status.Check(Native.rlmesh_bind(new RLMeshModelTarget { kind = RLMeshModelTargetKind.RLMESH_MODEL_TARGET_KIND_RANDOM_SAMPLE }, Native.rlmesh_env_target((RLMeshEnv*)env), &options, &binding));
        RLMeshValue* observation = null; RLMeshValue* info = null;
        Status.Check(Native.rlmesh_binding_reset(binding, null, null, &observation, &info));
        Steps(binding, 1000);
        if (args.Length != 0)
        {
            Console.WriteLine("ready");
            while (Console.ReadLine() != null)
            {
                var timer = Stopwatch.StartNew(); Steps(binding, Measured); timer.Stop();
                Console.WriteLine(timer.Elapsed.TotalNanoseconds / Measured);
            }
            return;
        }
        GC.Collect(); GC.WaitForPendingFinalizers();
        long before = GC.GetTotalAllocatedBytes(precise: true);
        Steps(binding, Measured);
        double each = (GC.GetTotalAllocatedBytes(precise: true) - before) / (double)Measured;
        Console.WriteLine($"C# allocates {each:F1} bytes a step (budget {Budget})");
        if (each > Budget) Environment.Exit(1);
    }
}
