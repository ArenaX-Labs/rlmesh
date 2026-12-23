using System.Collections.Generic;
using RLMesh.Adapters;

namespace RLMesh.Unity
{
    /// <summary>An environment whose calls run on Unity's main thread. A server reads the properties there already.</summary>
    internal sealed class MainThreadEnv : Env
    {
        private readonly Env env;
        internal MainThreadEnv(Env env) { this.env = env; }

        public override ResetResult Reset(long? seed, IReadOnlyDictionary<string, Value> options) => MainThread.Run(this, () => env.Reset(seed, options));
        public override StepResult Step(Value action) => MainThread.Run(this, () => env.Step(action));
        public override void Plan(IReadOnlyList<Value> actions) => MainThread.Run(this, () => { env.Plan(actions); return true; });
        public override Value Render() => MainThread.Run(this, env.Render);
        public override void Close() => MainThread.Run(this, () => { env.Close(); return true; }, last: true);

        public override EnvSpace ObservationSpace => env.ObservationSpace;
        public override EnvSpace ActionSpace => env.ActionSpace;
        public override string Id => env.Id;
        public override string RenderMode => env.RenderMode;
        public override double? TickHz => env.TickHz;
        public override int? Chunk => env.Chunk;
        public override EnvTags Tags => env.Tags;
        public override IReadOnlyDictionary<string, Value> Metadata => env.Metadata;
    }
}
