using System;
using RLMesh.Spaces;

namespace RLMesh.Unity
{
    public sealed class MainThreadEnv : IEnv, IClose, IRender, IRenderMode, IMetadata, IId
    {
        private readonly MainThreadDispatcher dispatcher;
        private readonly IEnv env;
        public MainThreadEnv(MainThreadDispatcher dispatcher, IEnv env)
        {
            this.dispatcher = dispatcher ?? throw new ArgumentNullException(nameof(dispatcher));
            this.env = env ?? throw new ArgumentNullException(nameof(env));
        }
        public Space ObservationSpace => dispatcher.Call(() => env.ObservationSpace);
        public Space ActionSpace => dispatcher.Call(() => env.ActionSpace);
        public ResetResult Reset(long? seed, Metadata options) => dispatcher.Call(() => env.Reset(seed, options));
        public StepResult Step(Value action) => dispatcher.Call(() => env.Step(action));
        public Value Render() => env is IRender render ? dispatcher.Call(render.Render) : null;
        public string RenderMode => env is IRenderMode mode ? dispatcher.Call(() => mode.RenderMode) : null;
        public Metadata Metadata => env is IMetadata metadata ? dispatcher.Call(() => metadata.Metadata) : null;
        public string Id => env is IId id ? dispatcher.Call(() => id.Id) : null;
        public void Close() { if (env is IClose close) dispatcher.CallLast(close.Close); }
    }
}
