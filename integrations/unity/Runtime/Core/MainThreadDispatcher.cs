using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using RLMesh.Internal;

namespace RLMesh.Unity
{
    public sealed class MainThreadDispatcher : IDisposable
    {
        private readonly int mainThread = Thread.CurrentThread.ManagedThreadId;
        private readonly object gate = new object();
        private readonly Queue<Job> queue = new Queue<Job>();
        private readonly CancellationToken shuttingDown;
        private readonly CancellationTokenRegistration registration;
        private bool draining, closed;

        public MainThreadDispatcher(CancellationToken shuttingDown)
        {
            UnityEnvHost.AssertMainThreadIfInitialized();
            this.shuttingDown = shuttingDown;
            registration = shuttingDown.Register(Drain);
        }

        public int PendingCount { get { lock (gate) return queue.Count; } }
        public bool IsMainThread => Thread.CurrentThread.ManagedThreadId == mainThread;
        internal bool IsClosed { get { lock (gate) return closed; } }

        public T Call<T>(Func<T> callback) => Call(callback, false);

        // Runs an environment's own close, which the server asks for after the drain began.
        internal void CallLast(Action callback) => Call(() => { callback(); return true; }, true);

        // The token check also refuses calls before its registration has obtained gate.
        private bool Refuses(bool last) => closed || !last && (draining || shuttingDown.IsCancellationRequested);

        private T Call<T>(Func<T> callback, bool last)
        {
            if (callback == null) throw new ArgumentNullException(nameof(callback));
            Job<T> job;
            lock (gate)
            {
                // Admission and enqueue share a lock with Drain and Close.
                if (Refuses(last)) throw Ended();
                job = new Job<T>(callback, last);
                if (!IsMainThread) queue.Enqueue(job);
            }
            // Never hold gate across authored code: callbacks may re-enter Call.
            if (IsMainThread) job.Run();
            return job.Result.GetAwaiter().GetResult();
        }

        public void Pump()
        {
            if (!IsMainThread) throw new InvalidOperationException("Pump must run on the Unity main thread");
            // Limit this tick to requests already queued. A busy client must not
            // starve the Editor loop or its reload coordinator.
            int count = PendingCount;
            for (int i = 0; i < count; i++)
            {
                Job job;
                lock (gate)
                {
                    if (queue.Count == 0) return;
                    job = queue.Dequeue();
                    if (Refuses(job.Last)) { job.Fail(Ended()); continue; }
                }
                job.Run();
            }
        }

        // Fails every waiting and future call but an environment's own close, which still needs Pump.
        internal void Drain()
        {
            lock (gate)
            {
                draining = true;
                for (int i = queue.Count; i > 0; i--)
                {
                    var job = queue.Dequeue();
                    if (job.Last) queue.Enqueue(job); else job.Fail(Ended());
                }
            }
        }

        public void Close()
        {
            lock (gate)
            {
                closed = true;
                while (queue.Count != 0) queue.Dequeue().Fail(Ended());
            }
        }

        public void Dispose() { Close(); registration.Dispose(); }
        private static RuntimeError Ended() => new RuntimeError("the Unity environment is shutting down");

        private abstract class Job
        {
            public readonly bool Last;
            protected Job(bool last) { Last = last; }
            public abstract void Run();
            public abstract void Fail(Exception error);
        }

        private sealed class Job<T> : Job
        {
            private readonly Func<T> callback;
            private readonly CallbackContext.Snapshot context;
            private readonly TaskCompletionSource<T> completion = new TaskCompletionSource<T>(TaskCreationOptions.RunContinuationsAsynchronously);
            public Job(Func<T> callback, bool last) : base(last) { this.callback = callback; context = CallbackContext.Capture(); }
            public Task<T> Result => completion.Task;
            public override void Fail(Exception error) { completion.TrySetException(error); }
            public override void Run()
            {
                T result = default(T);
                Exception failure = null;
                using (context.Enter())
                {
                    try { result = callback(); }
                    catch (Exception error) { failure = error; }
                }
                if (failure != null) Fail(failure);
                else completion.TrySetResult(result);
            }
        }
    }
}
