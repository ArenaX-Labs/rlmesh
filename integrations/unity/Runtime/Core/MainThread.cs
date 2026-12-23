using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Threading;
using System.Threading.Tasks;
using RLMesh.Interop;

namespace RLMesh.Unity
{
    /// <summary>Runs environments' calls, which arrive on RLMesh's threads, on Unity's main thread.</summary>
    internal static class MainThread
    {
        internal static readonly TimeSpan StopTimeout = TimeSpan.FromSeconds(10);
        private static readonly Queue<Action> calls = new Queue<Action>();
        private static int id;

        internal static int Waiting { get { lock (calls) return calls.Count; } }
        internal static void Claim() { id = Thread.CurrentThread.ManagedThreadId; }

        /// <summary>Waits until <see cref="Pump"/> has run the call.</summary>
        internal static T Run<T>(Env env, Func<T> call)
        {
            if (Thread.CurrentThread.ManagedThreadId == id) return call();
            var done = new TaskCompletionSource<T>(TaskCreationOptions.RunContinuationsAsynchronously);
            lock (calls) calls.Enqueue(() =>
            {
                // Stopping a server from here would wait for this call, as it would on RLMesh's thread.
                var outer = Callbacks.Running;
                Callbacks.Running = env;
                try { done.SetResult(call()); }
                catch (Exception error) { done.SetException(error); }
                finally { Callbacks.Running = outer; }
            });
            return done.Task.GetAwaiter().GetResult();
        }

        /// <summary>Runs the calls that wait now. One that arrives meanwhile waits for the next frame.</summary>
        internal static void Pump()
        {
            int waiting;
            lock (calls) waiting = calls.Count;
            for (; waiting > 0; waiting--)
            {
                Action call;
                lock (calls) call = calls.Dequeue();
                call();
            }
        }

        /// <summary>Stops a server and returns once its environment has closed. Inside a call it returns false, and the server stops after it.</summary>
        internal static bool Stop(EnvServer server)
        {
            if (Callbacks.Inside) { server.Shutdown(); return false; }
            if (!PumpUntilDone(() =>
            {
                try { server.Shutdown(); }
                catch (ObjectDisposedException) { /* It has stopped already. */ }
                finally { server.Dispose(); }
            }, StopTimeout))
                throw new TimeoutException("the server did not stop: an environment call has not returned");
            return true;
        }

        /// <summary>Does work that waits for environments, such as stopping a server, and runs their calls meanwhile.</summary>
        /// <returns>Whether the work finished in time.</returns>
        internal static bool PumpUntilDone(Action work, TimeSpan timeout)
        {
            var clock = Stopwatch.StartNew();
            var task = Task.Run(work);
            while (!task.IsCompleted && clock.Elapsed < timeout)
            {
                Pump();
                Task.WaitAny(new Task[] { task }, 1);
            }
            if (task.IsCompleted) task.GetAwaiter().GetResult();
            return task.IsCompleted;
        }
    }
}
