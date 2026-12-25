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

        /// <summary>What the library calls a refusal of a server that was told to stop.</summary>
        private const string Stopped = "the env stopped serving";

        /// <summary>
        /// Waits until <see cref="Pump"/> has run the call. It is dropped when its server was told to stop by then, unless it is
        /// the <paramref name="last"/>.
        /// </summary>
        internal static T Run<T>(Env env, Func<T> call, bool last = false)
        {
            if (Thread.CurrentThread.ManagedThreadId == id) return call();
            var done = new TaskCompletionSource<T>(TaskCreationOptions.RunContinuationsAsynchronously);
            lock (calls) calls.Enqueue(() =>
            {
                // Stopping a server from here would wait for this call, as it would on RLMesh's thread.
                var outer = Callbacks.Lent;
                Callbacks.Lent = env;
                try { done.SetResult(env.Stopping == null || last ? call() : throw new RLMeshException(Stopped)); }
                catch (Exception error) { done.SetException(error); }
                finally { Callbacks.Lent = outer; }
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
            // Before the pump below, so that it drops the call that waits.
            server.Ask();
            if (!PumpUntilDone(() =>
            {
                try { server.Shutdown(); }
                catch (ObjectDisposedException) { /* It has stopped already. */ }
                finally { server.Dispose(); }
            }, StopTimeout))
                throw new TimeoutException("the server did not stop: an environment call has not returned");
            return true;
        }

        /// <summary>Stops every server. False when one did not stop in time.</summary>
        internal static bool StopAll()
        {
            // Before the pump below, so that it drops the calls that wait.
            EnvServer.ShutdownAll(TimeSpan.Zero);
            return PumpUntilDone(() => EnvServer.ShutdownAll(StopTimeout), StopTimeout);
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
