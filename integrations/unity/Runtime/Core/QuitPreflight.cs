using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Threading.Tasks;

namespace RLMesh.Unity
{
    public static class QuitPreflight
    {
        public static bool TryShutdown(TimeSpan timeout, Func<TimeSpan, bool> shutdown,
            Func<IReadOnlyList<string>> pending, Action pump, Action<string> report)
        {
            if (timeout < TimeSpan.Zero) throw new ArgumentOutOfRangeException(nameof(timeout));
            var clock = Stopwatch.StartNew();
            var attempt = Task.Run(() => shutdown(timeout));
            try
            {
                // An environment's own close runs on this thread.
                while (!attempt.Wait(1) && clock.Elapsed < timeout) pump();
                if (attempt.IsCompleted && attempt.GetAwaiter().GetResult()) return true;
            }
            catch (Exception error) { report("RLMesh quit shutdown failed: " + error); }
            _ = attempt.ContinueWith(task => { _ = task.Exception; }, TaskContinuationOptions.OnlyOnFaulted);
            report("RLMesh quit shutdown incomplete; process exit may proceed. Pending: " + string.Join("; ", pending()));
            return false;
        }
    }
}
