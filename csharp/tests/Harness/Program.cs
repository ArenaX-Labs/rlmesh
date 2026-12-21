using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Tasks;
using RLMesh;
using RLMesh.Tests;

// Each check covers one way native code could reach a collected or closed environment.
Action[] checks =
{
    Checks.CollectionDuringACall, Checks.DisposeWaitsForTheStepInProgress, Checks.StoppingInsideAStep, Checks.TwoServersShareAProcess,
    Checks.AForgottenServerStops, Checks.DisposeEndsAWait, Checks.CloseRunsOnceWhereverTheServerFails, Checks.ShutdownAllEndsEverything,
};
if (args.Length != 0)
{
    var left = new EnvServer(new Probe(line => Console.WriteLine(line)));
    if (args[0] == "exit") { left.Start(); NativeClient.Run(left.Address); return 0; }
    new Thread(() => { try { NativeClient.Run(left.Address); } catch (Exception) { /* It dials before the server starts. */ } }) { IsBackground = true }.Start();
    left.Serve();
    return 0;
}
foreach (var check in checks) { check(); Console.WriteLine("passed " + check.Method.Name); }
return 0;

sealed class Probe(Action<string>? log = null, Action<int>? onStep = null) : Env
{
    internal readonly List<string> Events = new();
    internal int Closes, Steps;
    private void Note(string what) { lock (Events) Events.Add(what); log?.Invoke(what); }
    public override EnvSpace ObservationSpace { get; } = new BoxSpace(-1, 1, [2]);
    public override EnvSpace ActionSpace { get; } = new DiscreteSpace(2);
    public override ResetResult Reset(long? seed, IReadOnlyDictionary<string, Value> options) => new(new float[2]);
    public override StepResult Step(Value action)
    {
        int step = Interlocked.Increment(ref Steps);
        onStep?.Invoke(step);
        if (step <= 3) Note("step " + step);
        return new(new[] { 0f, action.AsInt() }, 1, Truncated: step % 5 == 0);
    }
    public override void Close() { Interlocked.Increment(ref Closes); Note("closed"); }
}

static class Checks
{
    private static readonly TimeSpan Deadline = TimeSpan.FromSeconds(20);

    private static void Must(bool holds, string what) { if (!holds) throw new Exception("FAILED: " + what); }
    private static void Collect() { GC.Collect(); GC.WaitForPendingFinalizers(); GC.Collect(); }
    private static Thread Go(ThreadStart work) { var thread = new Thread(work) { IsBackground = true }; thread.Start(); return thread; }
    private static Thread Client(string address) => Go(() => { try { NativeClient.Run(address); } catch (Exception) { /* The server may stop under it. */ } });

    internal static void CollectionDuringACall()
    {
        int steps = 0, closes = 0;
        using (var server = Served(step => { Collect(); steps = step; }, () => closes++))
        {
            server.Start();
            NativeClient.Run(server.Address, 10);
        }
        Must(steps == 50, "the server stepped an environment nothing else refers to");
        Must(closes == 1, "it closed once");
    }
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static EnvServer Served(Action<int> onStep, Action onClose) => new(new Probe(what => { if (what == "closed") onClose(); }, onStep));

    internal static void DisposeWaitsForTheStepInProgress()
    {
        using var entered = new ManualResetEventSlim(); using var release = new ManualResetEventSlim();
        var env = new Probe(onStep: _ => { entered.Set(); release.Wait(Deadline); });
        var server = new EnvServer(env);
        server.Start();
        var client = Client(server.Address);
        Must(entered.Wait(Deadline), "a step began");
        bool closedFirst = false;
        var dispose = Go(() => { server.Dispose(); closedFirst = env.Closes == 1; });
        Must(!dispose.Join(TimeSpan.FromMilliseconds(50)), "Dispose waits while a step runs");
        release.Set();
        Must(dispose.Join(Deadline) && closedFirst, "Dispose returned after the environment closed");
        Must(env.Events.SequenceEqual(new[] { "step 1", "closed" }), "the step finished before the close: " + string.Join(", ", env.Events));
        client.Join(Deadline);
    }

    internal static void StoppingInsideAStep()
    {
        foreach (bool dispose in new[] { false, true })
        {
            EnvServer? server = null;
            bool refused = false;
            var env = new Probe(onStep: _ =>
            {
                refused = !EnvServer.ShutdownAll(Deadline);
                if (dispose) server!.Dispose(); else server!.Shutdown();
            });
            server = new EnvServer(env);
            server.Start();
            Client(server.Address).Join(Deadline);
            Must(SpinWait.SpinUntil(() => env.Closes == 1, Deadline), "the environment closed after its step");
            Must(refused, "ShutdownAll refuses inside a step");
            Must(env.Events.SequenceEqual(new[] { "step 1", "closed" }), "the step returned first");
            server.Dispose();
            Must(env.Closes == 1, "it closed once");
        }
    }

    internal static void TwoServersShareAProcess()
    {
        var envs = new[] { new Probe(), new Probe() };
        var servers = envs.Select(env => new EnvServer(env)).ToArray();
        foreach (var server in servers) server.Start();
        Parallel.ForEach(servers, server => NativeClient.Run(server.Address, 5));
        servers[0].Dispose();
        Must(envs[0].Closes == 1 && envs[1].Closes == 0, "only the stopped server closed its environment");
        NativeClient.Run(servers[1].Address);
        servers[1].Dispose();
        Must(envs[0].Steps == 25 && envs[1].Steps == 30 && envs[1].Closes == 1, "each server drove its own environment");
    }

    internal static void AForgottenServerStops()
    {
        int closes = 0;
        Forget(() => Interlocked.Increment(ref closes));
        Must(SpinWait.SpinUntil(() => { Collect(); return Volatile.Read(ref closes) == 1; }, Deadline), "a collected server closed its environment");
    }
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void Forget(Action onClose) { var server = Served(_ => { }, onClose); server.Start(); NativeClient.Run(server.Address); }

    internal static void DisposeEndsAWait()
    {
        var server = new EnvServer(new Probe());
        server.Start();
        Must(!server.Wait(TimeSpan.Zero), "a serving server has not stopped");
        bool stopped = false;
        using var waiting = new ManualResetEventSlim();
        var wait = Go(() => { waiting.Set(); try { stopped = server.Wait(); } catch (ObjectDisposedException) { stopped = true; } });
        waiting.Wait(Deadline);
        server.Dispose();
        Must(wait.Join(Deadline) && stopped, "a wait ends when the server stops");
        try { server.Start(); Must(false, "a disposed server refuses to start"); } catch (ObjectDisposedException) { }
    }

    internal static void CloseRunsOnceWhereverTheServerFails()
    {
        var unstarted = new Probe();
        using (new EnvServer(unstarted)) { }
        Must(unstarted.Closes == 1, "a server that never started closes its environment");

        var first = new Probe();
        using var server = new EnvServer(first);
        server.Start();
        try { server.Start(); Must(false, "a second start is refused"); } catch (InvalidOperationException) { }
        server.Dispose(); server.Dispose();
        Must(first.Closes == 1, "a failed start and two disposes close once");

        using var holder = new EnvServer(new Probe());
        var unbound = new Probe();
        try { _ = new EnvServer(unbound, holder.Address); Must(false, "the address is taken"); } catch (IOException) { }
        Must(unbound.Closes == 1, "a failed bind closes the environment");

        var made = new List<Probe>();
        try { _ = new EnvServer(() => { if (made.Count == 2) throw new IOException("no more"); made.Add(new Probe()); return made[^1]; }, 3); Must(false, "the factory failed"); }
        catch (IOException) { }
        Must(made.Count == 2 && made.All(env => env.Closes == 1), "a failed factory closes the copies it made");

        var throws = new Probe(what => { if (what == "closed") throw new InvalidOperationException("stuck valve"); });
        using var failing = new EnvServer(throws);
        try { failing.Shutdown(); Must(false, "a failed close is reported"); }
        catch (RLMeshException error) { Must(error.Message.Contains("stuck valve"), error.Message); }
        failing.Dispose();
        Must(throws.Closes == 1, "a close that throws runs once");
    }

    internal static void ShutdownAllEndsEverything()
    {
        using var release = new ManualResetEventSlim(); using var entered = new ManualResetEventSlim();
        var busy = new Probe(onStep: _ => { entered.Set(); release.Wait(Deadline); });
        var idle = new Probe();
        using var one = new EnvServer(busy); using var two = new EnvServer(idle);
        one.Start(); two.Start();
        var client = Client(one.Address);
        Must(entered.Wait(Deadline), "a step began");
        Must(!EnvServer.ShutdownAll(TimeSpan.FromMilliseconds(100)), "a step in progress keeps the process loaded");
        release.Set();
        Must(EnvServer.ShutdownAll(Deadline), "every server stopped");
        Must(busy.Closes == 1 && idle.Closes == 1, "every environment closed once");
        client.Join(Deadline);
        Must(EnvServer.ShutdownAll(TimeSpan.Zero), "a second shutdown has nothing to do");
    }
}
