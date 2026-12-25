using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Tasks;
using RLMesh;
using RLMesh.Interop;
using RLMesh.Tests;

// Each check covers one way native code could reach a collected or closed environment.
Action[] checks =
{
    Checks.CollectionDuringACall, Checks.DisposeWaitsForTheStepInProgress, Checks.StoppingInsideAStep, Checks.AStepWaitsForAnotherServer, Checks.AStopInsideAStepReachesTheOtherLanesAtOnce, Checks.TwoServersShareAProcess,
    Checks.AForgottenServerStops, Checks.AWaitKeepsItsServer, Checks.DisposeEndsAWait, Checks.AWaitReportsAFailedCloseThatAStepAskedFor, Checks.CloseRunsOnceWhereverTheServerFails, Checks.ShutdownAllEndsEverything, Checks.ACloseThatHangsHoldsUpNobody,
};
if (args.Length != 0)
{
    var left = new EnvServer(new Probe(line => Console.WriteLine(line)));
    if (args[0] == "exit") { left.Start(); NativeClient.Run(left.Address); return 0; }
    // The client's run takes Ctrl-C from a process that does not handle it yet.
    Console.CancelKeyPress += (_, _) => { };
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
    public override EnvSpace ObservationSpace => new BoxSpace(-1, 1, [2]);
    public override EnvSpace ActionSpace => new DiscreteSpace(2);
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
            bool refused = false, closed = false;
            using var disposing = new ManualResetEventSlim();
            var env = new Probe(what => { if (what == "closed") { disposing.Wait(Deadline); Collect(); closed = true; } }, _ =>
            {
                refused = !EnvServer.ShutdownAll(Timeout.InfiniteTimeSpan);
                if (dispose) server!.Dispose(); else server!.Shutdown();
            });
            server = new EnvServer(env);
            server.Start();
            Client(server.Address).Join(Deadline);
            Must(SpinWait.SpinUntil(() => { lock (env.Events) return env.Events.Count > 0; }, Deadline), "the step returned");
            Must(refused, "ShutdownAll refuses inside a step");
            disposing.Set();
            server.Dispose();
            Must(closed && env.Closes == 1 && env.Events[^1] == "closed", "Dispose returned after the one close, and that came after the steps: " + string.Join(", ", env.Events));
        }
    }

    internal static void AStepWaitsForAnotherServer()
    {
        using var closing = new ManualResetEventSlim();
        using var close = new ManualResetEventSlim();
        var other = new EnvServer(new Probe(what => { if (what == "closed") { closing.Set(); close.Wait(Deadline); } }));
        other.Start();
        bool own = true, early = true, stopped = false;
        EnvServer? server = null;
        server = new EnvServer(new Probe(null, step =>
        {
            if (step != 1) return;
            own = server!.Wait();
            var stop = Go(other.Shutdown);
            closing.Wait(Deadline);
            early = other.Wait(TimeSpan.Zero);
            var release = Go(close.Set);
            stopped = other.Wait();
            stop.Join(Deadline);
            release.Join(Deadline);
        }));
        server.Start();
        NativeClient.Run(server.Address);
        server.Dispose();
        other.Dispose();
        Must(!own, "a step does not wait for its own server");
        Must(!early && stopped, "a step waits until another server has stopped");
    }

    internal static void AStopInsideAStepReachesTheOtherLanesAtOnce()
    {
        using var inside = new ManualResetEventSlim();
        using var between = new ManualResetEventSlim();
        using var told = new ManualResetEventSlim();
        using var late = new ManualResetEventSlim();
        using var let = new ManualResetEventSlim();
        var go = ServerHandle.Go;
        EnvServer? server = null;
        bool followed = true;
        var stops = new Probe(null, step =>
        {
            if (step != 1) return;
            inside.Set();
            between.Wait(Deadline);
            // The thread that shuts down starts only after this step.
            ServerHandle.Go = work => go(() => { let.Wait(Deadline); work(); });
            try { server!.Shutdown(); } finally { ServerHandle.Go = go; }
            told.Set();
            followed = late.Wait(TimeSpan.FromMilliseconds(200));
        });
        var other = new Probe(null, step => { if (step == 1) inside.Wait(Deadline); else late.Set(); });
        var copies = new Queue<Env>(new Env[] { stops, other });
        server = new EnvServer(copies.Dequeue, 2);
        server.Start();
        string address = server.Address;
        // Holds the other lane between its two steps until the server was told to stop.
        void Hold() { between.Set(); told.Wait(Deadline); }
        var client = Go(() => { try { NativeClient.Run(address, 2, Hold); } catch (Exception) { /* The server stops under it. */ } });
        client.Join(Deadline);
        let.Set();
        server.Dispose();
        Must(told.IsSet && !followed && stops.Steps == 1 && other.Steps == 1, "no lane starts a step once another's step has stopped the server");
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

    internal static void AWaitKeepsItsServer()
    {
        using var stopped = new ManualResetEventSlim();
        int closes = 0;
        string address = "";
        var wait = Go(() => { address = WaitAlone(text => address = text, () => closes++); stopped.Set(); });
        Must(SpinWait.SpinUntil(() => address != "", Deadline), "it serves");
        for (int i = 0; i < 5; i++) Collect();
        Must(closes == 0 && !stopped.IsSet, "a collection does not stop a server someone waits for");
        Must(EnvServer.ShutdownAll(Timeout.InfiniteTimeSpan) && wait.Join(Deadline) && closes == 1, "ShutdownAll ends the wait");
    }
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static string WaitAlone(Action<string> serving, Action onClose)
    {
        var server = Served(_ => { }, onClose);
        server.Start();
        serving(server.Address);
        server.Wait();
        return "stopped";
    }

    internal static void AWaitReportsAFailedCloseThatAStepAskedFor()
    {
        EnvServer? server = null;
        using (server = new EnvServer(new Probe(what => { if (what == "closed") throw new InvalidOperationException("stuck valve"); }, _ => server!.Shutdown())))
        {
            server.Start();
            var client = Client(server.Address);
            try { while (!server.Wait(TimeSpan.FromMilliseconds(5))) { } Must(false, "the failed close is reported"); }
            catch (RLMeshException error) { Must(error.Message.Contains("stuck valve"), error.Message); }
            Must(server.Wait(TimeSpan.Zero), "a stopped server still answers");
            client.Join(Deadline);
        }
        Must(server.Wait(), "a disposed server has stopped");
    }

    internal static void DisposeEndsAWait()
    {
        var server = new EnvServer(new Probe());
        server.Start();
        Must(!server.Wait(TimeSpan.Zero), "a serving server has not stopped");
        bool stopped = false;
        using var waiting = new ManualResetEventSlim();
        var wait = Go(() => { waiting.Set(); stopped = server.Wait(); });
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

        var shared = new Probe();
        using (new EnvServer(shared))
        {
            try { _ = new EnvServer(shared); Must(false, "one environment has one server"); } catch (ArgumentException) { }
            Must(shared.Closes == 0, "a refused second server leaves the first one's environment open");
        }
        Must(shared.Closes == 1, "the first server closes it");

        using var holder = new EnvServer(new Probe());
        var unbound = new Probe();
        try { _ = new EnvServer(unbound, holder.Address); Must(false, "the address is taken"); } catch (IOException) { }
        Must(unbound.Closes == 1, "a failed bind closes the environment");

        var made = new List<Probe>();
        try { _ = new EnvServer(() => { if (made.Count == 2) throw new IOException("no more"); made.Add(new Probe()); return made[^1]; }, 3); Must(false, "the factory failed"); }
        catch (IOException) { }
        Must(made.Count == 2 && made.All(env => env.Closes == 1), "a failed factory closes the copies it made");

        var served = new Probe();
        using (new EnvServer(served))
        {
            var spare = new List<Probe>();
            Probe Next() { spare.Add(new Probe()); return spare[^1]; }
            int calls = 0;
            try { _ = new EnvServer(() => ++calls == 2 ? served : Next(), 3); Must(false, "one copy has a server already"); } catch (ArgumentException) { }
            Must(spare.Count == 2 && spare.All(env => env.Closes == 1) && served.Closes == 0, "a refused factory closes its own copies only");
            calls = 0;
            try { _ = new EnvServer(() => ++calls == 1 ? served : throw new IOException("no more"), 2); Must(false, "the factory failed"); } catch (IOException) { }
            Must(served.Closes == 0, "a failed factory leaves another server's environment open");
        }

        var throws = new Probe(what => { if (what == "closed") throw new InvalidOperationException("stuck valve"); });
        using var failing = new EnvServer(throws);
        try { failing.Shutdown(); Must(false, "a failed close is reported"); }
        catch (RLMeshException error) { Must(error.Message.Contains("stuck valve"), error.Message); }
        failing.Dispose();
        Must(throws.Closes == 1, "a close that throws runs once");
    }

    internal static void ACloseThatHangsHoldsUpNobody()
    {
        using var release = new ManualResetEventSlim(); using var closing = new ManualResetEventSlim();
        EnvServer? server = null;
        var env = new Probe(what => { if (what == "closed") { closing.Set(); release.Wait(Deadline); } }, _ => server!.Dispose());
        server = new EnvServer(env, options: new() { CloseTimeout = TimeSpan.FromMilliseconds(50) });
        server.Start();
        var client = Client(server.Address);
        Must(closing.Wait(Deadline), "the close began");
        try { while (!server.Wait(TimeSpan.FromMilliseconds(5))) { } Must(false, "the close timed out"); }
        catch (RLMeshException error) { Must(error.Message.Contains("timed out"), error.Message); }
        Must(server.Wait(TimeSpan.Zero), "asking does not wait for the close");
        Must(!EnvServer.ShutdownAll(TimeSpan.FromMilliseconds(50)), "ShutdownAll gives up in time");
        using (new EnvServer(new Probe())) { }
        release.Set();
        Must(EnvServer.ShutdownAll(Deadline) && env.Closes == 1, "it stops once the close returns");
        client.Join(Deadline);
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
