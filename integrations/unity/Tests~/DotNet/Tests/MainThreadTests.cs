using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Threading;
using RLMesh.Tests;
using Xunit;

[assembly: CollectionBehavior(DisableTestParallelization = true)]
namespace RLMesh.Unity.Tests;

public sealed class MainThreadTests
{
    private static readonly TimeSpan Deadline = TimeSpan.FromSeconds(30);

    private sealed class Scene : Env
    {
        private readonly int thread = Environment.CurrentManagedThreadId;
        internal int Resets, Steps, Closes, Plans;
        internal bool Strayed;
        internal Action OnStep = () => { }, OnClose = () => { };
        private void Check() => Strayed |= thread != Environment.CurrentManagedThreadId;
        public override EnvSpace ObservationSpace { get { Check(); return new DiscreteSpace(10); } }
        public override EnvSpace ActionSpace { get { Check(); return new DiscreteSpace(3); } }
        public override string Id => "Fake-v0";
        public override string RenderMode => "rgb_array";
        public override double? TickHz => 50;
        public override IReadOnlyDictionary<string, Value> Metadata { get; } = new Dictionary<string, Value> { ["scene"] = "test" };
        public override ResetResult Reset(long? seed, IReadOnlyDictionary<string, Value> options) { Check(); Resets++; Steps = 0; return new(0); }
        public override StepResult Step(Value action) { Check(); OnStep(); return new(++Steps, -Steps, Steps == 3); }
        public override void Plan(IReadOnlyList<Value> actions) { Check(); Plans++; }
        public override Value Render() { Check(); return Tensor.From(new byte[3], 1, 1, 3); }
        public override void Close() { Check(); Closes++; OnClose(); }
    }

    private static EnvServer Serve(Scene scene)
    {
        MainThread.Claim();
        var server = new EnvServer(new MainThreadEnv(scene));
        server.Start();
        return server;
    }
    private static Thread Client(EnvServer server, List<Exception> failures = null)
    {
        string address = server.Address;
        var thread = new Thread(() => { try { NativeClient.Run(address); } catch (Exception error) { failures?.Add(error); } }) { IsBackground = true };
        thread.Start();
        return thread;
    }
    private static void PumpUntil(Func<bool> done)
    {
        var clock = Stopwatch.StartNew();
        while (!done()) { MainThread.Pump(); Assert.True(clock.Elapsed < Deadline, "a call on the main thread deadlocked"); }
    }

    [Fact]
    public void PythonDrivesAnEnvOnTheMainThread()
    {
        var scene = new Scene();
        var server = Serve(scene);
        string root = Environment.GetEnvironmentVariable("RLMESH_TEST_ROOT");
        using var client = Process.Start(new ProcessStartInfo("uv", new[] { "run", "--no-sync", "python", Path.Combine(root, "integrations/unity/Tests~/client.py"), server.Address }) { WorkingDirectory = root, RedirectStandardError = true });
        PumpUntil(() => client.HasExited);
        Assert.True(client.ExitCode == 0, client.StandardError.ReadToEnd());
        MainThread.Stop(server);
        Assert.Equal((3, 1, false), (scene.Resets, scene.Closes, scene.Strayed));
    }

    [Fact]
    public void SeveralServersShareTheMainThread()
    {
        var scenes = Enumerable.Range(0, 3).Select(_ => new Scene()).ToArray();
        var servers = scenes.Select(Serve).ToArray();
        var clients = servers.Select(server => Client(server)).ToArray();
        PumpUntil(() => clients.All(client => !client.IsAlive));
        foreach (var server in servers) MainThread.Stop(server);
        Assert.All(scenes, scene => Assert.Equal((3, 1, false), (scene.Steps, scene.Closes, scene.Strayed)));
    }

    [Fact]
    public void StoppingDropsTheCallThatStillWaitsForTheMainThread()
    {
        var scene = new Scene();
        var server = Serve(scene);
        var client = Client(server);
        Assert.True(SpinWait.SpinUntil(() => MainThread.Waiting > 0, Deadline));
        MainThread.Stop(server);
        Assert.Equal((0, 1, false), (scene.Resets, scene.Closes, scene.Strayed));
        MainThread.Stop(new EnvServer(new MainThreadEnv(new Scene()), server.Address[..server.Address.IndexOf('#')]));
        client.Join(Deadline);
    }

    [Fact]
    public void AStepCanStopItsOwnServer()
    {
        var scene = new Scene();
        EnvServer server = null;
        scene.OnStep = () => MainThread.Stop(server);
        server = Serve(scene);
        var client = Client(server);
        PumpUntil(() => scene.Closes == 1);
        Assert.Equal((1, false), (scene.Steps, scene.Strayed));
        MainThread.Stop(server);
        Assert.Equal(1, scene.Closes);
        client.Join(Deadline);
    }

    [Fact]
    public void AStepThatStopsItsServerAndWaitsForItReturns()
    {
        var scene = new Scene();
        EnvServer server = null;
        scene.OnStep = () => { server.Shutdown(); server.Wait(); };
        server = Serve(scene);
        var client = Client(server);
        PumpUntil(() => scene.Closes == 1);
        Assert.Equal((1, false), (scene.Steps, scene.Strayed));
        MainThread.Stop(server);
        client.Join(Deadline);
    }

    [Fact]
    public void QuittingDropsTheCallsThatStillWaitForTheMainThread()
    {
        var scenes = Enumerable.Range(0, 2).Select(_ => new Scene()).ToArray();
        var clients = scenes.Select(Serve).Select(server => Client(server)).ToArray();
        Assert.True(SpinWait.SpinUntil(() => MainThread.Waiting == 2, Deadline));
        Assert.True(MainThread.StopAll());
        Assert.All(scenes, scene => Assert.Equal((0, 1), (scene.Resets, scene.Closes)));
        foreach (var client in clients) client.Join(Deadline);
    }

    [Fact]
    public void ACallThatWaitsForTheMainThreadIsDroppedWhenAnotherCopyStopsTheServer()
    {
        MainThread.Claim();
        EnvServer server = null;
        var scenes = Enumerable.Range(0, 2).Select(_ => new Scene { OnStep = () => server.Shutdown() }).ToArray();
        var copies = new Queue<Env>(scenes.Select(scene => new MainThreadEnv(scene)));
        server = new EnvServer(copies.Dequeue, 2);
        server.Start();
        string address = server.Address;
        Exception failure = null;
        var client = new Thread(() => failure = Record.Exception(() => NativeClient.Run(address, 2))) { IsBackground = true };
        client.Start();
        // Each copy's reset, then each copy's step.
        for (int round = 0; round < 2; round++)
        {
            Assert.True(SpinWait.SpinUntil(() => MainThread.Waiting == 2, Deadline));
            MainThread.Pump();
        }
        PumpUntil(() => !client.IsAlive);
        MainThread.Stop(server);
        Assert.Equal((1, 2, 2), (scenes.Sum(scene => scene.Steps), scenes.Sum(scene => scene.Resets), scenes.Sum(scene => scene.Closes)));
        // A lost server, not an error of the environment.
        Assert.IsType<IOException>(failure);
    }

    [Fact]
    public void AStepWaitsForAnotherServerOnlyWithATimeout()
    {
        var other = new EnvServer(new Elsewhere());
        other.Start();
        // Ends a wait that was not refused.
        using var rescue = new Timer(_ => other.Shutdown(), null, 5000, Timeout.Infinite);
        Exception refused = null;
        bool? early = null, late = null;
        var scene = new Scene();
        scene.OnStep = () =>
        {
            if (early != null) return;
            refused = Record.Exception(() => other.Wait());
            early = other.Wait(TimeSpan.FromMilliseconds(1));
            other.Shutdown();
            other.Wait(Deadline);
            late = other.Wait();
        };
        var server = Serve(scene);
        var client = Client(server);
        PumpUntil(() => !client.IsAlive);
        MainThread.Stop(server);
        other.Dispose();
        Assert.Contains("timeout", Assert.IsType<InvalidOperationException>(refused).Message);
        Assert.Equal((false, true), (early, late));
    }

    /// <summary>An environment whose calls stay on RLMesh's threads.</summary>
    private sealed class Elsewhere : Env
    {
        public override EnvSpace ObservationSpace => new DiscreteSpace(1);
        public override EnvSpace ActionSpace => new DiscreteSpace(1);
        public override ResetResult Reset(long? seed, IReadOnlyDictionary<string, Value> options) => new(0);
        public override StepResult Step(Value action) => new(0, 0);
    }

    [Fact]
    public void ShutdownAllRunsWhileTheMainThreadPumps()
    {
        var scene = new Scene();
        var server = Serve(scene);
        var client = Client(server);
        Assert.True(MainThread.PumpUntilDone(() => Assert.True(EnvServer.ShutdownAll(Deadline)), Deadline));
        MainThread.Stop(server);
        Assert.Equal((1, false), (scene.Closes, scene.Strayed));
        client.Join(Deadline);
    }

    [Fact]
    public void AFailedCloseIsReportedAndTheServerStillStops()
    {
        var scene = new Scene { OnClose = () => throw new InvalidOperationException("stuck valve") };
        var server = Serve(scene);
        Assert.Contains("stuck valve", Assert.Throws<RLMeshException>(() => MainThread.Stop(server)).Message);
        Assert.Throws<ObjectDisposedException>(server.Start);
        Assert.Equal(1, scene.Closes);
    }

    [Fact]
    public void WorkThatNeverEndsIsGivenUp()
    {
        using var release = new ManualResetEventSlim();
        Assert.False(MainThread.PumpUntilDone(release.Wait, TimeSpan.FromMilliseconds(20)));
        release.Set();
    }

    [Fact]
    public void EveryCallCrossesToTheMainThreadAndItsExceptionBack()
    {
        MainThread.Claim();
        var broken = new NullReferenceException("no body");
        var scene = new Scene { OnStep = () => throw broken };
        var env = new MainThreadEnv(scene);
        Exception caught = null;
        var caller = new Thread(() =>
        {
            env.Reset(null, new Dictionary<string, Value>()); env.Plan(new Value[] { 1 }); env.Render(); env.Close();
            caught = Record.Exception(() => env.Step(1));
        });
        caller.Start();
        PumpUntil(() => !caller.IsAlive);
        Assert.Equal((1, 1, 1, false), (scene.Resets, scene.Plans, scene.Closes, scene.Strayed));
        Assert.Same(broken, caught);
    }
}
