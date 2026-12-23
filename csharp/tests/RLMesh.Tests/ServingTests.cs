using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Net.Sockets;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Loader;
using System.Text;
using AOT;
using RLMesh.Interop;
using Xunit;

[assembly: CollectionBehavior(DisableTestParallelization = true)]
namespace RLMesh.Tests;

public sealed class ServingTests
{
    internal static string Root => Environment.GetEnvironmentVariable("RLMESH_TEST_ROOT") ?? throw new InvalidOperationException("run mise run test:csharp");

    private sealed class Counter(Exception? failure = null) : Env
    {
        private int steps;
        public override EnvSpace ObservationSpace { get; } = new DiscreteSpace(100);
        public override EnvSpace ActionSpace { get; } = new DiscreteSpace(2);
        public override ResetResult Reset(long? seed, IReadOnlyDictionary<string, Value> options) { steps = 0; return new(0); }
        public override StepResult Step(Value action) => failure == null ? new(++steps, 1, steps == 3) : throw failure;
    }

    /// <summary>Overrides every member, and records what the client sends.</summary>
    private sealed class Full : Env
    {
        private int steps;
        internal readonly List<(int Step, float[] First)> Plans = new();
        public override EnvSpace ObservationSpace { get; } = new BoxSpace(-10, 10, [2]);
        public override EnvSpace ActionSpace { get; } = new BoxSpace(-1, 1, [2]);
        public override string? Id => "Full-v0";
        public override string? RenderMode => "rgb_array";
        public override double? TickHz => 20;
        public override int? Chunk => 3;
        public override IReadOnlyDictionary<string, Value>? Metadata { get; } = new Dictionary<string, Value> { ["author"] = "test" };
        public override ResetResult Reset(long? seed, IReadOnlyDictionary<string, Value> options)
        {
            steps = 0;
            return new(new float[2], new() { ["seed"] = seed is { } given ? given : Value.None, ["options"] = options.Count });
        }
        public override StepResult Step(Value action)
        {
            float[] push = action.AsArray<float>();
            return new(new[] { push[0] * 2, push[1] * 2 }, push[0], ++steps == 6);
        }
        public override void Plan(IReadOnlyList<Value> actions) => Plans.Add((steps, actions.Select(action => action.AsArray<float>()[0]).ToArray()));
        public override Value? Render() => steps == 0 ? null : (Value)Tensor.From(new byte[] { 1, 2, 3, 4, 5, (byte)steps }, 1, 2, 3);
    }

    [Fact]
    public void PythonReadsEveryMemberAndRunsAModel()
    {
        var env = new Full();
        using var server = new EnvServer(env);
        server.Start();
        Python(server.Address, "full");
        Assert.Equal(new[] { 0, 3, 0, 3 }, env.Plans.Select(plan => plan.Step));
        Assert.All(env.Plans, plan => Assert.Equal(new[] { 0.5f, 0.25f, 0 }, plan.First));
    }

    [Fact]
    public void AnEnvThatOverridesNothingServesTheDefaults()
    {
        using var server = new EnvServer(new Counter());
        server.Start();
        Python(server.Address, "defaults");
    }

    [Fact]
    public void CopiesShareOneAddress()
    {
        using var server = new EnvServer(() => new Counter(), 8);
        server.Start();
        Python(server.Address, "copies");
    }

    [Fact]
    public void AFailureReachesPythonWithItsClassAndText()
    {
        (Exception error, string scenario, string text)[] failures =
        {
            (new RecoverableEnvironmentException("again"), "recoverable", "again"),
            (new ArgumentException("argument"), "ValueError", "argument"),
            (new InvalidCastException("cast"), "TypeError", "cast"),
            (new InvalidOperationException("refused"), "RuntimeError", "refused"),
            (new IOException("disk"), "OSError", "disk"),
            (new SocketException((int)SocketError.ConnectionRefused), "ConnectionError", new SocketException((int)SocketError.ConnectionRefused).Message),
            (new TimeoutException("late"), "TimeoutError", "late"),
            (new RLMeshException("plain"), "plain", "plain"),
            (new NullReferenceException("no body"), "plain", "NullReferenceException: no body"),
            (new IndexOutOfRangeException("joint 7"), "plain", "IndexOutOfRangeException: joint 7"),
            (new ArgumentOutOfRangeException(null, "joint 7"), "ValueError", "ArgumentOutOfRangeException: joint 7"),
            (new FileNotFoundException("scene"), "OSError", "FileNotFoundException: scene"),
            (new IOException("bad\0\uD800text"), "OSError", "bad��text"),
            (new Unreadable(), "plain", "Unreadable: its message could not be read"),
        };
        foreach (var (error, scenario, text) in failures)
        {
            using var server = new EnvServer(new Counter(error));
            server.Start();
            Python(server.Address, scenario, text);
        }
    }
    private sealed class Unreadable : Exception { public override string Message => throw new InvalidOperationException(); }

    [Fact]
    public unsafe void ALibraryErrorArrivesAsTheDotNetException()
    {
        (RLMeshErrorClass cls, Type type)[] classes =
        {
            (RLMeshErrorClass.RLMESH_ERROR_CLASS_RLMESH_EXCEPTION, typeof(RLMeshException)),
            (RLMeshErrorClass.RLMESH_ERROR_CLASS_PROTOCOL_EXCEPTION, typeof(RLMeshException)),
            (RLMeshErrorClass.RLMESH_ERROR_CLASS_ENVIRONMENT_EXCEPTION, typeof(RLMeshException)),
            (RLMeshErrorClass.RLMESH_ERROR_CLASS_RECOVERABLE_ENVIRONMENT_EXCEPTION, typeof(RecoverableEnvironmentException)),
            (RLMeshErrorClass.RLMESH_ERROR_CLASS_MODEL_EXCEPTION, typeof(RLMeshException)),
            (RLMeshErrorClass.RLMESH_ERROR_CLASS_VALUE_ERROR, typeof(ArgumentException)),
            (RLMeshErrorClass.RLMESH_ERROR_CLASS_ADAPTER_RESOLUTION_ERROR, typeof(ArgumentException)),
            (RLMeshErrorClass.RLMESH_ERROR_CLASS_TYPE_ERROR, typeof(InvalidCastException)),
            (RLMeshErrorClass.RLMESH_ERROR_CLASS_RUNTIME_ERROR, typeof(InvalidOperationException)),
            (RLMeshErrorClass.RLMESH_ERROR_CLASS_OS_ERROR, typeof(IOException)),
            (RLMeshErrorClass.RLMESH_ERROR_CLASS_CONNECTION_ERROR, typeof(IOException)),
            (RLMeshErrorClass.RLMESH_ERROR_CLASS_TIMEOUT_ERROR, typeof(TimeoutException)),
            (RLMeshErrorClass.RLMESH_ERROR_CLASS_KEYBOARD_INTERRUPT, typeof(OperationCanceledException)),
        };
        Assert.Equal(Enum.GetValues<RLMeshErrorClass>().Length - 1, classes.Length);
        foreach (var (cls, type) in classes)
        {
            fixed (byte* text = Utf8.Encode("why")) Native.rlmesh_callback_set_error_class(cls, (sbyte*)text);
            var error = Assert.ThrowsAny<Exception>(() => Status.Check(Native.rlmesh_last_error_status()));
            Assert.Equal(type, error.GetType());
            if (cls == RLMeshErrorClass.RLMESH_ERROR_CLASS_ENVIRONMENT_EXCEPTION) Assert.Equal("INTERNAL", ((RLMeshException)error).Code);
        }
    }

    [Fact]
    public void OptionsReachTheServer()
    {
        using var release = new System.Threading.ManualResetEventSlim();
        var stuck = new EnvServer(new Stuck(release), options: new() { CloseTimeout = TimeSpan.FromMilliseconds(50) });
        try { Assert.Contains("close timed out after 50ms", Assert.Throws<RLMeshException>(stuck.Shutdown).Message); }
        finally { release.Set(); stuck.Dispose(); }
        Assert.Throws<ArgumentException>(() => new EnvServer(new Counter(), options: new() { CloseTimeout = TimeSpan.Zero }));
        Assert.Throws<ArgumentException>(() => new EnvServer(new Counter(), options: new() { Protection = (Protection)9 }));
        Assert.Throws<ArgumentException>(() => new EnvServer(new Counter(), options: new() { Suites = [] }));
        Assert.Contains("no-such-suite", Assert.Throws<ArgumentException>(() => new EnvServer(new Counter(), options: new() { Suites = ["classical", "no-such-suite"] })).Message);
        foreach (var protection in Enum.GetValues<Protection>())
        {
            using var server = new EnvServer(new Counter(), options: new() { Protection = protection, Suites = ["classical"], PostQuantumIntegrity = true });
            server.Start();
            Python(server.Address, "protected", protection.ToString().ToLowerInvariant());
        }
    }
    private sealed class Stuck(System.Threading.ManualResetEventSlim release) : Env
    {
        public override EnvSpace ObservationSpace { get; } = new DiscreteSpace(1);
        public override EnvSpace ActionSpace { get; } = new DiscreteSpace(1);
        public override ResetResult Reset(long? seed, IReadOnlyDictionary<string, Value> options) => new(0);
        public override StepResult Step(Value action) => new(0, 0);
        public override void Close() => release.Wait();
    }

    [Fact]
    public void AStepThatStopsItsServerIsTheLastAndTheEnvironmentCanBeServedAgain()
    {
        var env = new Stopping();
        for (int served = 1; served <= 2; served++)
        {
            using var server = new EnvServer(env);
            env.Server = server;
            server.Start();
            Assert.ThrowsAny<Exception>(() => NativeClient.Run(server.Address));
            Assert.True(server.Wait());
            Assert.Equal(served, env.Steps);
        }
    }
    private sealed class Stopping : Env
    {
        internal EnvServer? Server;
        internal int Steps;
        public override EnvSpace ObservationSpace { get; } = new DiscreteSpace(1);
        public override EnvSpace ActionSpace { get; } = new DiscreteSpace(1);
        public override ResetResult Reset(long? seed, IReadOnlyDictionary<string, Value> options) => new(0);
        public override StepResult Step(Value action) { Steps++; Server!.Shutdown(); return new(0, 0); }
    }

    [Fact]
    public void ABadCallIsRefusedAndTheKeyStaysOutOfToString()
    {
        using var server = new EnvServer(new Counter(), ":0");
        Assert.EndsWith("/env", server.Address);
        string key = server.Address[(server.Address.IndexOf('#') + 1)..server.Address.LastIndexOf('/')];
        Assert.DoesNotContain(key, server.ToString());
        Assert.Throws<ArgumentNullException>(() => new EnvServer(null!));
        Assert.Throws<ArgumentException>(() => new EnvServer(new Counter(), ":0/env\0"));
        Assert.Throws<ArgumentOutOfRangeException>(() => new EnvServer(() => new Counter(), 0));
        var same = new Counter();
        Assert.Throws<ArgumentException>(() => new EnvServer(() => same, 2));
        Assert.Throws<ArgumentException>(() => server.Wait(TimeSpan.FromSeconds(-1)));
    }

    [Fact]
    public void ACollectibleContextUnloadsAfterShutdownAll()
    {
        var context = ServeInsideAContext();
        Assert.True(System.Threading.SpinWait.SpinUntil(() => { GC.Collect(); GC.WaitForPendingFinalizers(); return !context.IsAlive; }, TimeSpan.FromSeconds(30)), "something still refers to the unloaded assembly");
    }
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static WeakReference ServeInsideAContext()
    {
        var context = new Isolated();
        context.LoadFromAssemblyPath(typeof(ServingTests).Assembly.Location).GetType(typeof(ServingTests).FullName!)!.GetMethod(nameof(ServeAndStop), BindingFlags.Static | BindingFlags.NonPublic)!.Invoke(null, null);
        context.Unload();
        return new(context);
    }
    private static void ServeAndStop()
    {
        var server = new EnvServer(new Counter());
        server.Start();
        NativeClient.Run(server.Address);
        if (!EnvServer.ShutdownAll(TimeSpan.FromSeconds(20))) throw new Exception("a server did not stop");
    }
    private sealed class Isolated() : AssemblyLoadContext(isCollectible: true)
    {
        protected override Assembly? Load(AssemblyName name) => name.Name == "RLMesh" ? LoadFromAssemblyPath(typeof(Env).Assembly.Location) : null;
    }

    [Fact]
    public void EveryStructHasTheHeadersLayout()
    {
        var source = new StringBuilder("#include \"rlmesh.h\"\n#include <stddef.h>\n");
        int structs = 0;
        foreach (var type in typeof(Native).Assembly.GetTypes().Where(t => t.Namespace == "RLMesh.Interop" && t.IsValueType && !t.IsEnum && !t.IsNested))
        {
            var fields = type.GetFields(BindingFlags.Instance | BindingFlags.Public);
            if (fields.Length == 0) continue;
            structs++;
            string name = type.Name == "DLManagedTensorVersioned" ? "struct DLManagedTensorVersioned" : type.Name;
            source.AppendLine($"_Static_assert(sizeof({name}) == {Marshal.SizeOf(type)}, \"{name}\");");
            foreach (var field in fields)
            {
                source.AppendLine($"_Static_assert(offsetof({name}, {field.Name}) == {Marshal.OffsetOf(type, field.Name)}, \"{name}.{field.Name}\");");
                int size = field.FieldType.IsPointer ? 8 : field.FieldType.IsEnum ? 4 : Marshal.SizeOf(field.FieldType);
                source.AppendLine($"_Static_assert(sizeof((({name}*)0)->{field.Name}) == {size}, \"{name}.{field.Name} size\");");
            }
        }
        source.AppendLine($"_Static_assert(RLMESH_ABI_VERSION == {Native.AbiVersion}, \"ABI\");");
        Assert.True(structs > 40, $"only {structs} structs");
        string file = Path.Combine(Root, "target/csharp-layout.c");
        File.WriteAllText(file, source.ToString());
        foreach (string triple in new[] { "x86_64-linux-gnu", "x86_64-windows-msvc", "x86_64-macos", "aarch64-macos" })
            Run("zig", "cc", "-target", triple, "-std=c11", "-ffreestanding", "-c", "-I", "crates/rlmesh-capi/include", file, "-o", file + "." + triple + ".o");
    }

    [Fact]
    public void EveryCallbackIsMarkedForIl2Cpp()
    {
        var callbacks = typeof(Callbacks).GetNestedTypes(BindingFlags.NonPublic).Where(type => type.IsDefined(typeof(UnmanagedFunctionPointerAttribute)));
        foreach (var type in callbacks)
            Assert.Equal(type, typeof(Callbacks).GetMethod(type.Name[..^2], BindingFlags.Static | BindingFlags.NonPublic)!.CustomAttributes.Single(a => a.AttributeType == typeof(MonoPInvokeCallbackAttribute)).ConstructorArguments[0].Value);
    }

    internal static void Python(string address, string scenario, string expected = "") =>
        Run("uv", "run", "--no-sync", "python", Path.Combine(Root, "csharp/tests/python_client.py"), address, scenario, expected);
    private static void Run(string command, params string[] args)
    {
        using var process = Process.Start(new ProcessStartInfo(command, args) { WorkingDirectory = Root, RedirectStandardOutput = true, RedirectStandardError = true })!;
        var output = process.StandardOutput.ReadToEndAsync(); var error = process.StandardError.ReadToEndAsync();
        if (!process.WaitForExit(120000)) { process.Kill(true); Assert.Fail(command + " timed out"); }
        Assert.True(process.ExitCode == 0, output.Result + error.Result);
    }
}
