using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading;

namespace RLMesh.Interop;

/// <summary>
/// The native server and its environments. SafeHandle counts the calls in progress, so the native free waits for them. The free joins
/// every callback, so an environment's root is released only when no native thread can reach it.
/// </summary>
internal sealed unsafe class ServerHandle : SafeHandle
{
    private static readonly HashSet<ServerHandle> Live = new();
    private readonly List<(IntPtr Native, GCHandle Root)> envs = new();
    private bool ready;
    private int stopping;

    internal string Address { get; } = "";

    internal ServerHandle(List<Env> authored, string? address, EnvServerOptions options) : base(IntPtr.Zero, ownsHandle: true)
    {
        // Live roots this handle until it is freed, so only EnvServer needs a finalizer.
        GC.SuppressFinalize(this);
        try
        {
            lock (Live)
            {
                if (Live.Count == 0) AppDomain.CurrentDomain.ProcessExit += OnProcessExit;
                Live.Add(this);
            }
            foreach (var env in authored) envs.Add(Wrap(env));
            SetHandle((IntPtr)Bind(address, options));
        }
        catch { Free(); CloseAll(authored); throw; }
        Address = Utf8.Take(bytes => Native.rlmesh_env_server_address((RLMeshEnvServer*)handle, bytes));
        lock (Live) { ready = true; Monitor.PulseAll(Live); }
    }

    public override bool IsInvalid => handle == IntPtr.Zero;

    internal static void CloseAll(List<Env> authored)
    {
        foreach (var env in authored) { try { env.Close(); } catch { /* The failure that got here is the one to report. */ } }
    }

    internal static (IntPtr Native, GCHandle Root) Wrap(Env env)
    {
        var metadata = new Dictionary<string, Value>();
        if (env.Metadata is { } declared) foreach (var pair in declared) metadata[pair.Key] = pair.Value;
        if (env.TickHz is { } rate) metadata["rlmesh.env.v1.tick_hz"] = rate;
        if (env.Chunk is { } chunk) metadata["rlmesh.env.v1.chunk"] = chunk;
        Value metadataValue = metadata;
        EnvSpace observation = env.ObservationSpace, action = env.ActionSpace;
        var table = Callbacks.Table;
        RLMeshEnv* output = null;
        var root = GCHandle.Alloc(env);
        try
        {
            fixed (byte* id = Utf8.Encode(env.Id), mode = Utf8.Encode(env.RenderMode))
            {
                var attributes = new RLMeshEnvAttributes
                {
                    struct_size = (UIntPtr)sizeof(RLMeshEnvAttributes), observation_space = observation.Pointer, action_space = action.Pointer,
                    metadata = metadataValue.Pointer, id = (sbyte*)id, render_mode = (sbyte*)mode,
                };
                Status.Check(Native.rlmesh_env_new(&table, (void*)GCHandle.ToIntPtr(root), &attributes, &output));
            }
        }
        catch { root.Free(); throw; }
        GC.KeepAlive(observation); GC.KeepAlive(action); GC.KeepAlive(metadataValue);
        return ((IntPtr)output, root);
    }

    private RLMeshEnvServer* Bind(string? address, EnvServerOptions options)
    {
        using var pins = new Pins();
        var suites = options.Suites?.Select(suite => pins.Add(Utf8.Encode(suite)!)).Append(IntPtr.Zero).ToArray();
        var serve = new RLMeshServeOptions
        {
            struct_size = (UIntPtr)sizeof(RLMeshServeOptions), suites = suites == null ? null : (sbyte**)pins.Add(suites), suites_len = (UIntPtr)(options.Suites?.Count ?? 0),
            has_close_timeout_seconds = (byte)(options.CloseTimeout.HasValue ? 1 : 0), close_timeout_seconds = options.CloseTimeout?.TotalSeconds ?? 0,
            has_protection = (byte)(options.Protection.HasValue ? 1 : 0), protection = (RLMeshProtection)options.Protection.GetValueOrDefault(),
            post_quantum_integrity = (byte)(options.PostQuantumIntegrity ? 1 : 0),
        };
        RLMeshEnvServer* output = null;
        fixed (byte* text = Utf8.Encode(address))
        fixed (IntPtr* pointers = envs.Select(env => env.Native).ToArray())
        {
            var init = new RLMeshEnvServerOptions
            {
                struct_size = (UIntPtr)sizeof(RLMeshEnvServerOptions), address = (sbyte*)text, options = &serve, close_env_on_shutdown = 1,
            };
            Status.Check(Native.rlmesh_env_server_new((RLMeshEnv**)pointers, (UIntPtr)envs.Count, &init, &output));
        }
        return output;
    }

    // Holds the native server for one call. It throws ObjectDisposedException once the handle is disposed.
    private void Use(Action<IntPtr> call)
    {
        bool held = false;
        try { DangerousAddRef(ref held); call(handle); }
        finally { if (held) DangerousRelease(); }
    }

    internal void Start() => Use(server => Status.Check(Native.rlmesh_env_server_start((RLMeshEnvServer*)server)));
    internal void Shutdown() => Use(server => Status.Check(Native.rlmesh_env_server_shutdown((RLMeshEnvServer*)server)));
    internal bool Wait(TimeSpan? timeout)
    {
        bool stopped = false;
        Use(server =>
        {
            double seconds = timeout.GetValueOrDefault().TotalSeconds;
            bool result = false;
            Status.Check(Native.rlmesh_env_server_wait((RLMeshEnvServer*)server, timeout.HasValue ? &seconds : null, &result));
            stopped = result;
        });
        return stopped;
    }

    /// <summary>Stops, and returns once the server is freed. A failed close is reported by Shutdown and Wait, not here.</summary>
    internal void Stop()
    {
        try { Shutdown(); } catch (Exception error) when (error is not OutOfMemoryException) { }
        Dispose();
        lock (Live) while (Live.Contains(this)) Monitor.Wait(Live);
    }

    /// <summary>Stops on a thread of its own, for a caller that the stop would wait for.</summary>
    internal void StopLater()
    {
        if (Interlocked.Exchange(ref stopping, 1) == 0) Run(Stop);
    }
    private static void Run(ThreadStart work) => new Thread(work) { IsBackground = true, Name = "RLMesh stop" }.Start();

    protected override bool ReleaseHandle()
    {
        // The free joins every callback, so a callback that made the last call must not run it.
        if (Callbacks.Inside) Run(Free); else Free();
        return true;
    }
    private void Free()
    {
        Native.rlmesh_env_server_free((RLMeshEnvServer*)handle);
        foreach (var (env, root) in envs) { Native.rlmesh_env_free((RLMeshEnv*)env); root.Free(); }
        envs.Clear();
        lock (Live)
        {
            if (!Live.Remove(this)) return;
            if (Live.Count == 0) AppDomain.CurrentDomain.ProcessExit -= OnProcessExit;
            Monitor.PulseAll(Live);
        }
    }

    internal static bool StopAll(TimeSpan timeout)
    {
        if (Callbacks.Inside) return false;
        var clock = Stopwatch.StartNew();
        lock (Live)
        {
            while (Live.Count != 0)
            {
                foreach (var server in Live) if (server.ready) server.StopLater();
                var left = timeout - clock.Elapsed;
                if (left <= TimeSpan.Zero || !Monitor.Wait(Live, left)) return Live.Count == 0;
            }
            return true;
        }
    }
    private static void OnProcessExit(object? sender, EventArgs args) => StopAll(TimeSpan.FromSeconds(5));

    public override string ToString()
    {
        string text = "";
        Use(server => text = Utf8.Take(bytes => Native.rlmesh_env_server_repr((RLMeshEnvServer*)server, bytes)));
        return text;
    }
}
