using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Runtime.ExceptionServices;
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
    private static readonly TimeSpan Longest = TimeSpan.FromHours(1);
    private readonly List<Env> authored;
    private readonly List<(IntPtr Native, GCHandle Root)> envs = new();
    private readonly ManualResetEventSlim down = new();
    private bool ready, asked;
    private Exception? failure;

    internal string Address { get; } = "";

    internal ServerHandle(List<Env> authored, string? address, EnvServerOptions options) : base(IntPtr.Zero, ownsHandle: true)
    {
        // Live roots this handle until it is freed, so only EnvServer needs a finalizer.
        GC.SuppressFinalize(this);
        this.authored = authored;
        lock (Live)
        {
            if (authored.Any(env => HasServer(env))) { CloseAll(authored); throw new ArgumentException("another server already serves this environment"); }
            foreach (var env in authored) env.Stopping = null;
            if (Live.Count == 0) AppDomain.CurrentDomain.ProcessExit += OnProcessExit;
            Live.Add(this);
        }
        try
        {
            foreach (var env in authored) envs.Add(Wrap(env));
            SetHandle((IntPtr)Bind(address, options));
        }
        catch { CloseAll(authored, this); Free(); throw; }
        Address = Utf8.Take(bytes => Native.rlmesh_env_server_address((RLMeshEnvServer*)handle, bytes));
        lock (Live) { ready = true; Monitor.PulseAll(Live); }
    }

    public override bool IsInvalid => handle == IntPtr.Zero;

    private static bool HasServer(Env env, ServerHandle? but = null) => Live.Any(server => server != but && server.authored.Any(served => ReferenceEquals(served, env)));

    /// <summary>Closes environments that got no server. One that another server owns is left to it.</summary>
    internal static void CloseAll(List<Env> authored, ServerHandle? owner = null)
    {
        foreach (var env in authored)
        {
            lock (Live) if (HasServer(env, owner)) continue;
            try { env.Close(); } catch { /* The failure that got here is the one to report. */ }
        }
    }

    internal static (IntPtr Native, GCHandle Root) Wrap(Env env)
    {
        var metadata = new Dictionary<string, Value>();
        if (env.Metadata is { } declared) foreach (var pair in declared) metadata[pair.Key] = pair.Value;
        if (env.TickHz is { } rate) metadata["rlmesh.env.v1.tick_hz"] = rate;
        if (env.Chunk is { } chunk) metadata["rlmesh.env.v1.chunk"] = chunk;
        Value metadataValue = metadata;
        var observation = env.ObservationSpace ?? throw new InvalidOperationException("ObservationSpace is null");
        var action = env.ActionSpace ?? throw new InvalidOperationException("ActionSpace is null");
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
            if (env.Tags is { } tags) Tag(output, tags);
        }
        catch { if (output != null) Native.rlmesh_env_free(output); root.Free(); throw; }
        GC.KeepAlive(observation); GC.KeepAlive(action); GC.KeepAlive(metadataValue);
        return ((IntPtr)output, root);
    }

    private static void Tag(RLMeshEnv* env, Adapters.EnvTags tags)
    {
        using var pins = new Pins();
        var written = tags.Write(pins);
        RLMeshEnvTags* native;
        Status.Check(Native.rlmesh_env_tags_new(&written, &native));
        try { Status.Check(Native.rlmesh_adapters_tag(env, native, null)); }
        finally { Native.rlmesh_env_tags_free(native); }
    }

    private RLMeshEnvServer* Bind(string? address, EnvServerOptions options)
    {
        using var pins = new Pins();
        var serve = new RLMeshServeOptions
        {
            struct_size = (UIntPtr)sizeof(RLMeshServeOptions), suites = pins.Texts(options.Suites), suites_len = pins.Length(options.Suites),
            has_close_timeout_seconds = (byte)(options.CloseTimeout.HasValue ? 1 : 0), close_timeout_seconds = (options.CloseTimeout == Timeout.InfiniteTimeSpan ? TimeSpan.FromDays(3650) : options.CloseTimeout.GetValueOrDefault()).TotalSeconds,
            protection = (RLMeshProtection)options.Protection.GetValueOrDefault(),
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
    /// <summary>Has another thread shut down, once, and keep a failure for <see cref="Report"/>.</summary>
    internal void Ask()
    {
        lock (down)
        {
            if (asked) return;
            asked = true;
            bool held = false;
            DangerousAddRef(ref held);
        }
        foreach (var env in authored) env.Stopping = this;
        // The other lanes start no step while the thread below starts.
        if (Callbacks.CalledHere && Serves(Callbacks.Running)) PassOn();
        Go(() =>
        {
            try { Status.Check(Native.rlmesh_env_server_shutdown((RLMeshEnvServer*)handle)); }
            catch (Exception error) { failure = error; }
            finally { down.Set(); DangerousRelease(); }
        });
    }
    /// <summary>Tells the native server to stop, from an environment's own call: there it returns at once.</summary>
    internal void PassOn() => Native.rlmesh_env_server_shutdown((RLMeshEnvServer*)handle);
    internal static Action<ThreadStart> Go = work => new Thread(work) { IsBackground = true, Name = "RLMesh stop" }.Start();
    private bool Serves(Env? env) => authored.Exists(served => ReferenceEquals(served, env));
    private void Report()
    {
        if (Interlocked.Exchange(ref failure, null) is { } error) ExceptionDispatchInfo.Capture(error).Throw();
    }

    internal void Shutdown()
    {
        if (IsClosed) throw new ObjectDisposedException(nameof(EnvServer));
        Ask();
        // The shutdown waits for the calls in progress, and this may be one.
        if (Callbacks.Inside) return;
        down.Wait();
        Report();
    }

    internal bool Wait(TimeSpan? timeout)
    {
        if (timeout == Timeout.InfiniteTimeSpan) timeout = null;
        // A server stops only after its environments' calls, and this may be one.
        bool own = Serves(Callbacks.Running);
        if (own) timeout = TimeSpan.Zero;
        else if (timeout == null && Callbacks.Lent != null)
            return Wait(TimeSpan.Zero) ? true : throw new InvalidOperationException("this would stop the main thread, and every environment on it, until the other server has stopped. Give Wait a timeout, or call Wait(TimeSpan.Zero) once a frame");
        bool stopped = false;
        try
        {
            Use(server =>
            {
                double seconds = timeout.GetValueOrDefault().TotalSeconds;
                bool result = false;
                Status.Check(Native.rlmesh_env_server_wait((RLMeshEnvServer*)server, timeout.HasValue ? &seconds : null, &result));
                stopped = result;
            });
        }
        catch (ObjectDisposedException) { stopped = down.Wait(timeout is { } limit && limit < Longest ? limit : Longest); }
        if (!stopped || own) return stopped;
        // A shutdown that someone asked for has returned from the library, and is about to say how it went.
        if (asked) down.Wait();
        Report();
        return true;
    }

    /// <summary>Stops, and returns once the server is freed, unless this thread runs a call the server waits for.</summary>
    internal void Stop()
    {
        StopLater();
        if (Callbacks.Inside) return;
        lock (Live) while (Live.Contains(this)) Monitor.Wait(Live);
    }
    internal void StopLater() { Ask(); Dispose(); }

    protected override bool ReleaseHandle()
    {
        // The free waits for every callback, however long it takes, and any thread can be the one that lets go last.
        Go(Free);
        return true;
    }
    private void Free()
    {
        if (!IsInvalid) Native.rlmesh_env_server_free((RLMeshEnvServer*)handle);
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
                bool endless = timeout == Timeout.InfiniteTimeSpan;
                var left = timeout - clock.Elapsed;
                if (!endless && left <= TimeSpan.Zero) return false;
                Monitor.Wait(Live, endless || left > Longest ? Longest : left);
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
