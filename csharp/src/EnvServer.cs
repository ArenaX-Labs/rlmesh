using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using RLMesh.Internal;
using RLMesh.Interop;

namespace RLMesh;

/// <summary>Experimental. How a server stops.</summary>
public sealed class ServeOptions
{
    /// <summary>The longest the server waits for the environment to close. Null is 5 seconds.</summary>
    public TimeSpan? CloseTimeout { get; set; }
}

/// <summary>Experimental. Options for serving environments.</summary>
public sealed class EnvServerOptions
{
    /// <summary>The session participant address to serve at (":0/env", "host:port/session/name"); null is ":0/env", a session of its own on an OS-assigned local port.</summary>
    public string? Address { get; set; }
    public ServeOptions? Options { get; set; }
    /// <summary>Tags to publish in the environment's metadata, so a model with a spec can adapt to it. They are checked against the environment's spaces.</summary>
    public Adapters.EnvTags? Tags { get; set; }
    public bool CloseEnvOnShutdown { get; set; } = true;
    public Ext.EnvServerOptions? Ext { get; set; }
}

/// <summary>Experimental. Binds at construction and serves on native library threads.</summary>
public sealed unsafe partial class EnvServer : IDisposable
{
    internal readonly NativeHandle Record;
    private readonly OwnerToken owner;
    public EnvServer(Env env, EnvServerOptions? options = null)
    {
        if (env == null) throw new ArgumentNullException(nameof(env));
        using var operation = Admission.Enter("EnvServer constructor");
        (Record, owner) = Create(new List<Lane> { new(env, false) }, options);
    }
    public EnvServer(IEnv env, EnvServerOptions? options = null) : this(new[] { env }, options) { }
    /// <summary>Serves several environments as the lanes of one address. Each lane is stepped on its own thread, so a slow one never holds the others.</summary>
    public EnvServer(IReadOnlyList<IEnv> lanes, EnvServerOptions? options = null)
    {
        if (lanes == null) throw new ArgumentNullException(nameof(lanes));
        using var operation = Admission.Enter("EnvServer constructor");
        (Record, owner) = Create(Wrap(lanes), options);
    }
    private sealed class Lane
    {
        internal readonly Env Env;
        private readonly bool owned;
        internal HandleLease Borrow;
        internal Lane(Env env, bool owned) { Env = env; this.owned = owned; }
        internal void Release()
        {
            Borrow.Dispose();
            Borrow = default;
            if (owned) Env.Dispose();
        }
    }
    private static List<Lane> Wrap(IReadOnlyList<IEnv> envs)
    {
        var lanes = new List<Lane>(envs.Count);
        try
        {
            foreach (var env in envs)
            {
                var wrapper = Env.ForServer(env, out bool owned);
                lanes.Add(new Lane(wrapper, owned));
            }
            return lanes;
        }
        catch { foreach (var lane in lanes) lane.Release(); throw; }
    }
    private static (NativeHandle, OwnerToken) Create(List<Lane> lanes, EnvServerOptions? options)
    {
        NativeHandle? record = null;
        try
        {
            record = NativeGate.Call(() =>
            {
                byte[] address = Utf8.Encode(options?.Address ?? ":0/env", true);
                byte[] host = Utf8.Encode(options?.Ext?.HostRuntimeJson ?? HostRuntime(), true);
                var envs = new IntPtr[lanes.Count];
                for (int i = 0; i < envs.Length; i++)
                {
                    lanes[i].Borrow = lanes[i].Env.Record.Acquire(lanes[i].Env);
                    envs[i] = lanes[i].Borrow.Pointer;
                }
                var serve = Initializers.ServeOptions();
                if (options?.Options?.CloseTimeout is { } closeTimeout)
                {
                    serve.has_close_timeout_seconds = 1;
                    serve.close_timeout_seconds = closeTimeout.TotalSeconds;
                }
                using var tags = options?.Tags is { } declared ? declared.Handle.Acquire(declared) : default;
                RLMeshEnvServer* output = null;
                fixed (byte* addressData = address)
                fixed (byte* hostData = host)
                fixed (IntPtr* envData = envs)
                {
                    var ext = Initializers.ExtEnvServerOptions((sbyte*)hostData);
                    var init = Initializers.EnvServerOptions();
                    init.address = (sbyte*)addressData;
                    init.options = &serve;
                    if (options?.Tags != null) init.tags = tags.Tags;
                    init.close_env_on_shutdown = (options?.CloseEnvOnShutdown ?? true) ? (byte)1 : (byte)0;
                    init.ext = &ext;
                    Status.Check(Native.rlmesh_env_server_new((RLMeshEnv**)envData, (UIntPtr)envs.Length, &init, &output));
                }
                var created = new NativeHandle((IntPtr)output, HandleKind.EnvServer, () =>
                {
                    foreach (var lane in lanes)
                    {
                        System.Threading.Interlocked.CompareExchange(ref lane.Env.Record.HostedBy, null, record);
                        lane.Release();
                    }
                });
                foreach (var lane in lanes) System.Threading.Volatile.Write(ref lane.Env.Record.HostedBy, created);
                return created;
            });
            return (record, new OwnerToken(record, 0));
        }
        catch
        {
            // Once the record owns the lanes, release the server first; this also covers OwnerToken allocation failure.
            if (record != null) record.CloseOwner(0, true);
            else foreach (var lane in lanes) lane.Release();
            throw;
        }
    }
    internal static string HostRuntime()
    {
        // FrameworkDescription is available on both targets and distinguishes Mono without reflection.
        string runtime = RuntimeInformation.FrameworkDescription.StartsWith("Mono", StringComparison.OrdinalIgnoreCase) ? "mono" : "dotnet";
        return "{\"language\":\"csharp\",\"framework_versions\":{\"" + runtime + "\":\"" + System.Environment.Version + "\"}}";
    }
    public string Address => NativeGate.Call(() =>
    {
        using var call = Record.Acquire(this);
        RLMeshBytes bytes = default; Status.Check(Native.rlmesh_env_server_address(call.Server, &bytes));
        return Utf8.OwnedText(bytes);
    });
    public override string ToString() => NativeGate.Call(() =>
    {
        using var call = Record.Acquire(this);
        RLMeshBytes bytes = default; Status.Check(Native.rlmesh_env_server_repr(call.Server, &bytes));
        return Utf8.OwnedText(bytes);
    });
    public void Start() => NativeGate.Call(() => { using var call = Record.Acquire(this); Status.Check(Native.rlmesh_env_server_start(call.Server)); });
    public bool Wait(TimeSpan? timeout = null) => NativeGate.Call(() =>
    {
        if (timeout < TimeSpan.Zero) throw new ValueError("timeout must be nonnegative");
        using var call = Record.Acquire(this);
        double seconds = timeout?.TotalSeconds ?? 0;
        bool stopped = false;
        Status.Check(Native.rlmesh_env_server_wait(call.Server, timeout.HasValue ? &seconds : null, &stopped));
        return stopped;
    });
    /// <summary>Drains the server and closes its environments. Inside one of its own callbacks it returns at once, and the drain follows the callback.</summary>
    public void Shutdown() => NativeGate.Call(() =>
    {
        var call = Record.Acquire(this);
        // An integration may run the callback on another thread, where the library cannot tell it is inside one.
        if (CallbackContext.Depth > 0 && ReferenceEquals(CallbackContext.HostedBy, Record)) { CleanupWorkers.Enqueue(LateShutdown(call)); return; }
        try { Status.Check(Native.rlmesh_env_server_shutdown(call.Server)); }
        finally { call.Dispose(); }
    });
    private static CleanupRecord LateShutdown(HandleLease call) => new(() =>
    {
        try { Status.Check(Native.rlmesh_env_server_shutdown(call.Server)); }
        catch (Exception e) { NativeHandle.CleanupFailures.Enqueue(e); }
        finally { call.Dispose(); }
    });
    public void Dispose()
    {
        HandleLease call = default;
        bool acquired = false, deferred = false;
        try
        {
            // A blocking Wait holds a counted reference, so protect the shutdown signal with its own lease.
            call = Record.Acquire(this); acquired = true;
            if (CallbackContext.Depth > 0 || CallbackContext.LibraryThread)
            {
                var cleanup = LateShutdown(call);
                owner.CloseExplicit();
                CleanupWorkers.Enqueue(cleanup);
                deferred = true;
            }
            else Status.Check(Native.rlmesh_env_server_shutdown(call.Server));
        }
        catch (ObjectDisposedException) { }
        catch (Exception e) { NativeHandle.CleanupFailures.Enqueue(e); }
        finally
        {
            if (acquired && !deferred) call.Dispose();
            owner.CloseExplicit();
            GC.KeepAlive(this);
        }
    }
    internal bool WaitFreed(TimeSpan timeout) => Record.WaitFreed(timeout);
}
