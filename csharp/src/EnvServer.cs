using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using RLMesh.Interop;

namespace RLMesh;

/// <summary>How a server protects its clients' requests and its answers.</summary>
public enum Protection
{
    /// <summary>Nobody can alter or forge them.</summary>
    Integrity = 1,
    /// <summary>Nobody on the network can read them either.</summary>
    Encrypted = 2,
}

/// <summary>Optional settings of an <see cref="EnvServer"/>.</summary>
public sealed record EnvServerOptions
{
    /// <summary>The longest the server waits for the environment to close. Null is 5 seconds.</summary>
    public TimeSpan? CloseTimeout { get; init; }

    /// <summary>Null follows RLMESH_PAIR_PROTECTION, else integrity on a loopback address and encryption on any other.</summary>
    public Protection? Protection { get; init; }

    /// <summary>The crypto suites a client may connect with. Null follows RLMESH_PAIR_SUITES, else "classical" only.</summary>
    public IReadOnlyList<string>? Suites { get; init; }

    /// <summary>
    /// Serves even when every allowed suite has a post-quantum key exchange but the traffic has integrity only, which such an
    /// exchange does not protect. False follows RLMESH_PAIR_ALLOW_PQ_INTEGRITY.
    /// </summary>
    public bool PostQuantumIntegrity { get; init; }
}

/// <summary>Serves an environment to one client at a time, on threads of its own.</summary>
/// <remarks>The server owns the environment it is given and closes it exactly once, also when the constructor or a start fails.</remarks>
public sealed class EnvServer : IDisposable
{
    private readonly ServerHandle handle;

    /// <summary>Binds the address. Nothing is served until <see cref="Serve"/> or <see cref="Start"/>.</summary>
    /// <param name="env">The environment. The server owns it from here on.</param>
    /// <param name="address">
    /// Where to listen. ":5555" is this machine only, and null is a free port on it. "0.0.0.0:5555" lets other machines in and needs
    /// a host identity in the environment variable RLMESH_HOST_IDENTITY.
    /// </param>
    /// <param name="options">Optional settings.</param>
    /// <exception cref="System.IO.IOException">The address is in use, or needs a host identity.</exception>
    public EnvServer(Env env, string? address = null, EnvServerOptions? options = null)
        : this(new List<Env> { env ?? throw new ArgumentNullException(nameof(env)) }, address, options) { }

    /// <summary>Serves several copies of an environment at one address, each stepped on its own thread.</summary>
    /// <param name="make">Makes one copy. It must return a new environment each time, with the same spaces and metadata.</param>
    /// <param name="numEnvs">How many copies to serve.</param>
    /// <param name="address">
    /// Where to listen. ":5555" is this machine only, and null is a free port on it. "0.0.0.0:5555" lets other machines in and needs
    /// a host identity in the environment variable RLMESH_HOST_IDENTITY.
    /// </param>
    /// <param name="options">Optional settings.</param>
    /// <exception cref="System.IO.IOException">The address is in use, or needs a host identity.</exception>
    public EnvServer(Func<Env> make, int numEnvs, string? address = null, EnvServerOptions? options = null)
        : this(Make(make, numEnvs), address, options) { }

    private EnvServer(List<Env> envs, string? address, EnvServerOptions? options)
    {
        handle = new ServerHandle(envs, address, options ?? new());
        Address = handle.Address;
    }

    /// <summary>Stops a server nobody disposed.</summary>
    ~EnvServer() => handle?.StopLater();

    private static List<Env> Make(Func<Env> make, int numEnvs)
    {
        if (make == null) throw new ArgumentNullException(nameof(make));
        if (numEnvs < 1) throw new ArgumentOutOfRangeException(nameof(numEnvs), "a server needs at least one environment");
        var envs = new List<Env>(numEnvs);
        try
        {
            while (envs.Count < numEnvs)
            {
                var env = make() ?? throw new ArgumentException("it returned no environment", nameof(make));
                if (envs.Any(other => ReferenceEquals(other, env))) throw new ArgumentException("it returned the same environment twice", nameof(make));
                envs.Add(env);
            }
            return envs;
        }
        catch { ServerHandle.CloseAll(envs); throw; }
    }

    /// <summary>The address a client opens. It holds the key that lets a client in, so share it as you would a password.</summary>
    public string Address { get; }

    /// <summary>Serves until the server stops. Ctrl-C and a termination signal stop it.</summary>
    /// <exception cref="RLMeshException">Serving failed.</exception>
    public void Serve()
    {
        bool asked = false;
        ConsoleCancelEventHandler onCancel = (_, key) =>
        {
            // The first Ctrl-C stops the server, and a second ends the process.
            key.Cancel = !asked;
            asked = true;
            handle.Ask();
        };
        Console.CancelKeyPress += onCancel;
#if NET
        // Older runtimes turn SIGTERM into a process exit, which stops every server.
        using var term = PosixSignalRegistration.Create(PosixSignal.SIGTERM, signal => { signal.Cancel = true; handle.Ask(); });
#endif
        try { Start(); Wait(); }
        finally { Console.CancelKeyPress -= onCancel; }
    }

    /// <summary>
    /// Starts serving and returns at once, for a program with a main loop of its own. Handle Ctrl-C yourself then: without a call to
    /// <see cref="Shutdown"/> it ends the process before the environment closes.
    /// </summary>
    public void Start() => handle.Start();

    /// <summary>Waits until a started server stops. Inside a call of an environment it serves it returns at once.</summary>
    /// <remarks>In Unity, an environment's call can wait for another server only with a timeout, since it holds the main thread.</remarks>
    /// <param name="timeout">How long to wait. Null waits until it stops, and zero only asks.</param>
    /// <returns>Whether the server has stopped.</returns>
    /// <exception cref="RLMeshException">Serving failed. Only one call reports it.</exception>
    /// <exception cref="InvalidOperationException">In Unity, a wait without a timeout inside another environment's call.</exception>
    public bool Wait(TimeSpan? timeout = null)
    {
        bool stopped = handle.Wait(timeout);
        // A caller that only waits holds no other reference, and the finalizer would stop the server.
        GC.KeepAlive(this);
        return stopped;
    }

    /// <summary>
    /// Finishes the call in progress, stops, and closes the environment. Inside an environment's own call it returns at once, and
    /// that call is the environment's last before it closes. A failed close then comes from the next <see cref="Wait"/> or <see cref="Shutdown"/>.
    /// </summary>
    /// <exception cref="RLMeshException">The environment failed to close.</exception>
    public void Shutdown() => handle.Shutdown();

    /// <summary>Starts what <see cref="Shutdown"/> waits for.</summary>
    internal void Ask() => handle.Ask();

    /// <summary>Does what <see cref="Shutdown"/> does and releases the server and its address. It never throws, also when called again.</summary>
    public void Dispose()
    {
        GC.SuppressFinalize(this);
        handle.Stop();
    }

    /// <summary>
    /// Stops and releases every server in the process, for a host that is about to unload this assembly.
    /// </summary>
    /// <returns>Whether every server stopped in time. When it is false, do not unload: call it again.</returns>
    public static bool ShutdownAll(TimeSpan timeout) => ServerHandle.StopAll(timeout);

    /// <summary>The server and its address, without the key.</summary>
    public override string ToString() => handle.ToString();
}
