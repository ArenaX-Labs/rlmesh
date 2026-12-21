using System;
using System.Threading;
using System.Threading.Tasks;
using RLMesh.Ext;
using Xunit;

namespace RLMesh.Tests;

public sealed class CancellationTests
{
    private static readonly TimeSpan Deadline = TimeSpan.FromSeconds(20);
    internal sealed class BlockingStep : FoundationTests.Counter
    {
        internal readonly ManualResetEventSlim Entered = new(false), Release = new(false);
        public override StepResult Step(Value? action)
        {
            Entered.Set(); Release.Wait();
            using var tensor = new Tensor(new byte[] { 1 }, new long[] { 1 }, DType.Uint8);
            return base.Step(action);
        }
    }
    internal sealed class BlockingClose : IEnv, IClose
    {
        private readonly FoundationTests.Counter env = new();
        internal readonly ManualResetEventSlim Entered = new(false), Release = new(false);
        internal int Thread;
        public Spaces.Space ObservationSpace => env.ObservationSpace;
        public Spaces.Space ActionSpace => env.ActionSpace;
        public ResetResult Reset(long? seed, Metadata? options) => env.Reset(seed, options);
        public StepResult Step(Value? action) => env.Step(action);
        public void Close() { Thread = System.Environment.CurrentManagedThreadId; Entered.Set(); Release.Wait(); }
    }
    [Fact]
    public async Task ShutdownCancellationStopsOnlyTheWaitAndPreservesExceptionIdentity()
    {
        var env = new BlockingClose(); using var server = new EnvServer(env); server.Start();
        int caller = System.Environment.CurrentManagedThreadId;
        using var source = new CancellationTokenSource();
        Task shutdown = server.ShutdownAsync(source.Token);
        Assert.True(env.Entered.Wait(Deadline)); Assert.NotEqual(caller, env.Thread);
        source.Cancel();
        var error = await Assert.ThrowsAsync<CancelledError>(() => shutdown.WaitAsync(Deadline));
        Assert.Equal(source.Token, error.CancellationToken); Assert.True(shutdown.IsCanceled);
        Assert.Same(error, await Assert.ThrowsAsync<CancelledError>(() => shutdown));
        Assert.False(server.Record.IsFreed);
        env.Release.Set();
        await server.ShutdownAsync().WaitAsync(Deadline);
    }
    [Fact]
    public async Task AlreadyCancelledShutdownDoesNotTouchTheServer()
    {
        var env = new FoundationTests.Counter(); using var server = new EnvServer(env); server.Start();
        using var source = new CancellationTokenSource(); source.Cancel();
        var error = await Assert.ThrowsAsync<CancelledError>(() => server.ShutdownAsync(source.Token));
        Assert.Equal(source.Token, error.CancellationToken);
        Assert.False(server.Wait(TimeSpan.Zero)); Assert.Equal(0, env.Closes);
    }
    [Fact]
    public async Task DisposeDuringShutdownKeepsItsNativeReferenceUntilDrainReturns()
    {
        var env = new BlockingClose(); var server = new EnvServer(env); server.Start();
        Task shutdown = server.ShutdownAsync(); Assert.True(env.Entered.Wait(Deadline));
        var dispose = Task.Run(server.Dispose);
        Assert.False(server.WaitFreed(TimeSpan.Zero));
        env.Release.Set();
        await Task.WhenAll(shutdown, dispose).WaitAsync(Deadline);
        Assert.True(server.WaitFreed(Deadline));
    }
    [Fact]
    public async Task ShutdownCompletionRacingCancellationAlwaysDrainsOnce()
    {
        for (int i = 0; i < 20; i++)
        {
            var env = new FoundationTests.Counter(); using var server = new EnvServer(env); server.Start();
            using var source = new CancellationTokenSource();
            Task shutdown = server.ShutdownAsync(source.Token);
            Task cancel = Task.Run(source.Cancel);
            try { await shutdown.WaitAsync(Deadline); }
            catch (CancelledError error) { Assert.Equal(source.Token, error.CancellationToken); Assert.True(shutdown.IsCanceled); }
            await cancel.WaitAsync(Deadline);
            await server.ShutdownAsync().WaitAsync(Deadline);
            Assert.Equal(1, env.Closes);
        }
    }
}
