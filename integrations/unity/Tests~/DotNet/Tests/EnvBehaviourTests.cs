using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using RLMesh.Tests;
using UnityEngine;
using Xunit;

namespace RLMesh.Unity.Tests;

public sealed class EnvBehaviourTests : IDisposable
{
    private static readonly TimeSpan Deadline = TimeSpan.FromSeconds(30);

    private sealed class Counter : EnvBehaviour
    {
        internal int Steps, Closes;
        internal Action OnStep = () => { };
        public override EnvSpace ObservationSpace => new DiscreteSpace(10);
        public override EnvSpace ActionSpace => new DiscreteSpace(3);
        public override ResetResult ResetEnv(long? seed, IReadOnlyDictionary<string, Value> options) { Steps = 0; return new(0); }
        public override StepResult StepEnv(Value action) { OnStep(); return new(++Steps, 1, Steps == 3); }
        public override void CloseEnv() => Closes++;
    }

    public EnvBehaviourTests() => Debug.Exceptions.Clear();
    public void Dispose() => Engine.Quit();

    private static Counter Add()
    {
        var counter = new GameObject("counter").AddComponent<Counter>();
        counter.address = ":0";
        Engine.Frame();
        return counter;
    }
    private static void Drive(string address)
    {
        Exception failure = null;
        var client = new Thread(() => failure = Record.Exception(() => NativeClient.Run(address))) { IsBackground = true };
        client.Start();
        FramesUntil(() => !client.IsAlive);
        Assert.Null(failure);
    }
    private static void FramesUntil(Func<bool> done)
    {
        var clock = System.Diagnostics.Stopwatch.StartNew();
        while (!done()) { Engine.Frame(); Assert.True(clock.Elapsed < Deadline, "a frame loop deadlocked"); }
    }

    [Fact]
    public void AComponentServesWhileItIsEnabled()
    {
        var counter = Add();
        Drive(counter.ServedAddress);
        Assert.Equal((3, 0), (counter.Steps, counter.Closes));
        counter.enabled = false;
        Assert.Equal(1, counter.Closes); Assert.Null(counter.ServedAddress);
        counter.enabled = true;
        Engine.Frame();
        Drive(counter.ServedAddress);
        Engine.Quit();
        Assert.Equal(2, counter.Closes);
        Assert.Empty(Debug.Exceptions);
    }

    [Fact]
    public void TheReadmesComponentReachesItsTarget()
    {
        var scene = new GameObject("scene").AddComponent<ReachTarget>();
        scene.address = ":0";
        scene.target = new Transform { position = Vector3.right * 0.05f };
        Engine.Frame();
        Drive(scene.ServedAddress);
        Assert.Empty(Debug.Exceptions);
    }

    [Fact]
    public void AStepCanDisableItsComponentAndItCanServeTheSameAddressAgain()
    {
        var counter = Add();
        counter.address = counter.ServedAddress[..counter.ServedAddress.IndexOf('#')];
        counter.OnStep = () => counter.enabled = false;
        string address = counter.ServedAddress;
        var client = new Thread(() => Record.Exception(() => NativeClient.Run(address))) { IsBackground = true };
        client.Start();
        FramesUntil(() => !counter.enabled);
        Assert.Equal(1, counter.Steps);
        counter.OnStep = () => { };
        counter.enabled = true;
        Engine.Frame();
        Assert.Equal(1, counter.Closes);
        client.Join(Deadline);
        Drive(counter.ServedAddress);
        Assert.Empty(Debug.Exceptions);
    }

    [Fact]
    public void AQuitClosesEveryServerThatAStepStopped()
    {
        var counter = Add();
        counter.OnStep = () => counter.enabled = false;
        string address = counter.ServedAddress;
        var client = new Thread(() => Record.Exception(() => NativeClient.Run(address))) { IsBackground = true };
        client.Start();
        FramesUntil(() => !counter.enabled);
        Engine.Quit();
        Assert.Equal(1, counter.Closes);
        client.Join(Deadline);
    }

    [Fact]
    public void AnAddressInUseIsLoggedAndDisablesTheComponent()
    {
        var holder = Add();
        var second = new GameObject("second").AddComponent<Counter>();
        second.address = holder.ServedAddress;
        Engine.Frame();
        Assert.False(second.enabled); Assert.Equal(1, second.Closes);
        Assert.IsType<System.IO.IOException>(Assert.Single(Debug.Exceptions));
    }
}
