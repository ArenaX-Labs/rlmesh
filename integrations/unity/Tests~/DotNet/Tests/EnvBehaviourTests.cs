using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using RLMesh.Adapters;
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
        internal Action OnStep = () => { }, OnClose = () => { };
        public override EnvSpace ObservationSpace => new DiscreteSpace(10);
        public override EnvSpace ActionSpace => new DiscreteSpace(3);
        public override ResetResult ResetEnv(long? seed, IReadOnlyDictionary<string, Value> options) { Steps = 0; return new(0); }
        public override StepResult StepEnv(Value action) { OnStep(); return new(++Steps, 1, Steps == 3); }
        internal EnvTags Meaning;
        public override EnvTags Tags => Meaning;
        public override void CloseEnv() { Closes++; OnClose(); }
    }

    public EnvBehaviourTests() => Debug.Exceptions.Clear();
    public void Dispose() => Engine.Quit();

    // A component serves once a whole frame has passed.
    private static void TwoFrames() { Engine.Frame(); Engine.Frame(); }
    private static Counter Add()
    {
        var counter = new GameObject("counter").AddComponent<Counter>();
        counter.address = ":0";
        TwoFrames();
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
        TwoFrames();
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
        TwoFrames();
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
        TwoFrames();
        Assert.Equal(1, counter.Closes);
        client.Join(Deadline);
        Drive(counter.ServedAddress);
        Assert.Empty(Debug.Exceptions);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AServerThatAStepStoppedClosesBeforeTheNextOneServes(bool flicker)
    {
        var counter = Add();
        counter.OnStep = () => counter.enabled = false;
        string servedAtClose = null;
        counter.OnClose = () => { servedAtClose = counter.ServedAddress; throw new InvalidOperationException("stuck valve"); };
        string address = counter.ServedAddress;
        var client = new Thread(() => Record.Exception(() => NativeClient.Run(address))) { IsBackground = true };
        client.Start();
        FramesUntil(() => !counter.enabled);
        counter.enabled = true;
        if (flicker) { counter.enabled = false; counter.enabled = true; }
        counter.OnStep = () => { };
        TwoFrames();
        Assert.Equal(1, counter.Closes); Assert.Null(servedAtClose); Assert.NotNull(counter.ServedAddress);
        counter.OnClose = () => { };
        client.Join(Deadline);
        Drive(counter.ServedAddress);
    }

    [Fact]
    public void AFailedCloseAfterAStepStoppedTheServerIsLoggedOnce()
    {
        var counter = Add();
        counter.OnStep = () => counter.enabled = false;
        counter.OnClose = () => throw new InvalidOperationException("stuck valve");
        string address = counter.ServedAddress;
        var client = new Thread(() => Record.Exception(() => NativeClient.Run(address))) { IsBackground = true };
        client.Start();
        FramesUntil(() => Debug.Exceptions.Count > 0);
        Assert.Contains("stuck valve", Assert.Single(Debug.Exceptions).Message);
        counter.OnClose = () => { };
        counter.enabled = true;
        TwoFrames();
        Assert.Single(Debug.Exceptions); Assert.NotNull(counter.ServedAddress);
        client.Join(Deadline);
    }

    [Fact]
    public void AComponentDisabledWhileItWaitedToServeStaysDown()
    {
        var first = Add(); var second = Add();
        string one = first.ServedAddress, two = second.ServedAddress;
        first.OnStep = () => first.enabled = false;
        var client = new Thread(() => Record.Exception(() => NativeClient.Run(one))) { IsBackground = true };
        client.Start();
        FramesUntil(() => !first.enabled);
        first.enabled = true;
        // Closing the old server is what the first component waits for, and it disables it again.
        first.OnClose = () => first.enabled = false;
        TwoFrames(); TwoFrames();
        Assert.False(first.enabled); Assert.Null(first.ServedAddress);
        client.Join(Deadline);
        Drive(two);
    }

    [Fact]
    public void AWarningAboutTagsReachesTheConsole()
    {
        Debug.Warnings.Clear();
        var counter = new GameObject("counter").AddComponent<Counter>();
        counter.address = ":0";
        counter.Meaning = new EnvTags(new StateTag(Roles.JointPos) { Extra = "{\"frame\": \"moon\"}" }, new Actuator(Roles.ActionJointPos, 1));
        TwoFrames();
        Assert.Contains("moon", Assert.Single(Debug.Warnings).ToString());
    }

    [Fact]
    public void AComponentIsNotServedInTheFrameThatEnablesIt()
    {
        Add();
        var late = new GameObject("late").AddComponent<Counter>();
        late.address = ":0";
        Engine.Frame();
        Assert.Null(late.ServedAddress);
        Engine.Frame();
        Assert.NotNull(late.ServedAddress);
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
        TwoFrames();
        Assert.False(second.enabled); Assert.Equal(1, second.Closes);
        Assert.IsType<System.IO.IOException>(Assert.Single(Debug.Exceptions));
    }
}
