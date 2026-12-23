using System;
using System.Collections.Generic;

namespace RLMesh;

/// <summary>
/// An environment to serve. Override the two spaces, <see cref="Reset"/> and <see cref="Step"/>, and any optional member you need.
/// </summary>
/// <remarks>
/// The server calls one environment from one thread at a time, but not from the thread that built it. It reads the properties once,
/// when it is built. An exception reaches the client with its message, and the client can still reset.
/// </remarks>
public abstract class Env
{
    /// <summary>The server that serves it, once that was asked to stop.</summary>
    internal volatile Interop.ServerHandle? Stopping;

    /// <summary>What an observation looks like.</summary>
    public abstract EnvSpace ObservationSpace { get; }

    /// <summary>What an action looks like.</summary>
    public abstract EnvSpace ActionSpace { get; }

    /// <summary>Starts an episode.</summary>
    /// <param name="seed">The same seed must start the same episode. Null when the client gave none: start any episode.</param>
    /// <param name="options">What the client passed for this reset. Empty when it passed nothing.</param>
    public abstract ResetResult Reset(long? seed, IReadOnlyDictionary<string, Value> options);

    /// <summary>Plays one action. RLMesh does not check that the action belongs to the space.</summary>
    /// <param name="action">A value of <see cref="ActionSpace"/>: read it with <see cref="Value.AsInt"/> or <see cref="Value.AsArray{T}"/>.</param>
    public abstract StepResult Step(Value action);

    /// <summary>
    /// Receives the next <see cref="Chunk"/> of actions, such as to warm up a motion planner. <see cref="Step"/> then still runs once
    /// for each. The last chunk of an episode can be shorter, and a client that steps by hand sends none.
    /// </summary>
    public virtual void Plan(IReadOnlyList<Value> actions) { }

    /// <summary>
    /// The current frame, or null for none: an image of shape [H, W, 3], [H, W, 4], [3, H, W], [4, H, W] or [H, W].
    /// Override <see cref="RenderMode"/> too, or viewers ask for no frames.
    /// </summary>
    public virtual Value? Render() => null;

    /// <summary>Releases what the environment holds. The server calls it once, when it stops.</summary>
    public virtual void Close() { }

    /// <summary>The environment's name, such as "Cart-v0".</summary>
    public virtual string? Id => null;

    /// <summary>What <see cref="Render"/> returns: "rgb_array" for an image.</summary>
    public virtual string? RenderMode => null;

    /// <summary>How many steps make one second of simulated time, so that a run can take its timing in seconds. It slows nothing down.</summary>
    public virtual double? TickHz => null;

    /// <summary>
    /// How many upcoming actions <see cref="Plan"/> receives at once, from 1 to 1024. A run then needs a model that predicts at least
    /// that many at a time, with <c>predict_chunk</c> in Python.
    /// </summary>
    public virtual int? Chunk => null;

    /// <summary>What the numbers of the observation and the action mean, so that a model written for other environments can run on this one.</summary>
    public virtual Adapters.EnvTags? Tags => null;

    /// <summary>Anything else a client should be able to read about the environment.</summary>
    public virtual IReadOnlyDictionary<string, Value>? Metadata => null;
}

/// <summary>What <see cref="Env.Reset"/> returns.</summary>
/// <param name="Observation">The first observation.</param>
/// <param name="Info">Extra facts for the client.</param>
public readonly record struct ResetResult(Value Observation, Dictionary<string, Value>? Info = null);

/// <summary>What <see cref="Env.Step"/> returns.</summary>
/// <param name="Observation">What the action led to.</param>
/// <param name="Reward">The reward for the action.</param>
/// <param name="Terminated">Whether the episode reached an end of its own, such as success or a fall.</param>
/// <param name="Truncated">Whether the episode was cut short, such as by a step limit.</param>
/// <param name="Info">Extra facts for the client. On the last step, "is_success" reports the outcome. It is not read on earlier steps.</param>
public readonly record struct StepResult(
    Value Observation, double Reward, bool Terminated = false, bool Truncated = false, Dictionary<string, Value>? Info = null);
