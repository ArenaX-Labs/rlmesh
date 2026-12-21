using RLMesh;

using var server = new EnvServer(new Cart(), ":5555");
Console.WriteLine($"Serving at {server.Address}");
server.Serve();

sealed class Cart : Env
{
    float position, velocity;
    int steps;

    public override EnvSpace ObservationSpace { get; } = new BoxSpace(-10, 10, [2]);
    public override EnvSpace ActionSpace { get; } = new DiscreteSpace(2);

    public override ResetResult Reset(long? seed, IReadOnlyDictionary<string, Value> options)
    {
        var random = seed is { } s ? new Random((int)s) : new Random();
        (position, velocity, steps) = (random.NextSingle() - 0.5f, 0, 0);
        return new(Observe());
    }

    public override StepResult Step(Value action)
    {
        velocity += action == 1 ? 0.1f : -0.1f;
        position += velocity;
        bool fell = Math.Abs(position) > 2.4;
        return new(Observe(), Reward: 1, Terminated: fell, Truncated: ++steps == 200);
    }

    float[] Observe() => [position, velocity];
}
