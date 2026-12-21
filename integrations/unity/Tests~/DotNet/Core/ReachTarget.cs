using System.Collections.Generic;
using RLMesh;
using RLMesh.Unity;
using UnityEngine;

public sealed class ReachTarget : EnvBehaviour
{
    public Transform target;
    int steps;

    public override EnvSpace ObservationSpace => new BoxSpace(-10, 10, new[] { 1 });
    public override EnvSpace ActionSpace => new DiscreteSpace(3);

    public override ResetResult ResetEnv(long? seed, IReadOnlyDictionary<string, Value> options)
    {
        steps = 0;
        transform.position = Vector3.zero;
        return new ResetResult(Observe());
    }

    public override StepResult StepEnv(Value action)
    {
        transform.position += Vector3.right * 0.1f * (action.AsInt() - 1);
        float distance = Mathf.Abs(Observe()[0]);
        return new StepResult(Observe(), Reward: -distance, Terminated: distance < 0.1f, Truncated: ++steps == 200);
    }

    float[] Observe() => new[] { target.position.x - transform.position.x };
}
