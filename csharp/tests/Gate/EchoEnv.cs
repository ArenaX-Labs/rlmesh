using System;
using System.Collections.Generic;
using System.Linq;
using RLMesh;

sealed class Unsupported(string why) : Exception(why);

sealed class EchoEnv(string row) : Env
{
    private long t;

    public override EnvSpace ObservationSpace { get; } = Gate.Space(row);
    public override EnvSpace ActionSpace => ObservationSpace;
    public override string? RenderMode => "rgb_array";
    public override ResetResult Reset(long? seed, IReadOnlyDictionary<string, Value> options)
    {
        if (row == "error_reset") throw new ArgumentException("boom in reset");
        t = 0;
        return new(ObservationSpace.Sample(), options.Count == 0 ? null : new() { ["options"] = new Dictionary<string, Value>(options) });
    }
    public override StepResult Step(Value action)
    {
        if (row == "error_step") throw new InvalidOperationException("boom in step");
        bool done = ++t >= 3;
        return new(action, t, done, done && row == "both_done", row == "info" ? Gate.RichInfo(t) : new() { ["t"] = t });
    }
    public override Value? Render()
    {
        var frame = new byte[4 * 5 * 3];
        for (int i = 0; i < frame.Length; i += 3) frame[i] = (byte)t;
        return Tensor.From(frame, 4, 5, 3);
    }
}

static class Gate
{
    internal static EnvSpace Space(string row) => row switch
    {
        "box_f32_bounded" => new BoxSpace(-1, 2, [3]),
        "box_f64_inf" => new BoxSpace(double.NegativeInfinity, double.PositiveInfinity, [2, 2], DType.Float64),
        "box_f16" => new BoxSpace(-1, 1, [4], DType.Float16),
        "box_i8" => new BoxSpace(-5, 5, [3], DType.Int8),
        "box_u8_image" => new BoxSpace(0, 255, [6, 5, 3], DType.UInt8),
        "box_u16" => new BoxSpace(0, 60000, [2], DType.UInt16),
        "box_i64" => new BoxSpace(-(1L << 40), 1L << 40, [2], DType.Int64),
        "box_u64" => new BoxSpace(0, 1L << 40, [2], DType.UInt64),
        "box_i16" => new BoxSpace(-300, 300, [3], DType.Int16),
        "box_i32" => new BoxSpace(-(1 << 20), 1 << 20, [3], DType.Int32),
        "box_u32" => new BoxSpace(0, 1 << 30, [2], DType.UInt32),
        "box_bool" => new BoxSpace(0, 1, [3], DType.Bool),
        "box_mixed_bounds" => throw new Unsupported("a C# BoxSpace takes one bound for every element"),
        "discrete" => new DiscreteSpace(4),
        "discrete_start" => new DiscreteSpace(5, start: -2),
        "multi_binary" => new MultiBinarySpace(4),
        "multi_binary_2d" => new MultiBinarySpace(2, 3),
        "multi_discrete" => new MultiDiscreteSpace(3, 5, 2),
        "multi_discrete_2d" => throw new Unsupported("a C# MultiDiscreteSpace has one dimension"),
        "multi_discrete_start" => throw new Unsupported("a C# MultiDiscreteSpace starts at 0"),
        "dict_flat" => new DictSpace(new() { ["pos"] = new BoxSpace(-1, 1, [2]), ["gripper"] = new DiscreteSpace(2) }),
        "dict_nested" => new DictSpace(new()
        {
            ["robot"] = new DictSpace(new() { ["q"] = new BoxSpace(-1, 1, [3]), ["mode"] = new DiscreteSpace(2) }),
            ["scene"] = new DictSpace(new() { ["img"] = new BoxSpace(0, 255, [4, 4, 3], DType.UInt8) }),
        }),
        "dict_keys_that_escape_alike" => new DictSpace(new() { ["Pos"] = new DiscreteSpace(3), ["pos"] = new DiscreteSpace(5) }),
        "dict_key_named_action" => new DictSpace(new() { ["action"] = new BoxSpace(-1, 1, [1]) }),
        "tuple" => new TupleSpace(new DiscreteSpace(2), new BoxSpace(-1, 1, [2])),
        "tuple_nested" => new TupleSpace(new DictSpace(new() { ["a"] = new DiscreteSpace(2) }), new TupleSpace(new MultiBinarySpace(2), new BoxSpace(-1, 1, [2]))),
        "text" => new TextSpace(12, charset: "abc xyz"),
        "scalar_box" => new BoxSpace(-1, 1, []),
        _ => new BoxSpace(-1, 1, [3]),
    };

    internal static Dictionary<string, Value> RichInfo(long t) => new()
    {
        ["nested"] = new Dictionary<string, Value>
        {
            ["a"] = new Dictionary<string, Value> { ["b"] = t, ["c"] = Value.List(1, 2.5, "x") },
            ["flag"] = t % 2 == 0,
        },
        ["nan"] = double.NaN,
        ["inf"] = double.NegativeInfinity,
        ["bytes"] = Value.Bytes(new byte[] { 0x00, 0xff }),
        ["$dollar"] = 1,
        ["none"] = Value.None,
        ["third"] = 1.0 / 3,
        ["is_success"] = t >= 3,
    };

    internal static int Run(string[] args, Action<Env, string> serve)
    {
        try
        {
            if (args.Length != 3 || args[0] != "env")
                throw new Unsupported("C# serves environments only");
            serve(new EchoEnv(args[1]), args[2]);
            return 0;
        }
        catch (Unsupported unsupported)
        {
            Console.WriteLine($"unsupported: {unsupported.Message}");
            return 0;
        }
        catch (Exception error)
        {
            Console.Error.WriteLine(error.Message);
            return 1;
        }
    }
}
