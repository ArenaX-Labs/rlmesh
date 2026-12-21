using System;
using System.Collections.Generic;
using System.Linq;
using RLMesh;
using RLMesh.Spaces;
using Tuple = RLMesh.Spaces.Tuple;

sealed class Unsupported(string why) : Exception(why);

sealed class EchoEnv : IEnv, IRender, IRenderMode
{
    private readonly string row;
    private long t;

    public EchoEnv(string row)
    {
        this.row = row;
        ObservationSpace = Gate.Space(row);
    }
    public Space ObservationSpace { get; }
    public Space ActionSpace => ObservationSpace;
    public string? RenderMode => "rgb_array";
    public ResetResult Reset(long? seed, Metadata? options)
    {
        if (row == "error_reset") throw new ValueError("boom in reset");
        t = 0;
        var info = new Metadata();
        if (options != null) info["options"] = options;
        return new(ObservationSpace.Sample(), info);
    }
    public StepResult Step(Value? action)
    {
        if (row == "error_step") throw new RuntimeError("boom in step");
        bool done = ++t >= 3;
        var info = row == "info" ? Gate.RichInfo(t) : new Metadata { ["t"] = t };
        return new(action!, t, done, done && row == "both_done", info);
    }
    public Value? Render()
    {
        var frame = new byte[4 * 5 * 3];
        for (int i = 0; i < frame.Length; i += 3) frame[i] = (byte)t;
        return new Tensor(frame, new long[] { 4, 5, 3 }, DType.Uint8);
    }
}

static class Gate
{
    static Space BoxOf(Bound low, Bound high, long[] shape, DType dtype = DType.Float32) => new Box(low, high, shape, new() { Dtype = dtype });
    static Space DictOf(params (string Key, Space Space)[] children) =>
        new Dict(children.Select(c => new KeyValuePair<string, Space>(c.Key, c.Space)));

    internal static Space Space(string row) => row switch
    {
        "box_f32_bounded" => BoxOf(-1.0, 2.0, new long[] { 3 }),
        "box_f64_inf" => BoxOf(double.NegativeInfinity, double.PositiveInfinity, new long[] { 2, 2 }, DType.Float64),
        "box_f16" => BoxOf(-1.0, 1.0, new long[] { 4 }, DType.Float16),
        "box_i8" => BoxOf(-5, 5, new long[] { 3 }, DType.Int8),
        "box_u8_image" => BoxOf(0, 255, new long[] { 6, 5, 3 }, DType.Uint8),
        "box_u16" => BoxOf(0, 60000, new long[] { 2 }, DType.Uint16),
        "box_i64" => BoxOf(-(1L << 40), 1L << 40, new long[] { 2 }, DType.Int64),
        "box_u64" => BoxOf(0, 1L << 40, new long[] { 2 }, DType.Uint64),
        "box_i16" => BoxOf(-300, 300, new long[] { 3 }, DType.Int16),
        "box_i32" => BoxOf(-(1 << 20), 1 << 20, new long[] { 3 }, DType.Int32),
        "box_u32" => BoxOf(0, 1 << 30, new long[] { 2 }, DType.Uint32),
        "box_bool" => BoxOf(0, 1, new long[] { 3 }, DType.Bool),
        "box_mixed_bounds" => throw new Unsupported("a C# Box takes one bound for every element"),
        "discrete" => new Discrete(4),
        "discrete_start" => new Discrete(5, new() { Start = -2 }),
        "multi_binary" => new MultiBinary(4),
        "multi_binary_2d" => new MultiBinary(new long[] { 2, 3 }),
        "multi_discrete" => new MultiDiscrete(new long[] { 3, 5, 2 }),
        "multi_discrete_2d" => throw new Unsupported("a C# MultiDiscrete takes a 1-D nvec"),
        "multi_discrete_start" => throw new Unsupported("a C# MultiDiscrete takes no start"),
        "dict_flat" => DictOf(("pos", BoxOf(-1, 1, new long[] { 2 })), ("gripper", new Discrete(2))),
        "dict_nested" => DictOf(
            ("robot", DictOf(("q", BoxOf(-1, 1, new long[] { 3 })), ("mode", new Discrete(2)))),
            ("scene", DictOf(("img", BoxOf(0, 255, new long[] { 4, 4, 3 }, DType.Uint8))))),
        "dict_keys_that_escape_alike" => DictOf(("Pos", new Discrete(3)), ("pos", new Discrete(5))),
        "dict_key_named_action" => DictOf(("action", BoxOf(-1, 1, new long[] { 1 }))),
        "tuple" => new Tuple(new Space[] { new Discrete(2), BoxOf(-1, 1, new long[] { 2 }) }),
        "tuple_nested" => new Tuple(new Space[]
        {
            DictOf(("a", new Discrete(2))),
            new Tuple(new Space[] { new MultiBinary(2), BoxOf(-1, 1, new long[] { 2 }) }),
        }),
        "text" => new Text(12, new() { MinLength = 1, Charset = "abc xyz" }),
        "scalar_box" => BoxOf(-1, 1, new long[0]),
        _ => BoxOf(-1, 1, new long[] { 3 }),
    };

    internal static Metadata RichInfo(long t) => new()
    {
        ["nested"] = new Metadata
        {
            ["a"] = new Metadata { ["b"] = t, ["c"] = Value.List(1, 2.5, "x") },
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

    internal static int Run(string[] args, Action<IEnv, string> serve)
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
