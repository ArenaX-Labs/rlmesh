using System;
using System.Collections.Generic;
using System.Linq;
using RLMesh.Interop;
using Xunit;

namespace RLMesh.Tests;

public sealed class ValueTests
{
    [Fact]
    public void NumbersAndTextKeepTheirKind()
    {
        Value[] ints = { (sbyte)1, (byte)1, (short)1, (ushort)1, 1, 1u, 1L };
        Assert.All(ints, value => { Assert.Equal(ValueKind.Int, value.Kind); Assert.True(value == 1); });
        Value[] floats = { 1f, 1.0 };
        Assert.All(floats, value => Assert.Equal(1.0, value.AsFloat()));
        Assert.True(((Value)true).AsBool());
        Assert.False((Value)1 == 1.0);
        Assert.Throws<InvalidCastException>(() => ((Value)1).AsFloat());
        foreach (string text in new[] { "", "a\0é" }) Assert.Equal(text, ((Value)text).AsText());
        Assert.Throws<ArgumentNullException>(() => { Value missing = (string)null!; });
        Assert.Throws<System.Text.EncoderFallbackException>(() => { Value broken = "\uD800"; });
        Assert.Equal(new byte[] { 0, 255 }, Value.Bytes(new byte[] { 0, 255 }).AsBytes());
        Assert.Equal(ValueKind.None, Value.None.Kind);
        Assert.False((Value)double.NaN == double.NaN);
    }

    [Fact]
    public void CollectionsKeepTheirItems()
    {
        var list = Value.List(1, "a"); var tuple = Value.Tuple(1, "a");
        Assert.Equal(new Value[] { 1, "a" }, list.AsList()); Assert.Equal(list.AsList(), tuple.AsList());
        Assert.False(list == tuple);
        Assert.Empty(Value.List().AsList());
        Assert.Throws<InvalidCastException>(() => ((Value)1).AsList());
        Value dict = new Dictionary<string, Value> { ["b"] = 2, [""] = true, ["a\0"] = list };
        Assert.Equal(new[] { "b", "", "a\0" }, dict.AsDict().Keys);
        Assert.Equal(list, dict.AsDict()["a\0"]);
        Assert.Throws<InvalidCastException>(() => list.AsDict());
    }

    [Fact]
    public void TensorsCopyTheirNumbers()
    {
        float[] numbers = { 1, 2, 3, 4, 5, 6 };
        var tensor = Tensor.From(numbers, 2, 3);
        numbers[0] = 9;
        Assert.Equal(new[] { 2, 3 }, tensor.Shape); Assert.Equal(DType.Float32, tensor.DType);
        Assert.Equal(new float[] { 1, 2, 3, 4, 5, 6 }, tensor.ToArray<float>());
        Assert.Throws<InvalidCastException>(() => tensor.ToArray<double>());
        Assert.Throws<ArgumentException>(() => Tensor.From(numbers, 4));
        Assert.Throws<ArgumentException>(() => Tensor.From(new decimal[1]));
        Assert.Throws<OverflowException>(() => new Tensor(new byte[1], [-1], DType.UInt8));
        Value vector = new[] { 1f, 2f };
        Assert.Equal(new[] { 1f, 2f }, vector.AsArray<float>());
        Assert.Equal(new[] { 2 }, vector.AsTensor().Shape);
        Value counts = new long[] { 3 }, flags = new byte[] { 1 };
        Assert.Equal((DType.Int64, DType.UInt8), (counts.AsTensor().DType, flags.AsTensor().DType));
        Assert.Equal(new[] { 1L, 2L }, Value.List(1, 2).AsArray<long>());
        Assert.Equal(new[] { 1f, 2.5f }, Value.List(1, 2.5).AsArray<float>());
        Assert.Throws<InvalidCastException>(() => Value.List(1, 2.5).AsArray<int>());
        Assert.Throws<OverflowException>(() => Value.List(300).AsArray<byte>());
        (Tensor tensor, DType dtype)[] types =
        {
            (Tensor.From(new[] { true }), DType.Bool), (Tensor.From(new byte[1]), DType.UInt8), (Tensor.From(new ushort[1]), DType.UInt16),
            (Tensor.From(new uint[1]), DType.UInt32), (Tensor.From(new ulong[1]), DType.UInt64), (Tensor.From(new sbyte[1]), DType.Int8),
            (Tensor.From(new short[1]), DType.Int16), (Tensor.From(new int[1]), DType.Int32), (Tensor.From(new long[1]), DType.Int64),
            (new Tensor(new byte[2], [1], DType.Float16), DType.Float16), (Tensor.From(new float[1]), DType.Float32), (Tensor.From(new double[1]), DType.Float64),
        };
        Assert.Equal(Enum.GetValues<DType>(), types.Select(type => type.dtype)); Assert.All(types, type => Assert.Equal(type.dtype, type.tensor.DType));
    }

    [Fact]
    public void SpacesSampleAndCheckValues()
    {
        var spaces = new EnvSpace[]
        {
            new BoxSpace(-1, 1, [2, 3], DType.Float64), new DiscreteSpace(5, start: -2), new MultiDiscreteSpace(3, 5), new MultiBinarySpace(2, 2),
            new TextSpace(3, minLength: 2, charset: "ab"), new DictSpace(new() { ["a"] = new DiscreteSpace(2) }), new TupleSpace(new DiscreteSpace(2), new DiscreteSpace(3)),
        };
        foreach (var space in spaces)
        {
            space.Seed(7); var first = Enumerable.Range(0, 5).Select(_ => space.Sample()).ToArray();
            space.Seed(7); Assert.Equal(first, Enumerable.Range(0, 5).Select(_ => space.Sample()));
            Assert.All(first, value => Assert.True(space.Contains(value)));
            Assert.False(space.Contains(Value.None));
        }
        // What the README's table of spaces says a value is, and how it reads one.
        Assert.True(new BoxSpace(-1, 1, [3]).Contains(new float[] { 0, 0, 0 })); Assert.Equal(3, new BoxSpace(-1, 1, [3]).Sample().AsArray<float>().Length);
        Assert.True(new BoxSpace(0, 1, []).Contains(0.5)); Assert.Single(new BoxSpace(0, 1, []).Sample().AsArray<float>());
        Assert.True(new BoxSpace(0, 255, [2, 2, 3], DType.UInt8).Contains(Tensor.From(new byte[12], 2, 2, 3)));
        Assert.True(new MultiDiscreteSpace(3, 5).Contains(new long[] { 2, 4 })); Assert.Equal(2, new MultiDiscreteSpace(3, 5).Sample().AsArray<long>().Length);
        Assert.True(new MultiBinarySpace(4).Contains(new byte[] { 1, 0, 0, 1 })); Assert.Equal(4, new MultiBinarySpace(4).Sample().AsArray<byte>().Length);
        Assert.True(new TupleSpace(new DiscreteSpace(2), new TextSpace(12)).Contains(Value.Tuple(1, "pick it up")));
        Assert.True(new DictSpace(new() { ["pos"] = new DiscreteSpace(3) }).Contains(new Dictionary<string, Value> { ["pos"] = 2 }));
        Assert.Equal("Discrete(5, start=-2)", spaces[1].ToString());
        Assert.False(spaces[4].Contains("a")); Assert.True(new TextSpace(3).Contains("é!"));
        Assert.Throws<ArgumentException>(() => new BoxSpace(double.NaN, 1, [1]));
        Assert.Throws<ArgumentException>(() => new DiscreteSpace(0));
    }

    [Fact]
    public void EnumsHaveTheHeadersNumbers()
    {
        Same<DType, RLMeshDType>("RLMESH_DTYPE_"); Same<ValueKind, RLMeshValueKind>("RLMESH_VALUE_"); Same<Protection, RLMeshProtection>("RLMESH_PROTECTION_");
        static void Same<TPublic, TNative>(string prefix) where TPublic : struct, Enum where TNative : struct, Enum =>
            Assert.Equal(Enum.GetValues<TNative>().Where(value => Convert.ToInt64(value) is > 0 and < 1000).Select(value => (value.ToString()[prefix.Length..], Convert.ToInt64(value))),
                Enum.GetValues<TPublic>().Select(value => (value.ToString().ToUpperInvariant(), Convert.ToInt64(value))));
    }
}
