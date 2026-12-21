using System;
using System.Collections.Generic;
using System.Linq;
using RLMesh.Interop;

namespace RLMesh;

/// <summary>The values an observation or an action can take. Build one of the classes named for its kind, such as <see cref="BoxSpace"/>.</summary>
public abstract unsafe class EnvSpace
{
    internal readonly RLMeshSpace* Pointer;
    private protected EnvSpace(IntPtr owned) { Pointer = (RLMeshSpace*)owned; }
    ~EnvSpace() { if (Pointer != null) Native.rlmesh_space_free(Pointer); }

    private protected delegate RLMeshStatus Maker(RLMeshSpace** space);
    private protected static IntPtr Make(Maker make) { RLMeshSpace* space; Status.Check(make(&space)); return (IntPtr)space; }

    /// <summary>A random value of this space.</summary>
    public Value Sample() { RLMeshValue* value; Status.Check(Native.rlmesh_space_sample(Pointer, &value)); GC.KeepAlive(this); return Value.Own(value); }

    /// <summary>Makes <see cref="Sample"/> repeatable from here on.</summary>
    public void Seed(ulong seed) { Status.Check(Native.rlmesh_space_seed(Pointer, &seed, null)); GC.KeepAlive(this); }

    /// <summary>Whether a value belongs to this space.</summary>
    public bool Contains(Value value) { bool contains = Native.rlmesh_space_contains(Pointer, value.Pointer) != 0; GC.KeepAlive(this); GC.KeepAlive(value); return contains; }

    public override string ToString() { string text = Utf8.Take(bytes => Native.rlmesh_space_repr(Pointer, bytes)); GC.KeepAlive(this); return text; }

    // The library copies the children's specs, so the spaces only need to outlive the call.
    private protected static IntPtr[] Specs(IEnumerable<EnvSpace> spaces) => spaces.Select(space => (IntPtr)Native.rlmesh_space_spec(space.Pointer)).ToArray();
}

/// <summary>A tensor of numbers between two bounds, such as joint positions or an image.</summary>
public sealed unsafe class BoxSpace : EnvSpace
{
    /// <param name="low">The lowest value. Use <see cref="double.NegativeInfinity"/> for no limit.</param>
    /// <param name="high">The highest value. Use <see cref="double.PositiveInfinity"/> for no limit.</param>
    /// <param name="shape">The size of each dimension.</param>
    /// <param name="dtype">The type of the numbers.</param>
    public BoxSpace(double low, double high, IReadOnlyList<int> shape, DType dtype = DType.Float32) : base(Make(space =>
    {
        var options = new RLMeshBoxOptions { struct_size = (UIntPtr)sizeof(RLMeshBoxOptions), dtype = (RLMeshDType)dtype };
        fixed (long* sizes = shape.Select(size => (long)size).ToArray())
            return Native.rlmesh_box_new(Bound(low), Bound(high), sizes, (UIntPtr)shape.Count, &options, space);
    })) { }
    private static RLMeshBound Bound(double value) => new() { type_ = RLMeshBoundType.RLMESH_BOUND_TYPE_FLOAT, value = new() { f = value } };
}

/// <summary>One whole number, such as a choice between buttons.</summary>
public sealed unsafe class DiscreteSpace : EnvSpace
{
    /// <param name="n">How many numbers there are.</param>
    /// <param name="start">The lowest of them.</param>
    public DiscreteSpace(long n, long start = 0) : base(Make(space =>
    {
        var options = new RLMeshDiscreteOptions { struct_size = (UIntPtr)sizeof(RLMeshDiscreteOptions), start = start, dtype = RLMeshDType.RLMESH_DTYPE_INT64 };
        return Native.rlmesh_discrete_new(n, &options, space);
    })) { }
}

/// <summary>Several whole numbers, each from 0 up to its own count, such as a cell in a grid. A value is a <c>long[]</c>.</summary>
public sealed unsafe class MultiDiscreteSpace : EnvSpace
{
    /// <param name="counts">How many numbers each position has.</param>
    public MultiDiscreteSpace(params long[] counts) : base(Make(space =>
    {
        fixed (long* data = counts) return Native.rlmesh_multi_discrete_new(data, (UIntPtr)counts.Length, RLMeshDType.RLMESH_DTYPE_INT64, space);
    })) { }
}

/// <summary>Several switches. A value is a <c>byte[]</c> of zeros and ones, or a UInt8 tensor for more dimensions.</summary>
public sealed unsafe class MultiBinarySpace : EnvSpace
{
    /// <param name="shape">The size of each dimension.</param>
    public MultiBinarySpace(params int[] shape) : base(Make(space =>
    {
        fixed (long* sizes = shape.Select(size => (long)size).ToArray()) return Native.rlmesh_multi_binary_new(sizes, (UIntPtr)shape.Length, space);
    })) { }
}

/// <summary>Text of a bounded length, such as an instruction.</summary>
public sealed unsafe class TextSpace : EnvSpace
{
    /// <param name="maxLength">The most characters a text has.</param>
    /// <param name="minLength">The fewest.</param>
    /// <param name="charset">The characters it may use. Null allows any.</param>
    public TextSpace(int maxLength, int minLength = 1, string? charset = null) : base(Make(space =>
    {
        fixed (byte* text = Utf8.Encode(charset)) return Native.rlmesh_text_new(maxLength, minLength, (sbyte*)text, space);
    })) { }
}

/// <summary>Named spaces, such as an image and joint positions. A value is a dictionary with the same names.</summary>
public sealed unsafe class DictSpace : EnvSpace
{
    public DictSpace(Dictionary<string, EnvSpace> spaces) : base(Make(space =>
    {
        using var pins = new Pins();
        var keys = spaces.Keys.Select(Utf8.Data).Select(key => new RLMeshStr { data = (sbyte*)pins.Add(key), len = (UIntPtr)(key.Length - 1) }).ToArray();
        fixed (RLMeshStr* keyData = keys)
        fixed (IntPtr* specs = Specs(spaces.Values))
        {
            var status = Native.rlmesh_dict_new(keyData, (RLMeshSpaceSpec**)specs, (UIntPtr)keys.Length, space);
            GC.KeepAlive(spaces);
            return status;
        }
    })) { }
}

/// <summary>Spaces in a fixed order. A value is a <see cref="Value.Tuple"/>.</summary>
public sealed unsafe class TupleSpace : EnvSpace
{
    public TupleSpace(params EnvSpace[] spaces) : base(Make(space =>
    {
        fixed (IntPtr* specs = Specs(spaces))
        {
            var status = Native.rlmesh_tuple_new((RLMeshSpaceSpec**)specs, (UIntPtr)spaces.Length, space);
            GC.KeepAlive(spaces);
            return status;
        }
    })) { }
}
