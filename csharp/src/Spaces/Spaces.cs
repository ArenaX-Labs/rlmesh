using System;
using System.Collections.Generic;
using RLMesh.Internal;
using RLMesh.Interop;

namespace RLMesh.Spaces;

/// <summary>Experimental. An environment space. External subclasses are unsupported.</summary>
public unsafe class Space : IEquatable<Space>
{
    internal readonly NativeHandle Handle;
    internal Space(NativeHandle handle) { Handle = handle; }
    /// <summary>The kind's own class over an owned native space.</summary>
    internal static Space Wrap(RLMeshSpace* owned)
    {
        var handle = new NativeHandle((IntPtr)owned, HandleKind.Space);
        return Native.rlmesh_space_kind(owned) switch
        {
            RLMeshSpaceKind.RLMESH_SPACE_KIND_BOX => new Box(handle),
            RLMeshSpaceKind.RLMESH_SPACE_KIND_DISCRETE => new Discrete(handle),
            RLMeshSpaceKind.RLMESH_SPACE_KIND_MULTI_BINARY => new MultiBinary(handle),
            RLMeshSpaceKind.RLMESH_SPACE_KIND_MULTI_DISCRETE => new MultiDiscrete(handle),
            RLMeshSpaceKind.RLMESH_SPACE_KIND_TEXT => new Text(handle),
            RLMeshSpaceKind.RLMESH_SPACE_KIND_DICT => new Dict(handle),
            RLMeshSpaceKind.RLMESH_SPACE_KIND_TUPLE => new Tuple(handle),
            _ => new Space(handle),
        };
    }
    internal static long[] Copy(IReadOnlyList<long> items, string name)
    {
        if (items == null) throw new ArgumentNullException(name);
        var copy = new long[items.Count];
        for (int i = 0; i < copy.Length; i++) copy[i] = items[i];
        return copy;
    }
    public IReadOnlyList<long> Shape => NativeGate.Call(() =>
    {
        using var call = Handle.Acquire(this);
        UIntPtr length = default; Status.Check(Native.rlmesh_space_shape(call.Space, null, UIntPtr.Zero, &length));
        var shape = new long[Utf8.Length(length)];
        fixed (long* data = shape) Status.Check(Native.rlmesh_space_shape(call.Space, data, length, &length));
        return Array.AsReadOnly(shape);
    });
    public DType Dtype => NativeGate.Call(() => { using var call = Handle.Acquire(this); return (DType)Native.rlmesh_space_dtype(call.Space); });
    /// <summary>Restarts this space's samples and returns the seed used. Null draws a seed.</summary>
    public ulong Seed(ulong? seed = null) => NativeGate.Call(() =>
    {
        using var call = Handle.Acquire(this);
        ulong given = seed ?? 0, used = 0;
        Status.Check(Native.rlmesh_space_seed(call.Space, seed.HasValue ? &given : null, &used));
        return used;
    });
    public Value Sample() => NativeGate.Call(() => { using var call = Handle.Acquire(this); RLMeshValue* p = null; Status.Check(Native.rlmesh_space_sample(call.Space, &p)); return new Value(p); });
    public bool Contains(Value value)
    {
        if (value is null) throw new ArgumentNullException(nameof(value));
        return NativeGate.Call(() =>
        {
            using var call = Handle.Acquire(this); using var item = value.Handle.Acquire(value);
            return Native.rlmesh_space_contains(call.Space, item.Value) != 0;
        });
    }
    public bool Equals(Space? other)
    {
        if (other is null) return false;
        return NativeGate.Call(() => { using var left = Handle.Acquire(this); using var right = other.Handle.Acquire(other); return Native.rlmesh_space_equals(left.Space, right.Space) != 0; });
    }
    public override bool Equals(object? obj) => obj is Space other && Equals(other);
    public override int GetHashCode() => NativeGate.Call(() => { using var call = Handle.Acquire(this); return (int)Native.rlmesh_space_kind(call.Space); });
    public override string ToString() => NativeGate.Call(() =>
    {
        using var call = Handle.Acquire(this);
        RLMeshBytes bytes = default; Status.Check(Native.rlmesh_space_repr(call.Space, &bytes));
        return Utf8.OwnedText(bytes);
    });
}

/// <summary>Experimental. A scalar Box bound, retaining its numeric domain.</summary>
public readonly struct Bound
{
    internal readonly RLMeshBound NativeValue;
    private Bound(RLMeshBound value) { NativeValue = value; }
    private static Bound Signed(long v) => new(new RLMeshBound { type_ = RLMeshBoundType.RLMESH_BOUND_TYPE_INT, value = new() { i = v } });
    private static Bound Unsigned(ulong v) => new(new RLMeshBound { type_ = RLMeshBoundType.RLMESH_BOUND_TYPE_UINT, value = new() { u = v } });
    private static Bound Floating(double v)
    {
        if (double.IsNaN(v)) throw new ValueError("Box bounds cannot be NaN");
        return new(new RLMeshBound { type_ = RLMeshBoundType.RLMESH_BOUND_TYPE_FLOAT, value = new() { f = v } });
    }
    public static implicit operator Bound(bool v) => new(new RLMeshBound { type_ = RLMeshBoundType.RLMESH_BOUND_TYPE_BOOL, value = new() { b = v ? (byte)1 : (byte)0 } });
    public static implicit operator Bound(sbyte v) => Signed(v);
    public static implicit operator Bound(short v) => Signed(v);
    public static implicit operator Bound(int v) => Signed(v);
    public static implicit operator Bound(long v) => Signed(v);
    public static implicit operator Bound(byte v) => Unsigned(v);
    public static implicit operator Bound(ushort v) => Unsigned(v);
    public static implicit operator Bound(uint v) => Unsigned(v);
    public static implicit operator Bound(ulong v) => Unsigned(v);
    public static implicit operator Bound(float v) => Floating(v);
    public static implicit operator Bound(double v) => Floating(v);
}

/// <summary>Experimental. Box construction options.</summary>
public sealed class BoxOptions
{
    public DType Dtype { get; set; } = DType.Float32;
}

/// <summary>Experimental. A bounded tensor observation or action space.</summary>
public sealed unsafe class Box : Space
{
    internal Box(NativeHandle handle) : base(handle) { }
    public Box(Bound low, Bound high, IReadOnlyList<long> shape, BoxOptions? options = null)
        : base(Create(low, high, shape, options)) { }
    private static NativeHandle Create(Bound low, Bound high, IReadOnlyList<long> shape, BoxOptions? options)
    {
        var dimensions = Copy(shape, nameof(shape));
        return NativeGate.Call(() =>
        {
            var init = Initializers.BoxOptions();
            init.dtype = (RLMeshDType)(options?.Dtype ?? DType.Float32);
            RLMeshSpace* output = null;
            fixed (long* data = dimensions)
                Status.Check(Native.rlmesh_box_new(low.NativeValue, high.NativeValue, data, (UIntPtr)dimensions.Length, &init, &output));
            return new NativeHandle((IntPtr)output, HandleKind.Space);
        });
    }
}

/// <summary>Experimental. Discrete construction options.</summary>
public sealed class DiscreteOptions
{
    public long Start { get; set; }
    public DType Dtype { get; set; } = DType.Int64;
}

/// <summary>Experimental. A finite integer observation or action space.</summary>
public sealed unsafe class Discrete : Space
{
    internal Discrete(NativeHandle handle) : base(handle) { }
    public Discrete(long n, DiscreteOptions? options = null) : base(NativeGate.Call(() =>
    {
        var init = Initializers.DiscreteOptions();
        init.start = options?.Start ?? 0;
        init.dtype = (RLMeshDType)(options?.Dtype ?? DType.Int64);
        RLMeshSpace* output = null;
        Status.Check(Native.rlmesh_discrete_new(n, &init, &output));
        return new NativeHandle((IntPtr)output, HandleKind.Space);
    })) { }
    public long N => NativeGate.Call(() => { using var call = Handle.Acquire(this); long n = 0; Status.Check(Native.rlmesh_discrete_n(call.Space, &n)); return n; });
    public long Start => NativeGate.Call(() => { using var call = Handle.Acquire(this); long start = 0; Status.Check(Native.rlmesh_discrete_start(call.Space, &start)); return start; });
}

/// <summary>Experimental. A tensor of zeros and ones.</summary>
public sealed unsafe class MultiBinary : Space
{
    internal MultiBinary(NativeHandle handle) : base(handle) { }
    public MultiBinary(long n) : this(new[] { n }) { }
    public MultiBinary(IReadOnlyList<long> shape) : base(Create(Copy(shape, nameof(shape)))) { }
    private static NativeHandle Create(long[] shape) => NativeGate.Call(() =>
    {
        RLMeshSpace* output = null;
        fixed (long* data = shape) Status.Check(Native.rlmesh_multi_binary_new(data, (UIntPtr)shape.Length, &output));
        return new NativeHandle((IntPtr)output, HandleKind.Space);
    });
}

/// <summary>Experimental. MultiDiscrete construction options.</summary>
public sealed class MultiDiscreteOptions
{
    public DType Dtype { get; set; } = DType.Int64;
}

/// <summary>Experimental. Several finite integers, each with its own count.</summary>
public sealed unsafe class MultiDiscrete : Space
{
    internal MultiDiscrete(NativeHandle handle) : base(handle) { }
    public MultiDiscrete(IReadOnlyList<long> nvec, MultiDiscreteOptions? options = null) : base(Create(Copy(nvec, nameof(nvec)), options)) { }
    private static NativeHandle Create(long[] nvec, MultiDiscreteOptions? options) => NativeGate.Call(() =>
    {
        RLMeshSpace* output = null;
        fixed (long* data = nvec)
            Status.Check(Native.rlmesh_multi_discrete_new(data, (UIntPtr)nvec.Length, (RLMeshDType)(options?.Dtype ?? DType.Int64), &output));
        return new NativeHandle((IntPtr)output, HandleKind.Space);
    });
    public IReadOnlyList<long> Nvec => NativeGate.Call(() =>
    {
        using var call = Handle.Acquire(this);
        UIntPtr length = default; Status.Check(Native.rlmesh_multi_discrete_nvec(call.Space, null, UIntPtr.Zero, &length));
        var nvec = new long[Utf8.Length(length)];
        fixed (long* data = nvec) Status.Check(Native.rlmesh_multi_discrete_nvec(call.Space, data, length, &length));
        return Array.AsReadOnly(nvec);
    });
}

/// <summary>Experimental. Text construction options.</summary>
public sealed class TextOptions
{
    public long MinLength { get; set; } = 1;
    /// <summary>The characters a value may use. Null sets no limit.</summary>
    public string? Charset { get; set; }
}

/// <summary>Experimental. A string of bounded length.</summary>
public sealed unsafe class Text : Space
{
    internal Text(NativeHandle handle) : base(handle) { }
    public Text(long maxLength, TextOptions? options = null) : base(NativeGate.Call(() =>
    {
        byte[]? charset = options?.Charset == null ? null : Utf8.Encode(options.Charset, true);
        RLMeshSpace* output = null;
        fixed (byte* data = charset) Status.Check(Native.rlmesh_text_new(maxLength, options?.MinLength ?? 1, (sbyte*)data, &output));
        return new NativeHandle((IntPtr)output, HandleKind.Space);
    })) { }
    private (long Min, long Max, string Charset) Limits() => NativeGate.Call(() =>
    {
        using var call = Handle.Acquire(this);
        long min = 0, max = 0; RLMeshStr charset = default;
        Status.Check(Native.rlmesh_text_limits(call.Space, &min, &max, &charset));
        return (min, max, Utf8.Borrowed(charset));
    });
    public long MinLength => Limits().Min;
    public long MaxLength => Limits().Max;
    public string Charset => Limits().Charset;
}
