using System;
using System.Collections.Generic;
using System.Linq;
using RLMesh.Interop;

namespace RLMesh;

/// <summary>What a <see cref="Value"/> holds.</summary>
public enum ValueKind { None = 1, Bool, Int, Float, Text, Bytes, Tensor, List, Tuple, Dict }

/// <summary>
/// Anything an environment and its client exchange. Numbers, text, <c>float[]</c>, <c>long[]</c>, <c>byte[]</c>, tensors and
/// dictionaries convert to one by themselves. A value never changes.
/// </summary>
/// <remarks>Read a value as the kind it is. Any other read throws <see cref="InvalidCastException"/>.</remarks>
public sealed unsafe class Value : IEquatable<Value>
{
    internal readonly RLMeshValue* Pointer;
    private Value(RLMeshValue* owned) { Pointer = owned; }
    ~Value() => Native.rlmesh_value_free(Pointer);
    internal static Value Copy(RLMeshValue* borrowed) => new(Native.rlmesh_value_clone(borrowed));
    internal static Value Own(RLMeshValue* owned) => new(owned);

    /// <summary>A reference the library owns.</summary>
    internal RLMeshValue* Share() { var shared = Native.rlmesh_value_clone(Pointer); GC.KeepAlive(this); return shared; }

    /// <summary>No value, as Python's None.</summary>
    public static Value None { get; } = MakeNone();
    private static Value MakeNone() { RLMeshValue* p; Status.Check(Native.rlmesh_value_none(&p)); return new(p); }

    public static implicit operator Value(bool value) { RLMeshValue* p; Status.Check(Native.rlmesh_value_bool((byte)(value ? 1 : 0), &p)); return new(p); }
    public static implicit operator Value(long value) { RLMeshValue* p; Status.Check(Native.rlmesh_value_int(value, &p)); return new(p); }
    public static implicit operator Value(double value) { RLMeshValue* p; Status.Check(Native.rlmesh_value_float(value, &p)); return new(p); }
    public static implicit operator Value(string value)
    {
        byte[] text = Utf8.Data(value ?? throw new ArgumentNullException(nameof(value)));
        RLMeshValue* p;
        fixed (byte* data = text) Status.Check(Native.rlmesh_value_text(new() { data = (sbyte*)data, len = (UIntPtr)(text.Length - 1) }, &p));
        return new(p);
    }
    /// <summary>A one-dimensional tensor, for a <see cref="BoxSpace"/>.</summary>
    public static implicit operator Value(float[] value) => Tensor.From(value);
    /// <summary>A one-dimensional tensor, for a <see cref="MultiDiscreteSpace"/>.</summary>
    public static implicit operator Value(long[] value) => Tensor.From(value);
    /// <summary>A one-dimensional tensor, for a <see cref="MultiBinarySpace"/>. For raw bytes use <see cref="Bytes"/>.</summary>
    public static implicit operator Value(byte[] value) => Tensor.From(value);
    public static implicit operator Value(Tensor value) { RLMeshValue* p; Status.Check(Native.rlmesh_value_tensor(value.Pointer, &p)); GC.KeepAlive(value); return new(p); }
    public static implicit operator Value(Dictionary<string, Value> value)
    {
        using var pins = new Pins();
        var keys = new RLMeshStr[value.Count];
        var items = new IntPtr[value.Count];
        int i = 0;
        foreach (var pair in value)
        {
            byte[] key = Utf8.Data(pair.Key);
            keys[i] = new() { data = (sbyte*)pins.Add(key), len = (UIntPtr)(key.Length - 1) };
            items[i++] = (IntPtr)pair.Value.Pointer;
        }
        RLMeshValue* p;
        fixed (RLMeshStr* keyData = keys)
        fixed (IntPtr* itemData = items)
            Status.Check(Native.rlmesh_value_dict(keyData, (RLMeshValue**)itemData, (UIntPtr)items.Length, &p));
        GC.KeepAlive(value);
        return new(p);
    }

    /// <summary>Raw bytes. For an image or other array, use a <see cref="RLMesh.Tensor"/>.</summary>
    public static Value Bytes(byte[] data) { RLMeshValue* p; fixed (byte* bytes = data) Status.Check(Native.rlmesh_value_bytes(bytes, (UIntPtr)data.Length, &p)); return new(p); }
    public static Value List(params Value[] items) => Sequence(items, tuple: false);
    /// <summary>A value of a <see cref="TupleSpace"/>.</summary>
    public static Value Tuple(params Value[] items) => Sequence(items, tuple: true);
    private static Value Sequence(Value[] items, bool tuple)
    {
        RLMeshValue* p;
        fixed (IntPtr* data = items.Select(item => (IntPtr)item.Pointer).ToArray())
            Status.Check(tuple ? Native.rlmesh_value_tuple((RLMeshValue**)data, (UIntPtr)items.Length, &p) : Native.rlmesh_value_list((RLMeshValue**)data, (UIntPtr)items.Length, &p));
        GC.KeepAlive(items);
        return new(p);
    }

    public ValueKind Kind { get { var kind = (ValueKind)Native.rlmesh_value_kind(Pointer); GC.KeepAlive(this); return kind; } }

    public bool AsBool() { bool value; Status.Check(Native.rlmesh_value_as_bool(Pointer, &value)); GC.KeepAlive(this); return value; }
    /// <summary>The integer, such as an action of a <see cref="DiscreteSpace"/>.</summary>
    public long AsInt() { long value; Status.Check(Native.rlmesh_value_as_int(Pointer, &value)); GC.KeepAlive(this); return value; }
    public double AsFloat() { double value; Status.Check(Native.rlmesh_value_as_float(Pointer, &value)); GC.KeepAlive(this); return value; }
    public string AsText() { RLMeshStr value; Status.Check(Native.rlmesh_value_as_text(Pointer, &value)); string text = Utf8.Decode(value); GC.KeepAlive(this); return text; }
    public byte[] AsBytes()
    {
        byte* data; UIntPtr length;
        Status.Check(Native.rlmesh_value_as_bytes(Pointer, &data, &length));
        var bytes = new ReadOnlySpan<byte>(data, checked((int)length)).ToArray();
        GC.KeepAlive(this);
        return bytes;
    }
    public Tensor AsTensor() { RLMeshTensor* tensor; Status.Check(Native.rlmesh_value_as_tensor(Pointer, &tensor)); GC.KeepAlive(this); return new(tensor); }
    /// <summary>
    /// The numbers of a tensor in row-major order, such as an action of a <see cref="BoxSpace"/> as <c>float</c>. Also the numbers of
    /// a list, such as a reset option Python wrote as <c>[1, 2]</c>.
    /// </summary>
    /// <typeparam name="T">The tensor's element type. A list converts to any type that holds its numbers.</typeparam>
    public T[] AsArray<T>() where T : unmanaged
    {
        if (Kind is not (ValueKind.List or ValueKind.Tuple)) return AsTensor().ToArray<T>();
        return AsList().Select(item => (T)Convert.ChangeType(item.Kind == ValueKind.Float && default(T) is float or double ? item.AsFloat() : item.AsInt(), typeof(T))).ToArray();
    }
    /// <summary>The items of a list or a tuple.</summary>
    public IReadOnlyList<Value> AsList()
    {
        if (Kind is not (ValueKind.List or ValueKind.Tuple)) throw new InvalidCastException($"the value is a {Kind}, not a List or Tuple");
        var items = new Value[Length()];
        for (int i = 0; i < items.Length; i++) { RLMeshValue* item; Status.Check(Native.rlmesh_value_get(Pointer, (UIntPtr)i, &item)); items[i] = Copy(item); }
        GC.KeepAlive(this);
        return items;
    }
    public Dictionary<string, Value> AsDict()
    {
        if (Kind != ValueKind.Dict) throw new InvalidCastException($"the value is a {Kind}, not a Dict");
        int count = Length();
        var items = new Dictionary<string, Value>(count);
        for (int i = 0; i < count; i++)
        {
            RLMeshStr key; RLMeshValue* item;
            Status.Check(Native.rlmesh_value_dict_key_at(Pointer, (UIntPtr)i, &key));
            Status.Check(Native.rlmesh_value_dict_value_at(Pointer, (UIntPtr)i, &item));
            items.Add(Utf8.Decode(key), Copy(item));
        }
        GC.KeepAlive(this);
        return items;
    }
    private int Length() { UIntPtr length; Status.Check(Native.rlmesh_value_len(Pointer, &length)); return checked((int)length); }

    /// <summary>Whether both hold the same kind and content. The integer 1 does not equal the float 1.0.</summary>
    public bool Equals(Value? other)
    {
        if (other is null) return false;
        bool equal = Native.rlmesh_value_equals(Pointer, other.Pointer) != 0;
        GC.KeepAlive(this); GC.KeepAlive(other);
        return equal;
    }
    public override bool Equals(object? obj) => obj is Value other && Equals(other);
    public override int GetHashCode() => (int)Kind;
    public static bool operator ==(Value? left, Value? right) => left is null ? right is null : left.Equals(right);
    public static bool operator !=(Value? left, Value? right) => !(left == right);
}
