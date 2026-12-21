using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using RLMesh.Interop;

namespace RLMesh;

/// <summary>The type of a tensor's numbers.</summary>
public enum DType { Bool = 1, UInt8, UInt16, UInt32, UInt64, Int8, Int16, Int32, Int64, Float16, Float32, Float64 }

/// <summary>An array of numbers with a shape, such as an image. A tensor never changes.</summary>
public sealed unsafe class Tensor
{
    internal readonly RLMeshTensor* Pointer;
    // Told to the collector, which cannot see native memory and would let frames pile up.
    private readonly long pressure;

    internal Tensor(RLMeshTensor* owned) { Pointer = owned; }

    /// <summary>Copies raw little-endian bytes in row-major order. <see cref="From{T}"/> is simpler for an array of numbers.</summary>
    /// <exception cref="ArgumentException">The bytes do not fill the shape.</exception>
    public Tensor(ReadOnlySpan<byte> data, IReadOnlyList<int> shape, DType dtype)
    {
        var sizes = shape.Select(size => (UIntPtr)checked((uint)size)).ToArray();
        RLMeshTensor* tensor;
        fixed (byte* bytes = data)
        fixed (UIntPtr* dimensions = sizes)
            Status.Check(Native.rlmesh_tensor_new(bytes, (UIntPtr)data.Length, dimensions, (UIntPtr)sizes.Length, (RLMeshDType)dtype, &tensor));
        Pointer = tensor;
        pressure = data.Length;
        if (pressure > 0) GC.AddMemoryPressure(pressure);
    }
    ~Tensor()
    {
        if (Pointer != null) Native.rlmesh_tensor_free(Pointer);
        if (pressure > 0) GC.RemoveMemoryPressure(pressure);
    }

    /// <summary>Copies numbers in row-major order: <c>Tensor.From(pixels, 64, 64, 3)</c>.</summary>
    /// <param name="data">The numbers. Their C# type sets <see cref="DType"/>.</param>
    /// <param name="shape">The size of each dimension. Leave it out for one dimension.</param>
    /// <exception cref="ArgumentException">The numbers do not fill the shape.</exception>
    public static Tensor From<T>(T[] data, params int[] shape) where T : unmanaged =>
        new(MemoryMarshal.AsBytes(data.AsSpan()), shape.Length == 0 ? new[] { data.Length } : shape, DTypeOf<T>());

    public IReadOnlyList<int> Shape
    {
        get
        {
            UIntPtr length;
            Status.Check(Native.rlmesh_tensor_shape(Pointer, null, UIntPtr.Zero, &length));
            var sizes = new UIntPtr[(int)length];
            fixed (UIntPtr* data = sizes) Status.Check(Native.rlmesh_tensor_shape(Pointer, data, length, &length));
            GC.KeepAlive(this);
            return sizes.Select(size => checked((int)size)).ToArray();
        }
    }
    public DType DType { get { var dtype = (DType)Native.rlmesh_tensor_dtype(Pointer); GC.KeepAlive(this); return dtype; } }

    /// <summary>Copies the numbers out in row-major order.</summary>
    /// <typeparam name="T">The C# type of <see cref="DType"/>, such as <c>float</c> for Float32.</typeparam>
    /// <exception cref="InvalidCastException">The tensor holds another type.</exception>
    public T[] ToArray<T>() where T : unmanaged
    {
        if (DTypeOf<T>() != DType) throw new InvalidCastException($"the tensor holds {DType}, not {DTypeOf<T>()}");
        var data = new T[Shape.Aggregate(1, (total, size) => checked(total * size))];
        RLMeshBytes bytes;
        Status.Check(Native.rlmesh_tensor_tobytes(Pointer, &bytes));
        new ReadOnlySpan<byte>(bytes.data, checked((int)bytes.len)).CopyTo(MemoryMarshal.AsBytes(data.AsSpan()));
        Native.rlmesh_bytes_free(bytes);
        GC.KeepAlive(this);
        return data;
    }

    private static DType DTypeOf<T>() => default(T) switch
    {
        bool => DType.Bool, byte => DType.UInt8, ushort => DType.UInt16, uint => DType.UInt32, ulong => DType.UInt64,
        sbyte => DType.Int8, short => DType.Int16, int => DType.Int32, long => DType.Int64,
#if NET
        Half => DType.Float16,
#endif
        float => DType.Float32, double => DType.Float64,
        _ => throw new ArgumentException($"a tensor cannot hold {typeof(T).Name}"),
    };
}
