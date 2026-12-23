using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;

namespace RLMesh.Interop;

internal static unsafe class Utf8
{
    private static readonly UTF8Encoding Strict = new(false, throwOnInvalidBytes: true);

    internal delegate RLMeshStatus Read(RLMeshBytes* bytes);

    /// <summary>NUL-terminated text for the library. Null stays null.</summary>
    internal static byte[]? Encode(string? text)
    {
        if (text == null) return null;
        if (text.IndexOf('\0') >= 0) throw new ArgumentException("the text contains a NUL character");
        return Data(text);
    }
    /// <summary>Text the library takes with a length. The extra NUL gives an empty text an address.</summary>
    internal static byte[] Data(string text) => Strict.GetBytes(text + "\0");

    internal static string? Decode(sbyte* text) => Marshal.PtrToStringUTF8((IntPtr)text);
    internal static string Decode(RLMeshStr text) => Encoding.UTF8.GetString((byte*)text.data, checked((int)text.len));

    /// <summary>Reads text the library hands over.</summary>
    internal static string Take(Read read)
    {
        RLMeshBytes bytes = default;
        Status.Check(read(&bytes));
        try { return Encoding.UTF8.GetString(bytes.data, checked((int)bytes.len)); }
        finally { Native.rlmesh_bytes_free(bytes); }
    }
}

/// <summary>Arrays, texts and structs that stay in place for one native call.</summary>
internal sealed unsafe class Pins : IDisposable
{
    private readonly List<GCHandle> pins = new();
    internal IntPtr Add(Array array)
    {
        pins.Add(GCHandle.Alloc(array, GCHandleType.Pinned));
        return pins[^1].AddrOfPinnedObject();
    }
    internal IntPtr Struct<T>(T value) where T : unmanaged => Add(new[] { value });
    internal IntPtr Structs<T>(IEnumerable<T> values) where T : unmanaged => Add(values.Select(Struct).Append(IntPtr.Zero).ToArray());
    internal UIntPtr Size<T>() where T : unmanaged => (UIntPtr)sizeof(T);
    internal byte Flag(bool value) => (byte)(value ? 1 : 0);
    internal sbyte* Text(string? text) => text == null ? null : (sbyte*)Add(Utf8.Encode(text)!);
    /// <summary>An empty list keeps an address, since null means that there is none.</summary>
    internal sbyte** Texts(IReadOnlyList<string>? texts) => texts == null ? null : (sbyte**)Add(texts.Select(text => (IntPtr)Text(text)).Append(IntPtr.Zero).ToArray());
    internal double* Numbers(IReadOnlyList<double>? numbers) => numbers == null ? null : (double*)Add(numbers.Append(0).ToArray());
    internal double* Range((double Low, double High)? range) => range is var (low, high) ? Numbers(new[] { low, high }) : null;
    internal UIntPtr Length<T>(IReadOnlyList<T>? items) => (UIntPtr)(items?.Count ?? 0);
    internal RLMeshNode Node<T>(RLMeshNodeKind kind, T value) where T : unmanaged => new() { kind = kind, value = (void*)Struct(value) };
    internal RLMeshNode Node(RLMeshNodeKind kind, IEnumerable<RLMeshNodeEntry> entries) => new() { kind = kind, value = (void*)Add(entries.Append(default).ToArray()) };
    public void Dispose() { foreach (var pin in pins) pin.Free(); }
}
