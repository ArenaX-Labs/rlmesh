using System;
using System.Collections.Generic;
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

/// <summary>Arrays pinned for one native call.</summary>
internal sealed class Pins : IDisposable
{
    private readonly List<GCHandle> pins = new();
    internal IntPtr Add(Array array)
    {
        pins.Add(GCHandle.Alloc(array, GCHandleType.Pinned));
        return pins[^1].AddrOfPinnedObject();
    }
    public void Dispose() { foreach (var pin in pins) pin.Free(); }
}
