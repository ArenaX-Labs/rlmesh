using System;
using System.Collections;
using System.Collections.Generic;
using RLMesh.Internal;
using RLMesh.Interop;

namespace RLMesh.Spaces;

/// <summary>Experimental. Child spaces in a fixed order. With <c>using System;</c>, write <c>RLMesh.Spaces.Tuple</c>.</summary>
public sealed unsafe class Tuple : Space, IReadOnlyList<Space>
{
    private readonly Space[] children;
    public Tuple(IEnumerable<Space> spaces) : this(Create(spaces)) { }
    internal Tuple(NativeHandle handle) : base(handle)
    {
        try
        {
            children = NativeGate.Call(() =>
            {
                using var call = handle.Acquire(this);
                UIntPtr count = default; Status.Check(Native.rlmesh_tuple_len(call.Space, &count));
                var read = new Space[Utf8.Length(count)];
                for (int i = 0; i < read.Length; i++)
                {
                    RLMeshSpace* child = null; Status.Check(Native.rlmesh_tuple_get(call.Space, (UIntPtr)i, &child));
                    read[i] = Wrap(child);
                }
                return read;
            });
        }
        catch { handle.CloseOwner(0, true); throw; }
    }
    private static NativeHandle Create(IEnumerable<Space> spaces)
    {
        if (spaces == null) throw new ArgumentNullException(nameof(spaces));
        var items = new List<Space>(spaces);
        return NativeGate.Call(() =>
        {
            var borrows = new List<HandleLease>(items.Count);
            try
            {
                var specs = new IntPtr[items.Count];
                for (int i = 0; i < specs.Length; i++)
                {
                    if (items[i] == null) throw new ArgumentNullException(nameof(spaces));
                    var borrow = items[i].Handle.Acquire(items[i]); borrows.Add(borrow);
                    specs[i] = (IntPtr)Native.rlmesh_space_spec(borrow.Space);
                }
                RLMeshSpace* output = null;
                fixed (IntPtr* data = specs) Status.Check(Native.rlmesh_tuple_new((RLMeshSpaceSpec**)data, (UIntPtr)specs.Length, &output));
                return new NativeHandle((IntPtr)output, HandleKind.Space);
            }
            finally { foreach (var borrow in borrows) borrow.Dispose(); }
        });
    }
    public int Count => children.Length;
    public Space this[int index] => index >= 0 && index < children.Length ? children[index] : throw new ArgumentOutOfRangeException(nameof(index));
    public IEnumerator<Space> GetEnumerator() => ((IEnumerable<Space>)children).GetEnumerator();
    IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();
}
