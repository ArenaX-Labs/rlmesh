using System;
using RLMesh.Internal;
using RLMesh.Interop;

namespace RLMesh.Adapters;

/// <summary>Experimental. What an environment's observations and actions mean, published so a model with a spec can adapt to them.</summary>
public sealed unsafe class EnvTags
{
    internal readonly NativeHandle Handle;
    private EnvTags(RLMeshEnvTags* owned) { Handle = new((IntPtr)owned, HandleKind.EnvTags); }

    public static EnvTags FromJson(string payload)
    {
        byte[] text = Utf8.Encode(payload, true);
        return NativeGate.Call(() =>
        {
            RLMeshEnvTags* p = null;
            fixed (byte* data = text) Status.Check(Native.rlmesh_env_tags_from_json((sbyte*)data, &p));
            return new EnvTags(p);
        });
    }
    public static EnvTags FromDict(Metadata data)
    {
        Value value = Value.Dict(data);
        return NativeGate.Call(() =>
        {
            using var call = value.Handle.Acquire(value);
            RLMeshEnvTags* p = null; Status.Check(Native.rlmesh_env_tags_from_dict(call.Value, &p));
            return new EnvTags(p);
        });
    }
    /// <summary>The tags an environment's metadata carries, or null when it carries none.</summary>
    public static EnvTags? FromMetadata(Metadata metadata)
    {
        Value value = Value.Dict(metadata);
        return NativeGate.Call(() =>
        {
            using var call = value.Handle.Acquire(value);
            RLMeshEnvTags* p = null; Status.Check(Native.rlmesh_env_tags_from_metadata(call.Value, &p));
            return p == null ? null : new EnvTags(p);
        });
    }
    public string ToJson() => NativeGate.Call(() =>
    {
        using var call = Handle.Acquire(this);
        RLMeshBytes bytes = default; Status.Check(Native.rlmesh_env_tags_to_json(call.Tags, &bytes));
        return Utf8.OwnedText(bytes);
    });
    public Metadata ToDict() => NativeGate.Call(() =>
    {
        using var call = Handle.Acquire(this);
        RLMeshValue* p = null; Status.Check(Native.rlmesh_env_tags_to_dict(call.Tags, &p));
        return new Value(p).AsDict();
    });
    /// <summary>The metadata entry that publishes these tags.</summary>
    public Metadata ToMetadata() => NativeGate.Call(() =>
    {
        using var call = Handle.Acquire(this);
        RLMeshValue* p = null; Status.Check(Native.rlmesh_env_tags_to_metadata(call.Tags, &p));
        return new Value(p).AsDict();
    });
    public override string ToString() => ToJson();
}
