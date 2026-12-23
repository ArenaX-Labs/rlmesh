using System;

namespace RLMesh.Interop;

internal static unsafe partial class Native
{
    internal const uint AbiVersion = 7;

    // Runs before the first native call, so a mismatched library is refused before it can misread a struct.
    static Native()
    {
        var info = new RLMeshBuildInfo { struct_size = (UIntPtr)sizeof(RLMeshBuildInfo) };
        uint abi = rlmesh_abi_version();
        if (abi != AbiVersion) throw new InvalidOperationException($"the rlmesh_capi library has ABI {abi}, and RLMesh {PackageVersion} needs ABI {AbiVersion}");
        rlmesh_build_info(&info);
        string? version = Utf8.Decode(info.version);
        if (version != PackageVersion) throw new InvalidOperationException($"the rlmesh_capi library is version {version}, and RLMesh is version {PackageVersion}");
    }
}
