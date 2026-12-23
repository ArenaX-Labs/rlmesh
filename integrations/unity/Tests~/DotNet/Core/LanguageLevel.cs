using System;
using RLMesh;

/// <summary>Unity compiles C# 9 with no IsExternalInit of its own, so this must compile with none defined here.</summary>
internal static class LanguageLevel
{
    internal static EnvServerOptions Options() => new EnvServerOptions { CloseTimeout = TimeSpan.FromSeconds(1) } with { Protection = Protection.Encrypted };
}
