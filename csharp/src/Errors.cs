using System;

namespace RLMesh;

/// <summary>A failure inside RLMesh, or one an environment reported while its server stopped.</summary>
public class RLMeshException : Exception
{
    public RLMeshException(string message, Exception? innerException = null) : base(message, innerException) { }

    /// <summary>What kind of failure it was, such as "INTERNAL" or "TIMEOUT". Null when RLMesh gave none.</summary>
    public string? Code { get; internal set; }
}

/// <summary>Throw it from an environment to fail one call and let the client reset and go on.</summary>
public class RecoverableEnvironmentException : RLMeshException
{
    public RecoverableEnvironmentException(string message, Exception? innerException = null) : base(message, innerException) { }
}
