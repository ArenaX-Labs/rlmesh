using System;

namespace RLMesh;

/// <summary>A failure inside RLMesh, or one an environment reported while its server stopped.</summary>
public class RLMeshException : Exception
{
    public RLMeshException(string message, Exception? innerException = null) : base(message, innerException) { }

    /// <summary>What kind of failure it was, such as "INTERNAL" or "TIMEOUT". Null when RLMesh gave none.</summary>
    public string? Code { get; internal set; }
}

/// <summary>Throw it from an environment to tell the client that a reset will put things right: Python reads it as <c>error.is_recoverable</c>.</summary>
public class RecoverableEnvironmentException : RLMeshException
{
    public RecoverableEnvironmentException(string message, Exception? innerException = null) : base(message, innerException) { }
}
