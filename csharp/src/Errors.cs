using System;
using System.IO;

namespace RLMesh;

/// <summary>Experimental. An invalid argument.</summary>
public class ValueError : ArgumentException
{
    public ValueError(string message) : base(message) { }
    public ValueError(string message, Exception? innerException) : base(message, innerException) { }
}
/// <summary>Experimental. A value of the wrong type.</summary>
public class TypeError : InvalidCastException
{
    public TypeError(string message) : base(message) { }
    public TypeError(string message, Exception? innerException) : base(message, innerException) { }
}
/// <summary>Experimental. An operation refused by the runtime.</summary>
public class RuntimeError : InvalidOperationException
{
    public RuntimeError(string message) : base(message) { }
    public RuntimeError(string message, Exception? innerException) : base(message, innerException) { }
}
/// <summary>Experimental. A failure reported by RLMesh.</summary>
public class RLMeshException : RuntimeError
{
    public RLMeshException(string message) : base(message) { }
    public RLMeshException(string message, Exception? innerException) : base(message, innerException) { }
}
/// <summary>Experimental. An invalid protocol exchange.</summary>
public class ProtocolException : RLMeshException
{
    public ProtocolException(string message) : base(message) { }
    public ProtocolException(string message, Exception? innerException) : base(message, innerException) { }
}
/// <summary>Experimental. What kind of failure an environment reported.</summary>
public enum ErrorCode
{
    Unspecified = 0, Timeout = 1, InvalidAction = 2, NotReady = 3, Busy = 4, Unsupported = 5,
    Internal = 10, Crashed = 11, Cancelled = 12, Closed = 13,
}
/// <summary>Experimental. What kind of failure a model reported.</summary>
public enum ModelErrorCode
{
    Unspecified = 0, InvalidRequest = 2, NotConfigured = 3, Busy = 4, Unsupported = 5,
    Internal = 10, Cancelled = 12, Closed = 13,
}
/// <summary>Experimental. An environment failure. One you throw has the code <see cref="ErrorCode.Internal"/>.</summary>
public class EnvironmentException : RLMeshException
{
    internal const string AuthoredPrefix = "[INTERNAL] ";
    public ErrorCode Code { get; }
    public bool IsRecoverable => this is RecoverableEnvironmentException;
    public EnvironmentException(string message) : this(message, (Exception?)null) { }
    public EnvironmentException(string message, Exception? innerException) : base(AuthoredPrefix + message, innerException) { RawMessage = message; Code = ErrorCode.Internal; }
    internal string RawMessage { get; }
    internal EnvironmentException(string formatted, string raw, ErrorCode code) : base(formatted) { RawMessage = raw; Code = code; }
}
/// <summary>Experimental. An environment failure permitting another reset.</summary>
public class RecoverableEnvironmentException : EnvironmentException
{
    internal RecoverableEnvironmentException(string formatted, string raw, ErrorCode code) : base(formatted, raw, code) { }
    public RecoverableEnvironmentException(string message) : base(message) { }
    public RecoverableEnvironmentException(string message, Exception? innerException) : base(message, innerException) { }
}
/// <summary>Experimental. A model failure. One you throw has the code <see cref="ModelErrorCode.Internal"/>.</summary>
public class ModelException : RLMeshException
{
    public ModelErrorCode Code { get; }
    public bool IsRecoverable { get; }
    public ModelException(string message, bool isRecoverable = false) : this(message, null, isRecoverable) { }
    public ModelException(string message, Exception? innerException, bool isRecoverable = false) : base(EnvironmentException.AuthoredPrefix + message, innerException)
    { RawMessage = message; Code = ModelErrorCode.Internal; IsRecoverable = isRecoverable; }
    internal string RawMessage { get; }
    internal ModelException(string formatted, string raw, ModelErrorCode code, bool isRecoverable) : base(formatted) { RawMessage = raw; Code = code; IsRecoverable = isRecoverable; }
}
/// <summary>Experimental. The adapters cannot bridge an environment and a model.</summary>
public class AdapterResolutionError : ValueError
{
    public AdapterResolutionError(string message) : base(message) { }
    public AdapterResolutionError(string message, Exception? innerException) : base(message, innerException) { }
}
/// <summary>Experimental. An operating system failure.</summary>
public class OSError : IOException
{
    public OSError(string message) : base(message) { }
    public OSError(string message, Exception? innerException) : base(message, innerException) { }
}
/// <summary>Experimental. A transport connection failure.</summary>
public class ConnectionError : OSError
{
    public ConnectionError(string message) : base(message) { }
    public ConnectionError(string message, Exception? innerException) : base(message, innerException) { }
}
/// <summary>Experimental. An operation exceeded its deadline.</summary>
public class TimeoutError : OSError
{
    public TimeoutError(string message) : base(message) { }
    public TimeoutError(string message, Exception? innerException) : base(message, innerException) { }
}
