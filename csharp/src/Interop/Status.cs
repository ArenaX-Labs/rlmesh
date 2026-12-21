using System;
using System.IO;

namespace RLMesh.Interop;

internal static unsafe class Status
{
    internal static void Check(RLMeshStatus status)
    {
        if (status == RLMeshStatus.RLMESH_OK) return;
        string text = Utf8.Decode(Native.rlmesh_last_error_text()) ?? status.ToString();
        string? code = Utf8.Decode(Native.rlmesh_last_error_code_str());
        throw Native.rlmesh_last_error_class() switch
        {
            RLMeshErrorClass.RLMESH_ERROR_CLASS_VALUE_ERROR or RLMeshErrorClass.RLMESH_ERROR_CLASS_ADAPTER_RESOLUTION_ERROR => new ArgumentException(text),
            RLMeshErrorClass.RLMESH_ERROR_CLASS_TYPE_ERROR => new InvalidCastException(text),
            RLMeshErrorClass.RLMESH_ERROR_CLASS_RUNTIME_ERROR => new InvalidOperationException(text),
            RLMeshErrorClass.RLMESH_ERROR_CLASS_OS_ERROR or RLMeshErrorClass.RLMESH_ERROR_CLASS_CONNECTION_ERROR => new IOException(text),
            RLMeshErrorClass.RLMESH_ERROR_CLASS_TIMEOUT_ERROR => new TimeoutException(text),
            RLMeshErrorClass.RLMESH_ERROR_CLASS_KEYBOARD_INTERRUPT => new OperationCanceledException(text),
            RLMeshErrorClass.RLMESH_ERROR_CLASS_RECOVERABLE_ENVIRONMENT_EXCEPTION => new RecoverableEnvironmentException(text) { Code = code },
            _ => new RLMeshException(text) { Code = code },
        };
    }
}
