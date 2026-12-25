using System;
using System.Collections.Generic;
using System.IO;
using System.Net.Sockets;
using System.Runtime.InteropServices;
using System.Text;
using AOT;

namespace RLMesh.Interop;

/// <summary>What the native server calls. No exception may leave one of these.</summary>
internal static unsafe class Callbacks
{
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate RLMeshStatus ResetFn(IntPtr env, long* seed, RLMeshValue* options, RLMeshValue** observation, RLMeshValue** info);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate RLMeshStatus StepFn(IntPtr env, RLMeshValue* action, RLMeshValue** observation, double* reward, byte* terminated, byte* truncated, RLMeshValue** info);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate RLMeshStatus PlanFn(IntPtr env, RLMeshValue** actions, UIntPtr count);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate RLMeshStatus RenderFn(IntPtr env, RLMeshValue** frame);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate RLMeshStatus CloseFn(IntPtr env);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate RLMeshStatus WarnFn(IntPtr data, RLMeshWarningCategory category, sbyte* message);

    // The library keeps the pointers, so the delegates must live as long as the process.
    private static readonly ResetFn ResetDelegate = Reset;
    private static readonly StepFn StepDelegate = Step;
    private static readonly PlanFn PlanDelegate = Plan;
    private static readonly RenderFn RenderDelegate = Render;
    private static readonly CloseFn CloseDelegate = Close;
    private static readonly WarnFn WarnDelegate = Warn;
    private static Action<string>? warnings;
    private static readonly Dictionary<string, Value> NoOptions = new();

    internal static RLMeshEnvVtable Table => new()
    {
        struct_size = (UIntPtr)sizeof(RLMeshEnvVtable),
        reset = Marshal.GetFunctionPointerForDelegate(ResetDelegate),
        step = Marshal.GetFunctionPointerForDelegate(StepDelegate),
        plan = Marshal.GetFunctionPointerForDelegate(PlanDelegate),
        render = Marshal.GetFunctionPointerForDelegate(RenderDelegate),
        close = Marshal.GetFunctionPointerForDelegate(CloseDelegate),
    };

    /// <summary>The environment whose call this thread runs. Waiting here for its server to stop would wait for itself.</summary>
    internal static Env? Running => called ?? Lent;
    /// <summary>The same on a thread of the host that runs the call while RLMesh's thread waits for it.</summary>
    [ThreadStatic] internal static Env? Lent;
    [ThreadStatic] private static Env? called;
    internal static bool Inside => Running != null;
    /// <summary>Whether RLMesh made the call this thread runs, so that telling its server to stop returns at once.</summary>
    internal static bool CalledHere => called != null;

    private static Env Target(IntPtr env) => (Env)GCHandle.FromIntPtr(env).Target!;

    [MonoPInvokeCallback(typeof(ResetFn))]
    private static RLMeshStatus Reset(IntPtr env, long* seed, RLMeshValue* options, RLMeshValue** observation, RLMeshValue** info)
    {
        var target = called = Target(env);
        try
        {
            ResetResult result;
            try { result = target.Reset(seed == null ? null : *seed, options == null ? NoOptions : Value.Copy(options).AsDict()); }
            finally { target.Stopping?.PassOn(); }
            Write(result.Observation, result.Info, observation, info);
            return RLMeshStatus.RLMESH_OK;
        }
        catch (Exception error) { return Fail(error); }
        finally { called = null; }
    }

    [MonoPInvokeCallback(typeof(StepFn))]
    private static RLMeshStatus Step(IntPtr env, RLMeshValue* action, RLMeshValue** observation, double* reward, byte* terminated, byte* truncated, RLMeshValue** info)
    {
        var target = called = Target(env);
        try
        {
            StepResult result;
            try { result = target.Step(action == null ? Value.None : Value.Copy(action)); }
            finally { target.Stopping?.PassOn(); }
            Write(result.Observation, result.Info, observation, info);
            *reward = result.Reward;
            *terminated = (byte)(result.Terminated ? 1 : 0);
            *truncated = (byte)(result.Truncated ? 1 : 0);
            return RLMeshStatus.RLMESH_OK;
        }
        catch (Exception error) { return Fail(error); }
        finally { called = null; }
    }

    [MonoPInvokeCallback(typeof(PlanFn))]
    private static RLMeshStatus Plan(IntPtr env, RLMeshValue** actions, UIntPtr count)
    {
        var target = called = Target(env);
        try
        {
            var plan = new Value[(int)count];
            for (int i = 0; i < plan.Length; i++) plan[i] = Value.Copy(actions[i]);
            try { target.Plan(plan); }
            finally { target.Stopping?.PassOn(); }
            return RLMeshStatus.RLMESH_OK;
        }
        catch (Exception error) { return Fail(error); }
        finally { called = null; }
    }

    [MonoPInvokeCallback(typeof(RenderFn))]
    private static RLMeshStatus Render(IntPtr env, RLMeshValue** frame)
    {
        var target = called = Target(env);
        try
        {
            Value? frameNow;
            try { frameNow = target.Render(); }
            finally { target.Stopping?.PassOn(); }
            if (frameNow is { } image) *frame = image.Share();
            return RLMeshStatus.RLMESH_OK;
        }
        catch (Exception error) { return Fail(error); }
        finally { called = null; }
    }

    [MonoPInvokeCallback(typeof(CloseFn))]
    private static RLMeshStatus Close(IntPtr env)
    {
        var target = called = Target(env);
        try { target.Close(); return RLMeshStatus.RLMESH_OK; }
        catch (Exception error) { return Fail(error); }
        finally { called = null; }
    }

    /// <summary>Sends the library's warnings somewhere else than to stderr. Null sends them back there, and must come before an unload.</summary>
    internal static void SendWarningsTo(Action<string>? sink)
    {
        warnings = sink ?? warnings;
        Status.Check(Native.rlmesh_set_warning_handler(sink == null ? IntPtr.Zero : Marshal.GetFunctionPointerForDelegate(WarnDelegate), null, IntPtr.Zero));
    }

    [MonoPInvokeCallback(typeof(WarnFn))]
    private static RLMeshStatus Warn(IntPtr data, RLMeshWarningCategory category, sbyte* message)
    {
        try { warnings?.Invoke(Utf8.Decode(message)!); } catch { /* A warning must not fail the call that gives it. */ }
        return RLMeshStatus.RLMESH_OK;
    }

    private static void Write(Value? observation, Dictionary<string, Value>? info, RLMeshValue** observationOut, RLMeshValue** infoOut)
    {
        if (observation is null) throw new InvalidOperationException("the environment returned no observation");
        *observationOut = observation.Share();
        if (info is { Count: > 0 }) *infoOut = ((Value)info).Share();
    }

    private static RLMeshStatus Fail(Exception error)
    {
        try
        {
            var (cls, known) = Classify(error);
            string text;
            try { text = error.Message; } catch { text = "its message could not be read"; }
            // The class tells the client only the known type. Any other is named, so a bug does not read as a refusal.
            if (error.GetType() != known) text = error.GetType().Name + ": " + text;
            fixed (byte* message = Encoding.UTF8.GetBytes(text.Replace('\0', '\uFFFD') + "\0"))
                Native.rlmesh_callback_set_error_class(cls, (sbyte*)message);
        }
        catch { /* The library then reports the status alone. */ }
        return RLMeshStatus.RLMESH_ERR_ENVIRONMENT;
    }

    private static (RLMeshErrorClass, Type) Classify(Exception error) => error switch
    {
        RecoverableEnvironmentException => (RLMeshErrorClass.RLMESH_ERROR_CLASS_RECOVERABLE_ENVIRONMENT_EXCEPTION, typeof(RecoverableEnvironmentException)),
        ArgumentException => (RLMeshErrorClass.RLMESH_ERROR_CLASS_VALUE_ERROR, typeof(ArgumentException)),
        InvalidCastException => (RLMeshErrorClass.RLMESH_ERROR_CLASS_TYPE_ERROR, typeof(InvalidCastException)),
        InvalidOperationException => (RLMeshErrorClass.RLMESH_ERROR_CLASS_RUNTIME_ERROR, typeof(InvalidOperationException)),
        TimeoutException => (RLMeshErrorClass.RLMESH_ERROR_CLASS_TIMEOUT_ERROR, typeof(TimeoutException)),
        SocketException => (RLMeshErrorClass.RLMESH_ERROR_CLASS_CONNECTION_ERROR, typeof(SocketException)),
        IOException => (RLMeshErrorClass.RLMESH_ERROR_CLASS_OS_ERROR, typeof(IOException)),
        _ => (RLMeshErrorClass.RLMESH_ERROR_CLASS_ENVIRONMENT_EXCEPTION, typeof(RLMeshException)),
    };
}
