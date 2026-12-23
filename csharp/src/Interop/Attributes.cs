using System;

namespace AOT
{
    // IL2CPP finds the attribute by name.
    [AttributeUsage(AttributeTargets.Method)]
    internal sealed class MonoPInvokeCallbackAttribute : Attribute
    {
        internal MonoPInvokeCallbackAttribute(Type delegateType) { }
    }
}

#if NETSTANDARD
namespace System.Runtime.CompilerServices
{
    // The compiler needs it for init properties, and netstandard2.1 has none.
    internal static class IsExternalInit { }
}
#endif
