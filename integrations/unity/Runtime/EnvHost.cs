using System;
using System.Collections.Generic;
using RLMesh.Interop;
using UnityEngine;

namespace RLMesh.Unity
{
    /// <summary>A hidden object that serves the enabled components and runs their calls once a frame.</summary>
    internal sealed class EnvHost : MonoBehaviour
    {
        private static EnvHost host;
        private readonly List<EnvBehaviour> served = new List<EnvBehaviour>(), arriving = new List<EnvBehaviour>(), leaving = new List<EnvBehaviour>();

        /// <summary>Serves a component once a whole frame has passed, so that its Start has run.</summary>
        internal static void Add(EnvBehaviour env)
        {
            MainThread.Claim();
            if (host == null)
            {
                var holder = new GameObject("RLMesh") { hideFlags = HideFlags.HideInHierarchy };
                DontDestroyOnLoad(holder);
                holder.AddComponent<EnvHost>();
            }
            host.arriving.Add(env);
        }
        internal static void Remove(EnvBehaviour env)
        {
            if (host == null) return;
            host.served.Remove(env);
            host.arriving.Remove(env);
        }
        /// <summary>Looks out for the end of a server that a step stopped.</summary>
        internal static void Watch(EnvBehaviour env) { if (host != null) host.leaving.Add(env); }

        // Reloading scripts keeps this object but not the static field.
        private void OnEnable()
        {
            if (host != null && host != this) { Destroy(gameObject); return; }
            host = this;
            SendWarningsTo(Debug.LogWarning);
        }

        private void Update()
        {
            leaving.RemoveAll(env => env.Finished());
            foreach (var env in served.ToArray()) if (env != null && env.isActiveAndEnabled) env.Poll();
            MainThread.Pump();
            served.AddRange(arriving);
            arriving.Clear();
        }

        // A server that a step stopped may still need the main thread when the game or the scripts go away.
        private void OnDisable()
        {
            if (host != this) return;
            if (!MainThread.PumpUntilDone(() => EnvServer.ShutdownAll(MainThread.StopTimeout), MainThread.StopTimeout))
                Debug.LogError("RLMesh could not stop every server. An environment call has not returned.");
            leaving.RemoveAll(env => env.Finished());
            SendWarningsTo(null);
            host = null;
        }

        private static void SendWarningsTo(Action<string> sink)
        {
            try { Callbacks.SendWarningsTo(sink); }
            catch (TypeInitializationException) { /* The library is missing. A component that needs it reports that. */ }
        }
    }
}
