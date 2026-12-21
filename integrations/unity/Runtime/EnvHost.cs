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
        private readonly List<EnvBehaviour> served = new List<EnvBehaviour>(), arriving = new List<EnvBehaviour>();

        /// <summary>Serves a component once a whole frame has passed, so that its Start has run.</summary>
        internal static void Add(EnvBehaviour env)
        {
            MainThread.Claim();
            if (host == null)
            {
                var holder = new GameObject("RLMesh") { hideFlags = HideFlags.HideInHierarchy };
                DontDestroyOnLoad(holder);
                host = holder.AddComponent<EnvHost>();
                Callbacks.SendWarningsTo(Debug.LogWarning);
            }
            host.arriving.Add(env);
        }
        internal static void Remove(EnvBehaviour env) 
        {
            if (host == null) return;
            host.served.Remove(env);
            host.arriving.Remove(env);
        }

        private void Update()
        {
            foreach (var env in served.ToArray()) if (env.isActiveAndEnabled) env.Poll();
            MainThread.Pump();
            served.AddRange(arriving);
            arriving.Clear();
        }

        // A server that a step stopped may still need the main thread when the game or the scripts go away.
        private void OnDisable()
        {
            if (!MainThread.PumpUntilDone(() => EnvServer.ShutdownAll(MainThread.StopTimeout), MainThread.StopTimeout))
                Debug.LogError("RLMesh could not stop every server. An environment call has not returned.");
            Callbacks.SendWarningsTo(null);
        }
    }
}
