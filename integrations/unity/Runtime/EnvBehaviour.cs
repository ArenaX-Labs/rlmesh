using System;
using System.Collections.Generic;
using RLMesh.Adapters;
using UnityEngine;

namespace RLMesh.Unity
{
    /// <summary>
    /// A component that serves its scene as an environment while it is enabled. Override the two spaces, <see cref="ResetEnv"/> and
    /// <see cref="StepEnv"/>, and any optional member you need. RLMesh calls all of them on the main thread.
    /// </summary>
    public abstract class EnvBehaviour : MonoBehaviour
    {
        [Tooltip("Where to listen. Use 0.0.0.0:7447 to let other machines in.")]
        public string address = "127.0.0.1:7447";
        [Tooltip("The environment's name, such as ReachTarget-v0.")]
        public string envId = "";

        private EnvServer server, stopping;

        /// <summary>The address a client on another machine opens, with its key. Null while the component does not serve.</summary>
        public string ServedAddress { get; private set; }

        /// <summary>What an observation looks like.</summary>
        public abstract EnvSpace ObservationSpace { get; }
        /// <summary>What an action looks like.</summary>
        public abstract EnvSpace ActionSpace { get; }
        /// <summary>Starts an episode.</summary>
        /// <param name="seed">Makes the episode repeatable. Null when the client gave none.</param>
        /// <param name="options">What the client passed for this reset. Empty when it passed nothing.</param>
        public abstract ResetResult ResetEnv(long? seed, IReadOnlyDictionary<string, Value> options);
        /// <summary>Plays one action.</summary>
        /// <param name="action">A value of <see cref="ActionSpace"/>: read it with <see cref="Value.AsInt"/> or <see cref="Value.AsArray{T}"/>.</param>
        public abstract StepResult StepEnv(Value action);
        /// <summary>Receives the next <see cref="Chunk"/> of actions before the first of them is stepped. See <see cref="Env.Plan"/>.</summary>
        public virtual void PlanEnv(IReadOnlyList<Value> actions) { }
        /// <summary>The current frame, or null for none. Override <see cref="RenderMode"/> too. See <see cref="Env.Render"/>.</summary>
        public virtual Value RenderEnv() => null;
        /// <summary>Runs once each time the component stops serving, before Unity destroys it.</summary>
        public virtual void CloseEnv() { }

        /// <summary>What <see cref="RenderEnv"/> returns: "rgb_array" for an image.</summary>
        public virtual string RenderMode => null;
        /// <summary>How many steps make one second of simulated time. Read once, when the component starts to serve.</summary>
        public virtual double? TickHz => null;
        /// <summary>How many upcoming actions <see cref="PlanEnv"/> receives at once. Read once, when the component starts to serve.</summary>
        public virtual int? Chunk => null;
        /// <summary>What the numbers of the observation and the action mean. See <see cref="Env.Tags"/>.</summary>
        public virtual EnvTags Tags => null;
        /// <summary>Anything else a client should be able to read about the environment.</summary>
        public virtual IReadOnlyDictionary<string, Value> Metadata => null;

        /// <summary>Call the base method when you override it.</summary>
        protected virtual void OnEnable() { EnvHost.Add(this); }
        /// <summary>Call the base method when you override it.</summary>
        protected virtual void OnDisable() { EnvHost.Remove(this); StopServing(); }

        /// <summary>Starts to serve, or notices that serving failed.</summary>
        internal void Poll()
        {
            try
            {
                if (server == null)
                {
                    // A step that disabled the component left its server to stop later, and it may hold the address.
                    if (!StopServing()) enabled = false;
                    // Waiting for that ran other components' steps, which may disable this one.
                    if (!isActiveAndEnabled) return;
                    server = new EnvServer(new MainThreadEnv(new Scene(this)), address);
                    server.Start();
                    ServedAddress = server.Address;
                    Application.runInBackground = true;
                    Debug.Log("RLMesh serves " + name + " at " + ServedAddress, this);
                }
                else if (server.Wait(TimeSpan.Zero)) enabled = false;
            }
            catch (Exception error)
            {
                Debug.LogException(error, this);
                enabled = false;
            }
        }

        /// <summary>Logs how the server that a step stopped has ended. False while it has not.</summary>
        internal bool Finished()
        {
            try { return stopping == null || stopping.Wait(TimeSpan.Zero); }
            catch (Exception error) { Debug.LogException(error, this); return true; }
        }

        /// <summary>Whether no server of this component is left. It returns at once inside a step.</summary>
        private bool StopServing()
        {
            stopping = server ?? stopping;
            server = null;
            ServedAddress = null;
            if (stopping == null) return true;
            var last = stopping;
            try
            {
                if (!MainThread.Stop(last)) { EnvHost.Watch(this); return false; }
            }
            catch (TimeoutException error) { Debug.LogException(error, this); return false; }
            catch (Exception error) { Debug.LogException(error, this); }
            stopping = null;
            return true;
        }

        /// <summary>The component as the environment a server takes.</summary>
        private sealed class Scene : Env
        {
            private readonly EnvBehaviour owner;
            internal Scene(EnvBehaviour owner) { this.owner = owner; }
            public override EnvSpace ObservationSpace => owner.ObservationSpace;
            public override EnvSpace ActionSpace => owner.ActionSpace;
            public override ResetResult Reset(long? seed, IReadOnlyDictionary<string, Value> options) => owner.ResetEnv(seed, options);
            public override StepResult Step(Value action) => owner.StepEnv(action);
            public override void Plan(IReadOnlyList<Value> actions) => owner.PlanEnv(actions);
            public override Value Render() => owner.RenderEnv();
            public override void Close() => owner.CloseEnv();
            public override string Id => string.IsNullOrEmpty(owner.envId) ? null : owner.envId;
            public override string RenderMode => owner.RenderMode;
            public override double? TickHz => owner.TickHz;
            public override int? Chunk => owner.Chunk;
            public override EnvTags Tags => owner.Tags;
            public override IReadOnlyDictionary<string, Value> Metadata => owner.Metadata;
        }
    }
}
