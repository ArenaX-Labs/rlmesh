using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;

// The part of Unity's API that the integration uses, with its order of messages: OnEnable on enabling, Update once a frame, and OnDisable
// on disabling and on quitting, after which a destroyed object equals null. It lets the component compile and run without Unity.
namespace UnityEngine
{
    [Flags] public enum HideFlags { HideInHierarchy = 1 }
    public sealed class TooltipAttribute : Attribute { public TooltipAttribute(string text) { } }
    public class Object
    {
        public string name = "";
        public HideFlags hideFlags;
        internal bool destroyed;
        public static void DontDestroyOnLoad(Object target) { }
        public static void Destroy(Object target) { target.destroyed = true; }
        public static bool operator ==(Object left, Object right) => left is null || left.destroyed ? right is null || right.destroyed : ReferenceEquals(left, right);
        public static bool operator !=(Object left, Object right) => !(left == right);
        public override bool Equals(object other) => ReferenceEquals(this, other);
        public override int GetHashCode() => 0;
    }
    public struct Vector3
    {
        public float x, y, z;
        public static Vector3 zero => default;
        public static Vector3 right => new Vector3 { x = 1 };
        public static Vector3 operator +(Vector3 a, Vector3 b) => new Vector3 { x = a.x + b.x, y = a.y + b.y, z = a.z + b.z };
        public static Vector3 operator *(Vector3 a, float b) => new Vector3 { x = a.x * b, y = a.y * b, z = a.z * b };
    }
    public static class Mathf { public static float Abs(float value) => Math.Abs(value); }
    public sealed class Transform : Object { public Vector3 position; }
    public abstract class MonoBehaviour : Object
    {
        public Transform transform = new Transform();
        public GameObject gameObject;
        private bool on;
        public bool isActiveAndEnabled => on;
        public bool enabled { get => on; set { if (on == value) return; on = value; Send(value ? "OnEnable" : "OnDisable"); } }
        internal void Send(string message)
        {
            for (var type = GetType(); type != null; type = type.BaseType)
                if (type.GetMethod(message, BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly) is { } method)
                {
                    try { method.Invoke(this, null); }
                    catch (TargetInvocationException error) { Debug.LogException(error.InnerException!, this); }
                    return;
                }
        }
    }
    public sealed class GameObject : Object
    {
        public GameObject(string name) { this.name = name; }
        public T AddComponent<T>() where T : MonoBehaviour, new() { var added = new T { name = name, gameObject = this }; Engine.Objects.Add(added); added.enabled = true; return added; }
    }
    public static class Application { public static bool runInBackground; }
    public static class Debug
    {
        public static readonly List<Exception> Exceptions = new List<Exception>();
        public static readonly List<object> Warnings = new List<object>();
        public static void Log(object message, Object context) { }
        public static void LogWarning(object message) { Warnings.Add(message); }
        public static void LogError(object message) { Exceptions.Add(new Exception(message.ToString())); }
        public static void LogException(Exception error, Object context) { Exceptions.Add(error); }
    }
    public static class Engine
    {
        internal static readonly List<MonoBehaviour> Objects = new List<MonoBehaviour>();
        public static void Frame() { foreach (var item in Objects.Where(item => item.enabled).ToArray()) item.Send("Update"); }
        public static void Quit() { foreach (var item in Objects.ToArray()) { item.enabled = false; item.destroyed = true; } Objects.Clear(); }
    }
}
