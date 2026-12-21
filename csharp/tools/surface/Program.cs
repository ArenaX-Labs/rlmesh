// Prints the public API of an RLMesh assembly, one member a line.
using System.Reflection;
using System.Runtime.CompilerServices;

var nullness = new NullabilityInfoContext();
var assembly = Assembly.LoadFrom(args[0]);
foreach (var type in assembly.GetExportedTypes().OrderBy(type => type.FullName, StringComparer.Ordinal))
{
    Console.WriteLine($"{Kind(type)} {Name(type)}{(type.BaseType is { } b && b != typeof(object) && b != typeof(ValueType) && b != typeof(Enum) ? " : " + Name(b) : "")}");
    var members = type.GetMembers(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly);
    foreach (string line in members.Where(member => !member.IsDefined(typeof(CompilerGeneratedAttribute))).Select(Describe).OfType<string>().Order(StringComparer.Ordinal))
        Console.WriteLine("  " + line);
}

static string Kind(Type type) => type.IsEnum ? "enum" : type.IsValueType ? "struct" : type.IsInterface ? "interface" : type.IsAbstract && type.IsSealed ? "static class" : type.IsAbstract ? "abstract class" : type.IsSealed ? "sealed class" : "class";
static bool Open(MethodBase? method) => method is { IsPublic: true } or { IsFamily: true } or { IsFamilyOrAssembly: true };
string? Describe(MemberInfo member) => member switch
{
    FieldInfo { IsLiteral: true, IsPublic: true } field => $"{field.Name} = {Convert.ToInt64(field.GetRawConstantValue())}",
    ConstructorInfo made when Open(made) => $"new({Parameters(made)})",
    PropertyInfo property when Open(property.GetMethod) =>
        $"{Virtual(property.GetMethod!)}{Type(property.PropertyType, nullness.Create(property).ReadState)} {property.Name} {{ get;{(Open(property.SetMethod) ? " init;" : "")} }}",
    MethodInfo method when Open(method) && method.Name != "Finalize" && (!method.IsSpecialName || method.Name.StartsWith("op_")) =>
        $"{Virtual(method)}{Type(method.ReturnType, nullness.Create(method.ReturnParameter).ReadState)} {method.Name}({Parameters(method)})",
    _ => null,
};
static string Virtual(MethodInfo method) => method.IsAbstract ? "abstract " : method.GetBaseDefinition() != method ? "override " : method is { IsVirtual: true, IsFinal: false } ? "virtual " : method.IsStatic ? "static " : "";
string Parameters(MethodBase method) => string.Join(", ", method.GetParameters().Select(p =>
    $"{(p.IsDefined(typeof(ParamArrayAttribute)) ? "params " : "")}{Type(p.ParameterType, nullness.Create(p).WriteState)} {p.Name}{(p.HasDefaultValue ? " = " + (p.DefaultValue ?? "null") : "")}"));
static string Type(Type type, NullabilityState state) => Name(type) + (state == NullabilityState.Nullable && !type.IsValueType ? "?" : "");
static string Name(Type type) => Nullable.GetUnderlyingType(type) is { } inner ? Name(inner) + "?" : type.IsArray ? Name(type.GetElementType()!) + "[]"
    : type.IsGenericType ? $"{type.Name[..type.Name.IndexOf('`')]}<{string.Join(", ", type.GetGenericArguments().Select(Name))}>" : type.Name;
