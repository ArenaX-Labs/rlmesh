using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text.RegularExpressions;
using RLMesh.Adapters;
using RLMesh.Interop;
using Xunit;

namespace RLMesh.Tests;

public sealed unsafe class TagTests
{
    /// <summary>A header field that no tag fills fails here, until C# has a property for it.</summary>
    [Fact]
    public void ATagCanFillEveryFieldOfItsStruct()
    {
        using var pins = new Pins();
        string[] labels = { "x", "y" };
        double[] two = { 1, 2 };
        Filled(new EnvTags(new TextTag("t"), new Actuator("a", 1)) { Clip = (-1, 1) }.Write(pins));
        Filled(Struct<RLMeshImageTag>(new ImageTag("i") { Layout = ImageLayout.Chw, UpsideDown = true, Part = "head", Extra = "{}" }.Write(pins)));
        Filled(Struct<RLMeshStateTag>(new StateTag("s") { Encoding = RotationEncoding.Rot6D, Frame = Frame.Tool, Range = (0, 1), Part = "p", Provenance = Provenance.Estimated, Polarity = Polarity.Close, Unit = 0.05, Labels = labels, Extra = "{}" }.Write(pins)));
        Filled(Struct<RLMeshTextTag>(new TextTag("t") { Extra = "{}" }.Write(pins)));
        Filled(Struct<RLMeshSplit>(new Split(new Field("f", 1)) { Extra = "{}" }.Write(pins)));
        Filled(new Field("f", 2) { Encoding = RotationEncoding.Rot6D, Frame = Frame.Tool, Range = (0, 1), Part = "p", Provenance = Provenance.Estimated, Polarity = Polarity.Close, Unit = 0.05, Labels = labels, Extra = "{}" }.Write(pins));
        var each = new Actuator("a", 2)
        {
            Encoding = RotationEncoding.Rot6D, Frame = Frame.Tool, Range = (0, 1), Part = "p", Reference = Reference.Target, Polarity = Polarity.Close, Unit = 0.05, Binary = true,
            Threshold = 0.5, Invert = true, Clip = true, Optional = true, Fill = 1, Scale = two, Offset = two, Labels = labels, Extra = "{}",
        };
        // A custom encoding names Python functions, so C# has none.
        Filled(each.Write(pins), "scale", "offset", "custom_encoding");
        Filled((each with { Scale = [2], Offset = [2] }).Write(pins), "axis_scale", "axis_scale_len", "axis_offset", "axis_offset_len", "custom_encoding");
    }
    private static T Struct<T>(RLMeshNode node) where T : unmanaged => *(T*)node.value;
    private static void Filled<T>(T value, params string[] unset) where T : unmanaged
    {
        foreach (var field in typeof(T).GetFields(BindingFlags.Instance | BindingFlags.Public))
        {
            object read = field.GetValue(value)!;
            bool filled = read is Pointer pointer ? Pointer.Unbox(pointer) != null : !read.Equals(Activator.CreateInstance(field.FieldType));
            Assert.True(filled != unset.Contains(field.Name), $"{typeof(T).Name}.{field.Name} is {(filled ? "set" : "never set")}");
        }
    }

    [Fact]
    public void EnumsAndRolesFollowTheHeader()
    {
        Same<RotationEncoding, RLMeshRotationEncoding>("RLMESH_ROTATION_"); Same<Frame, RLMeshFrame>("RLMESH_FRAME_"); Same<Reference, RLMeshReference>("RLMESH_REFERENCE_");
        Same<Provenance, RLMeshProvenance>("RLMESH_PROVENANCE_"); Same<Polarity, RLMeshPolarity>("RLMESH_POLARITY_"); Same<ImageLayout, RLMeshImageLayout>("RLMESH_LAYOUT_");
        static void Same<TPublic, TNative>(string prefix) where TPublic : struct, Enum where TNative : struct, Enum =>
            Assert.Equal(Enum.GetValues<TNative>().Skip(1).Select(value => (value.ToString()[prefix.Length..].Replace("_", ""), Convert.ToInt64(value))),
                Enum.GetValues<TPublic>().Select(value => (value.ToString().ToUpperInvariant(), Convert.ToInt64(value))));
        string header = File.ReadAllText(Path.Combine(ServingTests.Root, "crates/rlmesh-capi/include/rlmesh.h"));
        var defined = Regex.Matches(header, "#define RLMESH_ADAPTERS_([A-Z_]+) \"([a-z_/]+)\"").Select(match => (match.Groups[1].Value.Replace("_", ""), match.Groups[2].Value));
        var constants = new[] { typeof(Roles), typeof(Parts) }.SelectMany(type => type.GetFields()).Select(field => (field.Name.ToUpperInvariant(), (string)field.GetRawConstantValue()!));
        Assert.Equal(defined.Order(), constants.Order());
    }

    private sealed class Tagged(EnvTags tags, Tensor? camera = null) : Env
    {
        internal int Closes;
        private float position;
        public override EnvSpace ObservationSpace { get; } = new DictSpace(new() { ["camera"] = new BoxSpace(0, 255, [4, 4, 3], DType.UInt8), ["state"] = new BoxSpace(-10, 10, [2]), ["task"] = new TextSpace(12) });
        public override EnvSpace ActionSpace { get; } = new BoxSpace(-1, 1, [1]);
        public override EnvTags? Tags => tags;
        public override IReadOnlyDictionary<string, Value>? Metadata { get; } = new Dictionary<string, Value> { ["author"] = "test" };
        private Value Observe() => new Dictionary<string, Value> { ["camera"] = camera ?? Tensor.From(new byte[48], 4, 4, 3), ["state"] = new[] { position, 0 }, ["task"] = "go" };
        public override ResetResult Reset(long? seed, IReadOnlyDictionary<string, Value> options) { position = 0; return new(Observe()); }
        public override StepResult Step(Value action) { position += action.AsArray<float>()[0]; return new(Observe(), position, Truncated: position > 2); }
        public override void Close() => Closes++;
    }

    [Fact]
    public void AModelWithASpecRunsOnATaggedEnv()
    {
        var tags = new EnvTags(
            new DictTag(new()
            {
                ["camera"] = new ImageTag(Roles.ImagePrimary),
                ["state"] = new Split(new Field(Roles.JointPos, 1), new Field(Roles.JointVel, 1)),
                ["task"] = new TextTag(Roles.Instruction),
            }),
            new Actuator(Roles.ActionJointPos, 1) { Range = (-1, 1) });
        using var server = new EnvServer(new Tagged(tags));
        server.Start();
        ServingTests.Python(server.Address, "tagged");
    }

    [Theory]
    [InlineData("other-layout", 3, 4, 4)]
    [InlineData("other-shape", 4, 3, 4)]
    public void AnImageOfAnotherShapeIsConvertedOrRefused(string scenario, params int[] shape)
    {
        var tags = new EnvTags(new DictTag(new() { ["camera"] = new ImageTag(Roles.ImagePrimary) }), new Actuator(Roles.ActionJointPos, 1));
        byte[] pixels = Enumerable.Range(0, 48).Select(i => (byte)i).ToArray();
        using var server = new EnvServer(new Tagged(tags, Tensor.From(pixels, shape)));
        server.Start();
        ServingTests.Python(server.Address, scenario);
    }

    [Fact]
    public void TagsThatDoNotFitNameTheirPlaceAndCloseTheEnv()
    {
        var wrong = new Tagged(new(new DictTag(new() { ["state"] = new Split(new Field(Roles.JointPos, 3)) }), new Actuator(Roles.ActionJointPos, 1)));
        Assert.Contains("state", Assert.Throws<ArgumentException>(() => new EnvServer(wrong)).Message);
        Assert.Equal(1, wrong.Closes);
        var arm = new Actuator(Roles.ActionJointPos, 1);
        Assert.Contains("entry 1", Assert.Throws<ArgumentException>(() => new EnvServer(new Tagged(new(new TupleTag(new TextTag("t"), null!, new TextTag("t")), arm)))).Message);
        EnvTags[] refused =
        {
            new(new StateTag(null!), arm), new(null!, arm), new(new TextTag("t"), arm with { Dim = -1 }),
            new(new TextTag("t"), arm with { Scale = [] }), new(new TextTag("t"), arm with { Offset = [] }), new(new TextTag("t"), arm with { Unit = 0 }), new(new TextTag("t"), arm with { Labels = [] }),
        };
        for (int i = 0; i < refused.Length; i++)
        {
            var error = Record.Exception(() => new EnvServer(new Tagged(refused[i])));
            Assert.True(error is ArgumentException, $"case {i}: {error}");
        }
    }
}
