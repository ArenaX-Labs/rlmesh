using System.Collections.Generic;
using System.Linq;
using RLMesh.Interop;

namespace RLMesh.Adapters;

/// <summary>
/// What an environment's numbers mean. A model that declares what it reads and sends can then run on the environment, and RLMesh
/// converts between the two.
/// </summary>
/// <param name="Observation">
/// The observation: one tag, or a <see cref="DictTag"/> or <see cref="TupleTag"/> shaped as the space.
/// </param>
/// <param name="Action">The parts of the action, in order. Their sizes add up to the action's.</param>
public sealed unsafe record EnvTags(ObservationTag Observation, params Actuator[] Action)
{
    /// <summary>Limits the whole action to these bounds.</summary>
    public (double Low, double High)? Clip { get; init; }

    internal RLMeshEnvTagsDesc Write(Pins pins) => new()
    {
        struct_size = pins.Size<RLMeshEnvTagsDesc>(), observation = Observation?.Write(pins) ?? default, clip = pins.Range(Clip),
        action = (RLMeshActuator**)pins.Structs(Action.Select(actuator => actuator.Write(pins))),
    };
}

/// <summary>A tag for an observation or one entry of it.</summary>
public abstract record ObservationTag
{
    private protected ObservationTag() { }
    internal abstract RLMeshNode Write(Pins pins);
}

/// <summary>Tags for the entries of a <see cref="DictSpace"/>, by name.</summary>
public sealed unsafe record DictTag(Dictionary<string, ObservationTag> Entries) : ObservationTag
{
    internal override RLMeshNode Write(Pins pins) => pins.Node(RLMeshNodeKind.RLMESH_NODE_DICT,
        Entries.Select(entry => new RLMeshNodeEntry { key = pins.Text(entry.Key), node = entry.Value?.Write(pins) ?? default }));
}

/// <summary>Tags for the entries of a <see cref="TupleSpace"/>, in order.</summary>
public sealed unsafe record TupleTag(params ObservationTag[] Entries) : ObservationTag
{
    // To the library, an entry without a tag ends the list.
    internal override RLMeshNode Write(Pins pins) => pins.Node(RLMeshNodeKind.RLMESH_NODE_TUPLE,
        Entries.Select((entry, i) => new RLMeshNodeEntry { node = (entry ?? throw new System.ArgumentException($"entry {i} of a TupleTag is null")).Write(pins) }));
}

/// <summary>A camera image.</summary>
/// <param name="Role">Which camera it is, such as <see cref="Roles.ImagePrimary"/>.</param>
public sealed unsafe record ImageTag(string Role) : ObservationTag
{
    /// <summary>The order of the dimensions. Null is height, width, channels.</summary>
    public ImageLayout? Layout { get; init; }
    /// <summary>Whether the image is turned by 180 degrees.</summary>
    public bool UpsideDown { get; init; }
    /// <summary>The body part the camera sits on, when several have this role. See <see cref="Parts"/>.</summary>
    public string? Part { get; init; }
    /// <summary>A JSON object of fields this version of RLMesh for C# does not have.</summary>
    public string? Extra { get; init; }

    internal override RLMeshNode Write(Pins pins) => pins.Node(RLMeshNodeKind.RLMESH_NODE_IMAGE_TAG, new RLMeshImageTag
    {
        struct_size = pins.Size<RLMeshImageTag>(), role = pins.Text(Role), layout = (RLMeshImageLayout)Layout.GetValueOrDefault(),
        upside_down = pins.Flag(UpsideDown), part = pins.Text(Part), extra = pins.Text(Extra),
    });
}

/// <summary>Numbers the environment measures, such as joint positions.</summary>
/// <param name="Role">What they are, such as <see cref="Roles.JointPos"/>.</param>
public sealed unsafe record StateTag(string Role) : ObservationTag
{
    /// <summary>How a rotation is written.</summary>
    public RotationEncoding? Encoding { get; init; }
    /// <summary>The frame a pose is given in.</summary>
    public Frame? Frame { get; init; }
    /// <summary>The bounds, where the space has none.</summary>
    public (double Low, double High)? Range { get; init; }
    /// <summary>The body part, when several have this role. See <see cref="Parts"/>.</summary>
    public string? Part { get; init; }
    /// <summary>Where the numbers come from.</summary>
    public Provenance? Provenance { get; init; }
    /// <summary>What a larger gripper reading means.</summary>
    public Polarity? Polarity { get; init; }
    /// <summary>The size of 1 in metres or radians. A model that reads another unit is refused, unless it allows the conversion.</summary>
    public double? Unit { get; init; }
    /// <summary>A name for each number, so that a model can read them in its own order.</summary>
    public IReadOnlyList<string>? Labels { get; init; }
    /// <summary>A JSON object of fields this version of RLMesh for C# does not have.</summary>
    public string? Extra { get; init; }

    internal override RLMeshNode Write(Pins pins) => pins.Node(RLMeshNodeKind.RLMESH_NODE_STATE_TAG, new RLMeshStateTag
    {
        struct_size = pins.Size<RLMeshStateTag>(), role = pins.Text(Role), encoding = (RLMeshRotationEncoding)Encoding.GetValueOrDefault(),
        frame = (RLMeshFrame)Frame.GetValueOrDefault(), range = pins.Range(Range), part = pins.Text(Part), provenance = (RLMeshProvenance)Provenance.GetValueOrDefault(),
        polarity = (RLMeshPolarity)Polarity.GetValueOrDefault(), unit = Unit is 0 ? double.NaN : Unit.GetValueOrDefault(), labels = pins.Texts(Labels), labels_len = pins.Length(Labels), extra = pins.Text(Extra),
    });
}

/// <summary>Text, such as an instruction.</summary>
/// <param name="Role">What it is, such as <see cref="Roles.Instruction"/>.</param>
public sealed unsafe record TextTag(string Role) : ObservationTag
{
    /// <summary>A JSON object of fields this version of RLMesh for C# does not have.</summary>
    public string? Extra { get; init; }

    internal override RLMeshNode Write(Pins pins) => pins.Node(RLMeshNodeKind.RLMESH_NODE_TEXT_TAG, new RLMeshTextTag { struct_size = pins.Size<RLMeshTextTag>(), role = pins.Text(Role), extra = pins.Text(Extra) });
}

/// <summary>One flat array that holds several things after each other.</summary>
/// <param name="Fields">What it holds, in order. Their sizes add up to the array's.</param>
public sealed unsafe record Split(params Field[] Fields) : ObservationTag
{
    /// <summary>A JSON object of fields this version of RLMesh for C# does not have.</summary>
    public string? Extra { get; init; }

    internal override RLMeshNode Write(Pins pins) => pins.Node(RLMeshNodeKind.RLMESH_NODE_SPLIT, new RLMeshSplit
    {
        struct_size = pins.Size<RLMeshSplit>(), extra = pins.Text(Extra),
        fields = (RLMeshField**)pins.Structs(Fields.Select(field => field.Write(pins))),
    });
}

/// <summary>A run of numbers in a <see cref="Split"/>.</summary>
/// <param name="Role">What they are, such as <see cref="Roles.JointPos"/>. Null skips them.</param>
/// <param name="Dim">How many there are.</param>
public sealed unsafe record Field(string? Role, int Dim)
{
    /// <inheritdoc cref="StateTag.Encoding"/>
    public RotationEncoding? Encoding { get; init; }
    /// <inheritdoc cref="StateTag.Frame"/>
    public Frame? Frame { get; init; }
    /// <inheritdoc cref="StateTag.Range"/>
    public (double Low, double High)? Range { get; init; }
    /// <inheritdoc cref="StateTag.Part"/>
    public string? Part { get; init; }
    /// <inheritdoc cref="StateTag.Provenance"/>
    public Provenance? Provenance { get; init; }
    /// <inheritdoc cref="StateTag.Polarity"/>
    public Polarity? Polarity { get; init; }
    /// <inheritdoc cref="StateTag.Unit"/>
    public double? Unit { get; init; }
    /// <inheritdoc cref="StateTag.Labels"/>
    public IReadOnlyList<string>? Labels { get; init; }
    /// <inheritdoc cref="StateTag.Extra"/>
    public string? Extra { get; init; }

    internal RLMeshField Write(Pins pins) => new()
    {
        struct_size = pins.Size<RLMeshField>(), role = pins.Text(Role), dim = (uint)System.Math.Max(Dim, 0), encoding = (RLMeshRotationEncoding)Encoding.GetValueOrDefault(),
        frame = (RLMeshFrame)Frame.GetValueOrDefault(), range = pins.Range(Range), part = pins.Text(Part), provenance = (RLMeshProvenance)Provenance.GetValueOrDefault(),
        polarity = (RLMeshPolarity)Polarity.GetValueOrDefault(), unit = Unit is 0 ? double.NaN : Unit.GetValueOrDefault(), labels = pins.Texts(Labels), labels_len = pins.Length(Labels), extra = pins.Text(Extra),
    };
}

/// <summary>A run of numbers in the action, and what they command.</summary>
/// <param name="Role">What they command, such as <see cref="Roles.ActionJointPos"/>. Null always sends <see cref="Fill"/>.</param>
/// <param name="Dim">How many there are.</param>
public sealed unsafe record Actuator(string? Role, int Dim)
{
    /// <summary>How a rotation is written.</summary>
    public RotationEncoding? Encoding { get; init; }
    /// <summary>The frame the command is given in.</summary>
    public Frame? Frame { get; init; }
    /// <summary>The bounds, where the space has none.</summary>
    public (double Low, double High)? Range { get; init; }
    /// <summary>The body part, when several have this role. See <see cref="Parts"/>.</summary>
    public string? Part { get; init; }
    /// <summary>What the environment adds a relative command to.</summary>
    public Reference? Reference { get; init; }
    /// <summary>What a larger gripper command does.</summary>
    public Polarity? Polarity { get; init; }
    /// <summary>The size of 1 in metres or radians, for a relative command.</summary>
    public double? Unit { get; init; }
    /// <summary>Whether the command has two states, such as an open or closed gripper.</summary>
    public bool Binary { get; init; }
    /// <summary>For a <see cref="Binary"/> command, the value it switches at. Null is the middle of the range.</summary>
    public double? Threshold { get; init; }
    /// <summary>Whether to reverse the command within its range.</summary>
    public bool Invert { get; init; }
    /// <summary>Whether to limit the command to <see cref="Range"/>.</summary>
    public bool Clip { get; init; }
    /// <summary>Whether to send <see cref="Fill"/> when the model does not command this role, instead of refusing the model.</summary>
    public bool Optional { get; init; }
    /// <summary>What to send when no model output does.</summary>
    public double Fill { get; init; }
    /// <summary>Multiplies the command: one number, or one for each of <see cref="Dim"/>.</summary>
    public IReadOnlyList<double>? Scale { get; init; }
    /// <summary>Is added after <see cref="Scale"/>: one number, or one for each of <see cref="Dim"/>.</summary>
    public IReadOnlyList<double>? Offset { get; init; }
    /// <summary>A name for each number, so that a model can send them in its own order.</summary>
    public IReadOnlyList<string>? Labels { get; init; }
    /// <summary>A JSON object of fields this version of RLMesh for C# does not have.</summary>
    public string? Extra { get; init; }

    internal RLMeshActuator Write(Pins pins) => new()
    {
        struct_size = pins.Size<RLMeshActuator>(), role = pins.Text(Role), dim = (uint)System.Math.Max(Dim, 0), encoding = (RLMeshRotationEncoding)Encoding.GetValueOrDefault(),
        frame = (RLMeshFrame)Frame.GetValueOrDefault(), range = pins.Range(Range), part = pins.Text(Part), reference = (RLMeshReference)Reference.GetValueOrDefault(),
        polarity = (RLMeshPolarity)Polarity.GetValueOrDefault(), unit = Unit is 0 ? double.NaN : Unit.GetValueOrDefault(), binary = pins.Flag(Binary), threshold = pins.Numbers(Threshold is { } split ? new[] { split } : null),
        invert = pins.Flag(Invert), clip = pins.Flag(Clip), optional = pins.Flag(Optional), fill = Fill,
        scale = Scale is { Count: 1 } ? pins.Numbers(Scale) : null, axis_scale = Scale is { Count: 1 } ? null : pins.Numbers(Scale), axis_scale_len = Scale is { Count: 1 } ? default : pins.Length(Scale),
        offset = Offset is { Count: 1 } ? pins.Numbers(Offset) : null, axis_offset = Offset is { Count: 1 } ? null : pins.Numbers(Offset), axis_offset_len = Offset is { Count: 1 } ? default : pins.Length(Offset),
        labels = pins.Texts(Labels), labels_len = pins.Length(Labels), extra = pins.Text(Extra),
    };
}

/// <summary>How a rotation is written.</summary>
public enum RotationEncoding
{
    QuatXyzw = 1, QuatWxyz, AxisAngle, Rot6D, Rot6DRowMajor, EulerXyz,
    /// <summary>The direction of gravity, for observations only.</summary>
    GravityXyz,
}

/// <summary>The frame a pose or a command is given in.</summary>
public enum Frame { World = 1, RobotBase, Tool }

/// <summary>What a relative command is added to.</summary>
public enum Reference
{
    /// <summary>The measured pose.</summary>
    Current = 1,
    /// <summary>The last commanded pose.</summary>
    Target,
}

/// <summary>Where a measurement comes from.</summary>
public enum Provenance
{
    /// <summary>A sensor a real robot has too.</summary>
    Sensed = 1,
    /// <summary>A state estimator.</summary>
    Estimated,
    /// <summary>The simulator, with nothing like it on a real robot.</summary>
    Privileged,
}

/// <summary>What a larger gripper value means.</summary>
public enum Polarity { Open = 1, Close }

/// <summary>The order of an image's dimensions.</summary>
public enum ImageLayout
{
    /// <summary>Height, width, channels.</summary>
    Hwc = 1,
    /// <summary>Channels, height, width.</summary>
    Chw,
}
