//! What a session declares, as the browser names it, and the value codec.
//!
//! A stream or control path is `{robot}/{part}` (the robot's participant id,
//! then the part path), and a part's applied stream is
//! `{robot}/{part}/_applied`. Streams ride the `state` socket, except bulk
//! ones (cameras) which ride `bulk`. Numeric values cross into JS as `f64`,
//! field by field in declaration order; JPEG frames, raw `u8 [H, W, 3]`
//! images and text cross as bytes.

use rlmesh_protocol::spec::apply::{decode, encode};
use rlmesh_protocol::wire::part::{DType, FieldSpec, Layout};
use rlmesh_protocol::wire::path::APPLIED;
use rlmesh_protocol::wire::{
    AuthoritySnapshot, ChannelId, ChannelPriority, CommandSpec, EdgeMode, Encoding, Mode, PartSpec,
    ParticipantId, PriorityClass, ReasonCode, StreamSpec,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    F64,
    Jpeg,
    Rgb8,
    Text,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Self::F64 => "f64",
            Self::Jpeg => "jpeg",
            Self::Rgb8 => "rgb8",
            Self::Text => "text",
        }
    }

    pub fn is_frame(self) -> bool {
        matches!(self, Self::Jpeg | Self::Rgb8)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct FieldDecl {
    pub name: String,
    pub dtype: &'static str,
    pub shape: Vec<u32>,
    pub unit: String,
    pub offset: usize,
    pub len: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StreamDecl {
    pub path: String,
    pub robot: String,
    pub part: String,
    pub applied: bool,
    pub channel: ChannelId,
    pub class: &'static str,
    pub kind: Kind,
    pub hz: f64,
    /// The declared freshness bound, ms (`NaN`: none).
    pub max_age_ms: f64,
    pub fields: Vec<FieldDecl>,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ControlDecl {
    pub path: String,
    pub robot: String,
    pub part: String,
    pub channel: ChannelId,
    pub kind: String,
    pub mode: String,
    pub group: Option<String>,
    pub fields: Vec<FieldDecl>,
    pub hz: f64,
    /// How long the edge holds before going safe, ms.
    pub hold_max_ms: f64,
    pub bound: bool,
}

pub fn split_path(path: &str) -> Option<(ParticipantId, &str, bool)> {
    let (robot, part) = path.split_once('/')?;
    let robot = ParticipantId::new(robot).ok()?;
    match part.strip_suffix(APPLIED).and_then(|p| p.strip_suffix('/')) {
        Some(part) if !part.is_empty() => Some((robot, part, true)),
        _ if part.is_empty() => None,
        _ => Some((robot, part, false)),
    }
}

pub fn class_of(priority: ChannelPriority) -> &'static str {
    match priority {
        ChannelPriority::Bulk => "bulk",
        _ => "state",
    }
}

pub fn kind_of(spec: &StreamSpec) -> Kind {
    match (&spec.layout, spec.encoding) {
        (Layout::Text, _) => Kind::Text,
        (_, Encoding::Jpeg { .. }) => Kind::Jpeg,
        (_, Encoding::Raw) => match spec.fields.as_slice() {
            [field] if field.rgb8_dims().is_some() => Kind::Rgb8,
            _ => Kind::F64,
        },
    }
}

fn fields(specs: &[FieldSpec]) -> Vec<FieldDecl> {
    let mut offset = 0;
    specs
        .iter()
        .map(|f| {
            let len = f
                .elements()
                .and_then(|n| usize::try_from(n).ok())
                .unwrap_or(0);
            let decl = FieldDecl {
                name: f.name.clone(),
                dtype: f.dtype.name(),
                shape: f.shape.clone(),
                unit: f.unit.clone(),
                offset,
                len,
            };
            offset += len;
            decl
        })
        .collect()
}

fn stream_decl(part: &PartSpec, spec: &StreamSpec) -> StreamDecl {
    let (height, width) = match spec.fields.as_slice() {
        [field] => field.rgb8_dims().unwrap_or((0, 0)),
        _ => (0, 0),
    };
    let path = format!("{}/{}", part.owner, spec.path);
    StreamDecl {
        path,
        robot: part.owner.to_string(),
        part: part.path.to_string(),
        applied: spec.applied,
        channel: spec.channel,
        class: class_of(spec.priority),
        kind: kind_of(spec),
        hz: if spec.applied {
            part.control_hz
        } else {
            part.hz
        },
        max_age_ms: spec.max_age.map_or(f64::NAN, |d| d.as_secs_f64() * 1e3),
        fields: fields(&spec.fields),
        width,
        height,
    }
}

pub fn streams(snapshot: &AuthoritySnapshot) -> Vec<StreamDecl> {
    let mut out = Vec::new();
    for part in &snapshot.parts {
        if let Ok(spec) = part.stream() {
            out.push(stream_decl(part, &spec));
        }
        if let Some(Ok(spec)) = part.applied_stream() {
            out.push(stream_decl(part, &spec));
        }
    }
    out
}

pub fn stream(snapshot: &AuthoritySnapshot, path: &str) -> Option<(StreamSpec, StreamDecl)> {
    let (robot, part_path, applied) = split_path(path)?;
    let part = snapshot.part_at(&robot, part_path)?;
    let spec = if applied {
        part.applied_stream()?.ok()?
    } else {
        part.stream().ok()?
    };
    let decl = stream_decl(part, &spec);
    Some((spec, decl))
}

pub fn controls(snapshot: &AuthoritySnapshot, me: Option<&ParticipantId>) -> Vec<ControlDecl> {
    let bound = me
        .and_then(|me| snapshot.binding(me))
        .map(|b| b.channels.clone())
        .unwrap_or_default();
    snapshot
        .parts
        .iter()
        .filter_map(|part| {
            let command = part.command.as_ref()?;
            Some(ControlDecl {
                path: format!("{}/{}", part.owner, part.path),
                robot: part.owner.to_string(),
                part: part.path.to_string(),
                channel: part.channel,
                kind: part.kind.clone(),
                mode: command.mode.clone(),
                group: command.group.clone(),
                fields: fields(&command.fields),
                hz: part.control_hz,
                hold_max_ms: command.hold_max.as_secs_f64() * 1e3,
                bound: bound.contains(&part.channel),
            })
        })
        .collect()
}

pub fn control<'a>(snapshot: &'a AuthoritySnapshot, path: &str) -> Option<&'a PartSpec> {
    let (robot, part_path, applied) = split_path(path)?;
    if applied {
        return None;
    }
    snapshot
        .part_at(&robot, part_path)
        .filter(|p| p.command.is_some())
}

pub fn mode_name(mode: Mode) -> &'static str {
    match mode {
        Mode::Disarmed => "disarmed",
        Mode::Armed => "armed",
        Mode::Active => "active",
        Mode::Safe => "safe",
        Mode::Estop => "estop",
    }
}

pub fn reason_name(code: ReasonCode) -> String {
    code.name().to_ascii_lowercase()
}

pub fn edge_mode_name(mode: EdgeMode) -> &'static str {
    match mode {
        EdgeMode::Idle => "idle",
        EdgeMode::Driving => "driving",
        EdgeMode::Hold => "hold",
        EdgeMode::Safe => "safe",
        EdgeMode::Estop => "estop",
    }
}

pub fn priority_name(priority: PriorityClass) -> &'static str {
    match priority {
        PriorityClass::Scripted => "scripted",
        PriorityClass::Model => "model",
        PriorityClass::Operator => "operator",
        PriorityClass::Safety => "safety",
    }
}

pub fn unpack_f64(fields: &[FieldSpec], layout: &Layout, value: &[u8], out: &mut Vec<f64>) {
    out.clear();
    for (i, field) in fields.iter().enumerate() {
        let Some(range) = layout.field(i) else {
            continue;
        };
        let Some(bytes) = value.get(range) else {
            continue;
        };
        out.extend(decode(field.dtype, bytes));
    }
}

/// `values` as the core packs them; one an integer field cannot hold is refused, not saturated.
fn field_bytes(field: &FieldSpec, values: &[f64]) -> Result<Vec<u8>, String> {
    let dtype = field.dtype;
    if dtype == DType::Utf8 {
        return Err(format!("{}: a text command takes no numbers", field.name));
    }
    let bytes = encode(dtype, values);
    let fits = dtype.is_float()
        || dtype == DType::Bool
        || decode(dtype, &bytes)
            .iter()
            .zip(values)
            .all(|(packed, value)| *packed == value.round());
    if fits {
        Ok(bytes)
    } else {
        // No value in the message: float formatting would add ~16 KB to the .wasm.
        Err(format!(
            "{}: a value does not fit {}",
            field.name,
            dtype.name()
        ))
    }
}

pub fn pack_command(command: &CommandSpec, values: &[f64]) -> Result<Vec<u8>, String> {
    let layout = command.layout()?;
    let mut fields: Vec<Vec<u8>> = Vec::with_capacity(command.fields.len());
    let mut rest = values;
    for field in &command.fields {
        let n = field
            .elements()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or("field too large")?;
        if rest.len() < n {
            return Err(format!(
                "{} values for {} elements ({})",
                values.len(),
                command
                    .fields
                    .iter()
                    .filter_map(FieldSpec::elements)
                    .sum::<u64>(),
                command
                    .fields
                    .iter()
                    .map(|f| format!("{} {}{:?}", f.name, f.dtype.name(), f.shape))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        let (mine, tail) = rest.split_at(n);
        fields.push(field_bytes(field, mine)?);
        rest = tail;
    }
    if !rest.is_empty() {
        return Err(format!("{} values too many", rest.len()));
    }
    let refs: Vec<&[u8]> = fields.iter().map(Vec::as_slice).collect();
    layout.pack(&refs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_split_into_robot_part_and_applied() {
        let (robot, part, applied) = split_path("arm7/arm/_applied").expect("path");
        assert_eq!((robot.as_str(), part, applied), ("arm7", "arm", true));
        let (_, part, applied) = split_path("arm7/scene/cam").expect("path");
        assert_eq!((part, applied), ("scene/cam", false));
        assert!(split_path("arm7").is_none());
        assert!(split_path("arm7/").is_none());
        assert!(split_path("a b/arm").is_none());
    }

    fn command(fields: Vec<FieldSpec>) -> CommandSpec {
        CommandSpec {
            mode: "position".into(),
            fields,
            limits: Vec::new(),
            safe_behavior: "stop".into(),
            hold_max: CommandSpec::DEFAULT_HOLD_MAX,
            max_action_age: CommandSpec::DEFAULT_MAX_ACTION_AGE,
            max_clock_error: CommandSpec::default_max_clock_error(
                CommandSpec::DEFAULT_MAX_ACTION_AGE,
            ),
            merge: rlmesh_protocol::wire::MergePolicy::Replace,
            reference: String::new(),
            group: None,
            binary: false,
            hold_last: true,
            latch: false,
        }
    }

    #[test]
    fn values_pack_at_the_layout_and_come_back() {
        let command = command(vec![
            FieldSpec::new("pos", DType::F32, &[3]),
            FieldSpec::new("on", DType::Bool, &[]),
        ]);
        let packed = pack_command(&command, &[1.0, 2.0, 3.0, 1.0]).expect("packed");
        assert_eq!(packed.len(), 24);
        let mut out = Vec::new();
        let layout = command.layout().expect("layout");
        unpack_f64(&command.fields, &layout, &packed, &mut out);
        assert_eq!(out, vec![1.0, 2.0, 3.0, 1.0]);
        assert!(pack_command(&command, &[1.0]).is_err());
        assert!(pack_command(&command, &[1.0, 2.0, 3.0, 1.0, 5.0]).is_err());
    }

    #[test]
    fn a_half_between_two_float16_values_packs_to_the_even_one() {
        let command = command(vec![FieldSpec::new("pos", DType::F16, &[4])]);
        let ulp = 2f64.powi(-10);
        let values = [1.0 + ulp / 2.0, 1.0 + ulp * 1.5, -1.0 - ulp / 2.0, 1e-7];
        let packed = pack_command(&command, &values).expect("packed");
        let halves: Vec<u16> = packed
            .as_chunks()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b))
            .collect();
        assert_eq!(halves, [0x3c00, 0x3c02, 0xbc00, 0x0002]);
    }

    #[test]
    fn a_number_an_integer_field_cannot_hold_is_refused() {
        let command = command(vec![FieldSpec::new("level", DType::U8, &[])]);
        assert_eq!(pack_command(&command, &[254.6]).expect("packed")[0], 255);
        for value in [256.0, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                pack_command(&command, &[value]),
                Err("level: a value does not fit uint8".into()),
                "{value}"
            );
        }
    }
}
