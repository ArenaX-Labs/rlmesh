//! What a session declares, as JavaScript sees it, and the value codec.
//!
//! A part's path is `{robot}/{part}`; the commands its robot plays are the stream
//! `{robot}/{part}/_applied`. Numbers cross as `f64`, field by field in declaration order;
//! images and text cross as bytes.

use js_sys::{Array, Object, Reflect};
use rlmesh_protocol::spec::apply::{decode, encode};
use rlmesh_protocol::wire::part::{DType, FieldSpec, Layout};
use rlmesh_protocol::wire::path::APPLIED;
use rlmesh_protocol::wire::{
    AuthoritySnapshot, ChannelPriority, CommandSpec, EdgeMode, Encoding, Mode, PartSpec,
    ParticipantId, StreamSpec,
};
use wasm_bindgen::JsValue;

pub fn set(o: &Object, k: &str, v: impl Into<JsValue>) {
    let _ = Reflect::set(o, &JsValue::from_str(k), &v.into());
}

/// How a stream's value reaches JS: `numbers`, `jpeg`, `rgb8` or `text`.
pub fn format_of(spec: &StreamSpec) -> &'static str {
    match (&spec.layout, spec.encoding, spec.fields.as_slice()) {
        (Layout::Text, ..) => "text",
        (_, Encoding::Jpeg { .. }, _) => "jpeg",
        (_, _, [field]) if field.rgb8_dims().is_some() => "rgb8",
        _ => "numbers",
    }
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

fn fields(specs: &[FieldSpec]) -> Array {
    let field = |f: &FieldSpec| {
        let length = f.elements().unwrap_or(0) as f64;
        let o = Object::new();
        set(&o, "name", f.name.as_str());
        set(&o, "dtype", f.dtype.name());
        set(
            &o,
            "shape",
            f.shape.iter().map(|d| JsValue::from(*d)).collect::<Array>(),
        );
        set(&o, "unit", f.unit.as_str());
        set(&o, "length", length);
        o
    };
    specs.iter().map(field).collect()
}

fn part(snapshot: &AuthoritySnapshot, part: &PartSpec) -> Object {
    let o = Object::new();
    set(&o, "path", format!("{}/{}", part.owner, part.path));
    set(&o, "robot", part.owner.as_str());
    set(&o, "kind", part.kind.as_str());
    set(&o, "hz", part.hz);
    let names = part.names.iter().map(|n| JsValue::from_str(n));
    set(&o, "names", names.collect::<Array>());
    set(&o, "fields", fields(&part.fields));
    let bulk = |s: StreamSpec| s.priority == ChannelPriority::Bulk;
    set(&o, "bulk", part.stream().is_ok_and(bulk));
    if let Some(command) = &part.command {
        let c = Object::new();
        set(&c, "mode", command.mode.as_str());
        set(&c, "hz", part.control_hz);
        set(&c, "fields", fields(&command.fields));
        if let Some(group) = &command.group {
            set(&c, "group", group.as_str());
        }
        set(&o, "command", c);
    }
    if let Some(lease) = snapshot.lease(part.channel) {
        set(&o, "holder", lease.holder.as_str());
    }
    o
}

/// The parts of every robot that is there. The host keeps one that fell silent, as absent.
pub fn parts(snapshot: &AuthoritySnapshot) -> Array {
    let is_here = |p: &&PartSpec| snapshot.participant(&p.owner).is_none_or(|r| r.present);
    let here = snapshot.parts.iter().filter(is_here);
    here.map(|p| part(snapshot, p)).collect()
}

pub fn stream(snapshot: &AuthoritySnapshot, path: &str) -> Option<StreamSpec> {
    let (robot, part_path, applied) = split_path(path)?;
    let part = snapshot.part_at(&robot, part_path)?;
    if applied {
        part.applied_stream()?.ok()
    } else {
        part.stream().ok()
    }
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

pub fn edge_mode_name(mode: EdgeMode) -> &'static str {
    match mode {
        EdgeMode::Idle => "idle",
        EdgeMode::Driving => "driving",
        EdgeMode::Hold => "hold",
        EdgeMode::Safe => "safe",
        EdgeMode::Estop => "estop",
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
