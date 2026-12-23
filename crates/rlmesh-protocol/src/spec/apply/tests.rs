use super::*;
use crate::spec::{Binding, ControllerSpec, RunOptions, bind, normalise};
use crate::wire::ChannelId;
use crate::wire::ParticipantId;
use crate::wire::version::SPEC_VERSION;

fn bound(robot: &str, controller: &str) -> Binding {
    let mut parts =
        normalise(&ParticipantId::new("bot").expect("id"), SPEC_VERSION, robot).expect("robot");
    let mut next = 0;
    for part in &mut parts {
        next += 1;
        part.channel = ChannelId(next);
        if part.command.is_some() {
            next += 1;
            part.applied_channel = Some(ChannelId(next));
        }
    }
    let spec = ControllerSpec::parse(controller).expect("controller");
    bind(&spec, &parts, &RunOptions::named("test")).unwrap_or_else(|e| panic!("{e}"))
}

fn input(b: &Binding, entry: &str, samples: &[&[u8]]) -> Vec<f64> {
    match b
        .input(entry)
        .expect("entry")
        .apply(samples)
        .expect("apply")
    {
        Value::Tensor(t) => t.to_f64(),
        other => panic!("not a tensor: {other:?}"),
    }
}

fn packed(fields: &[FieldSpec], values: &[&[f64]]) -> Vec<u8> {
    let layout = Layout::of(fields).expect("layout");
    let mut sample = vec![0_u8; layout.stride().expect("packed")];
    for (i, v) in values.iter().enumerate() {
        sample[layout.field(i).expect("field")].copy_from_slice(&encode(fields[i].dtype, v));
    }
    sample
}

fn fields<'a>(b: &'a Binding, entry: &str) -> &'a [FieldSpec] {
    &b.input(entry)
        .expect("entry")
        .part
        .as_ref()
        .expect("part")
        .fields
}

const GRIPPER: &str = r#"{"gripper": {"kind": "gripper", "hz": 10, "command": "position",
    "safe": "hold", "width_m": [0.0, 0.08]}}"#;

#[test]
fn unpacked_actions_are_one_array_per_command_field() {
    let fields = [
        FieldSpec::new("pos", DType::F32, &[2]),
        FieldSpec::new("open", DType::Bool, &[]),
    ];
    let layout = Layout::of(&fields).expect("layout");
    let stride = layout.stride().expect("packed");
    let mut packed = vec![0_u8; 3 * stride];
    for (i, action) in packed.chunks_exact_mut(stride).enumerate() {
        let pos = encode(DType::F32, &[i as f64, -(i as f64)]);
        action[layout.field(0).expect("pos")].copy_from_slice(&pos);
        action[layout.field(1).expect("open")][0] = u8::from(i == 1);
    }
    let Value::Dict(unpacked) = unpack_actions(&fields, &packed).expect("unpack") else {
        panic!("a dict");
    };
    let (name, pos) = &unpacked[0];
    assert_eq!((name.as_str(), pos.shape.as_slice()), ("pos", &[3, 2][..]));
    assert_eq!(pos.to_f64(), [0.0, -0.0, 1.0, -1.0, 2.0, -2.0]);
    let (name, open) = &unpacked[1];
    assert_eq!((name.as_str(), open.shape.as_slice()), ("open", &[3][..]));
    assert_eq!(open.data, [0, 1, 0]);
    assert!(unpack_actions(&fields, &packed[1..]).is_err());
}

#[test]
fn casts_round_half_away_from_zero_and_saturate() {
    assert_eq!(
        encode(DType::I8, &[2.5, -2.5, 300.0, -300.0, f64::NAN]),
        [3, 253, 127, 128, 0]
    );
    assert_eq!(encode(DType::U8, &[254.5, -1.0]), [255, 0]);
    for x in [
        0.0,
        1.0,
        -2.5,
        65504.0,
        0.000_061_035_156_25,
        2f64.powi(-24),
        -2f64.powi(-15),
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        assert_eq!(f16_to_f64(f64_to_f16(x)), x, "{x}");
    }
    assert!(f16_to_f64(f64_to_f16(1e6)).is_infinite());
    assert_eq!(f64_to_f16(1e300), 0x7C00, "past f32 is still infinity");
    assert_eq!(f64_to_f16(-1e39), 0xFC00);
    let below = 1.0 + 2f64.powi(-11) - 2f64.powi(-40);
    assert_eq!(f64_to_f16(below), 0x3C00, "just under a tie rounds down");
    assert_eq!(f64_to_f16(-below), 0xBC00);
    let below_odd = 1.0 + 3.0 * 2f64.powi(-11) - 2f64.powi(-40);
    assert_eq!(f64_to_f16(below_odd), 0x3C01);
    let above = 1.0 + 2f64.powi(-11) + 2f64.powi(-25);
    assert_eq!(f64_to_f16(above), 0x3C01);
    let odd_above = 1.0 + 2f64.powi(-11) + 2f64.powi(-23) + 2f64.powi(-30);
    assert_eq!(f64_to_f16(odd_above), 0x3C01);
    assert_eq!(
        encode(DType::Bool, &[0.0, 2.0, -1.0, f64::NAN]),
        [0, 1, 1, 0]
    );
    assert_eq!(
        decode(DType::I16, &encode(DType::I16, &[-40000.0, 40000.0, -2.5])),
        [-32768.0, 32767.0, -3.0]
    );
    assert_eq!(f64_to_f16(2f64.powi(-25)), 0, "a tie rounds to even");
    assert_eq!(
        f64_to_f16(3.0 * 2f64.powi(-25)),
        0x0002,
        "a tie rounds to even"
    );
    assert_eq!(f64_to_f16(2f64.powi(-25) * 1.01), 0x0001);
    assert!(f16_to_f64(f64_to_f16(f64::NAN)).is_nan());
    assert_eq!(decode(DType::I16, &(-7_i16).to_le_bytes()), [-7.0]);
}

#[test]
fn gripper_metres_and_ranges_rescale_linearly_onto_the_declared_span() {
    let b = bound(
        GRIPPER,
        r#"{"hz": 10, "inputs": {"m": {"kind": "gripper", "at": "gripper", "units": {"pos": "m"}},
            "r": {"kind": "gripper", "at": "gripper", "range": [-1, 1]}},
            "allow": ["units", "rescale"]}"#,
    );
    let samples: Vec<Vec<u8>> = [0.0, 0.25, 1.0]
        .iter()
        .map(|x| packed(fields(&b, "m"), &[&[*x]]))
        .collect();
    let metres: Vec<f64> = samples.iter().flat_map(|s| input(&b, "m", &[s])).collect();
    let ranged: Vec<f64> = samples.iter().flat_map(|s| input(&b, "r", &[s])).collect();
    assert_eq!(metres, [0.0, 0.02, 0.08].map(|x: f64| f64::from(x as f32)));
    assert_eq!(ranged, [-1.0, -0.5, 1.0]);
}

#[test]
fn a_gripper_action_in_metres_packs_onto_the_normalised_command() {
    let b = bound(
        GRIPPER,
        r#"{"hz": 10, "actions": {"g": {"kind": "gripper", "at": "gripper", "units": {"pos": "m"},
            "chunk": 3}}, "allow": ["units"]}"#,
    );
    let g = b.action("g").expect("g");
    let chunk = Tensor::from_f64(DType::F32, vec![3, 1], &[0.0, 0.02, 0.08]);
    let packed = g.pack(&Value::Tensor(chunk)).expect("pack");
    assert_eq!(unpacked(&packed, g), [("pos".into(), vec![0.0, 0.25, 1.0])]);
}

#[test]
fn an_applied_input_reads_the_command_fields() {
    let b = bound(
        r#"{"arm": {"kind": "joints", "count": 2, "fields": ["pos", "vel"], "hz": 10,
            "command": "position", "safe": "hold"}}"#,
        r#"{"hz": 10, "inputs": {"last": {"kind": "joints", "at": "arm", "source": "applied",
            "fields": ["pos"], "count": 2}}}"#,
    );
    let part = b.input("last").expect("last").part.as_ref().expect("part");
    let sample = packed(
        &part.command.as_ref().expect("command").fields,
        &[&[0.5, -2.0]],
    );
    assert_eq!(input(&b, "last", &[&sample]), [0.5, -2.0]);
}

#[test]
fn depth_millimetres_read_as_metres_and_zero_as_nan() {
    let b = bound(
        r#"{"d": {"kind": "depth", "width": 3, "height": 1, "hz": 10, "dtype": "uint16"}}"#,
        r#"{"hz": 10, "inputs": {"d": {"kind": "depth", "at": "d"}}, "allow": ["units"]}"#,
    );
    let sample = encode(DType::U16, &[1500.0, 0.0, 250.0]);
    let metres = input(&b, "d", &[&sample]);
    assert_eq!((metres[0], metres[2]), (1.5, 0.25));
    assert!(metres[1].is_nan());
}

#[test]
fn a_blank_camera_fills_each_channel_in_either_layout() {
    let b = bound(
        r#"{"cam": {"kind": "camera", "width": 2, "height": 2, "hz": 10}}"#,
        r#"{"hz": 10, "inputs": {
            "hwc": {"kind": "camera", "at": "nope", "optional": true, "size": [2, 2], "offset": [1, 2, 3]},
            "chw": {"kind": "camera", "at": "nope", "optional": true, "size": [2, 2], "offset": [1, 2, 3],
                "layout": "chw"}},
            "allow": ["blank"]}"#,
    );
    assert_eq!(input(&b, "hwc", &[]), [1.0, 2.0, 3.0].repeat(4));
    let tall = bound(
        r#"{"cam": {"kind": "camera", "width": 2, "height": 2, "hz": 10}}"#,
        r#"{"hz": 10, "inputs": {"hwc": {"kind": "camera", "at": "nope", "optional": true,
            "size": [3, 2], "offset": [1, 2, 3]}}, "allow": ["blank"]}"#,
    );
    assert_eq!(
        input(&tall, "hwc", &[]),
        [1.0, 2.0, 3.0].repeat(6),
        "three rows are not three channels"
    );
    assert_eq!(
        input(&b, "chw", &[]),
        [[1.0; 4], [2.0; 4], [3.0; 4]].concat()
    );
}

#[test]
fn a_blank_camera_has_the_type_and_the_frames_of_a_bound_one() {
    let cameras = |at: &str| {
        let entry = |more: &str| {
            format!(
                r#"{{"kind": "camera", "at": "{at}", "optional": true, "size": [2, 2],
                    "layout": "chw"{more}}}"#
            )
        };
        bound(
            r#"{"cam": {"kind": "camera", "width": 2, "height": 2, "hz": 10, "send": "every"}}"#,
            &format!(
                r#"{{"hz": 10, "inputs": {{"plain": {}, "ranged": {}, "bytes": {}, "frames": {}}},
                    "allow": ["blank", "rescale"]}}"#,
                entry(""),
                entry(r#", "range": [-1, 1]"#),
                entry(r#", "dtype": "uint8", "scale": 2"#),
                entry(r#", "offset": [-1, -2, -3], "history": 2"#),
            ),
        )
    };
    let (there, blank) = (cameras("cam"), cameras("nope"));
    for name in ["plain", "ranged", "bytes", "frames"] {
        let delivers = |b: &Binding| b.input(name).expect("entry").delivers.to_string();
        assert_eq!(delivers(&blank), delivers(&there), "{name}");
    }
    let frame = [[-1.0; 4], [-2.0; 4], [-3.0; 4]].concat();
    assert_eq!(input(&blank, "frames", &[]), frame.repeat(2));
}

#[test]
fn a_unit_change_or_cast_touches_only_its_field() {
    let b = bound(
        &GRIPPER.replace(
            "}}",
            r#"}, "tcp": {"kind": "pose", "frame": "b", "child": "t", "hz": 10}}"#,
        ),
        r#"{"hz": 10, "inputs": {"p": {"kind": "pose", "at": "tcp", "fields": ["pos", "rot"],
            "units": {"pos": "mm"}}, "g": {"kind": "gripper", "at": "gripper", "dtype": "float64"}},
            "allow": ["units"]}"#,
    );
    let pose = packed(
        fields(&b, "p"),
        &[&[0.5, -0.25, 2.0], &[0.0, 0.0, 0.0, 1.0]],
    );
    assert_eq!(
        input(&b, "p", &[&pose]),
        [500.0, -250.0, 2000.0, 0.0, 0.0, 0.0, 1.0]
    );
    let g = b
        .input("g")
        .expect("g")
        .apply(&[&packed(fields(&b, "g"), &[&[0.25]])]);
    let Ok(Value::Tensor(t)) = g else {
        panic!("{g:?}");
    };
    assert_eq!((t.dtype, t.to_f64()), (DType::F64, vec![0.25]));
}

#[test]
fn fields_deliver_by_name_and_untouched_integers_keep_their_bytes() {
    let schema = r#"{"n": ["uint64", [1]], "xy": ["float32", [2, 2]]}"#;
    let b = bound(
        &format!(r#"{{"c": {{"kind": "count/x", "hz": 10, "fields": {schema}}}}}"#),
        &format!(
            r#"{{"hz": 10, "inputs": {{"c": {{"kind": "count/x", "at": "c", "fields": {schema}}}}}}}"#
        ),
    );
    let big = (1_u64 << 53) + 1;
    let mut sample = packed(fields(&b, "c"), &[&[0.0], &[1.0, 2.0, 3.0, 4.0]]);
    let layout = Layout::of(fields(&b, "c")).expect("layout");
    sample[layout.field(0).expect("n")].copy_from_slice(&big.to_le_bytes());
    let Ok(Value::Dict(dict)) = b.input("c").expect("c").apply(&[&sample]) else {
        panic!("a dict");
    };
    let names: Vec<&str> = dict.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["n", "xy"]);
    assert_eq!(dict[0].1.data, big.to_le_bytes());
    assert_eq!(dict[1].1.to_f64(), [1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn text_delivers_its_sample_as_a_string() {
    let b = bound(
        r#"{"task": {"kind": "text"}}"#,
        r#"{"hz": 10, "inputs": {"t": {"kind": "text", "at": "task"}}}"#,
    );
    let text = b.input("t").expect("t").apply(&[b"pick up the cup"]);
    assert_eq!(text, Ok(Value::Text("pick up the cup".into())));
}

#[test]
fn a_camera_is_cropped_swapped_and_offset_per_channel() {
    let b = bound(
        r#"{"cam": {"kind": "camera", "width": 4, "height": 4, "hz": 10}}"#,
        r#"{"hz": 10, "inputs": {
            "pre": {"kind": "camera", "at": "cam", "crop": 0.5, "format": "bgr8",
                "offset": [1000, 2000, 3000]},
            "cast": {"kind": "camera", "at": "cam", "dtype": "float32"}},
            "allow": ["bgr"]}"#,
    );
    let pixel = |r: usize, c: usize, k: usize| (10 * r + c + 100 * k) as f64;
    let frame: Vec<u8> = (0..4 * 4 * 3)
        .map(|i| pixel(i / 12, i / 3 % 4, i % 3) as u8)
        .collect();
    let mut want = Vec::new();
    for (r, c) in [(1, 1), (1, 2), (2, 1), (2, 2)] {
        want.extend([
            pixel(r, c, 2) + 1000.0,
            pixel(r, c, 1) + 2000.0,
            pixel(r, c, 0) + 3000.0,
        ]);
    }
    assert_eq!(input(&b, "pre", &[&frame]), want);
    let cast = b.input("cast").expect("cast").apply(&[&frame]);
    let Ok(Value::Tensor(t)) = cast else {
        panic!("{cast:?}");
    };
    assert_eq!(t.dtype, DType::F32);
    assert_eq!(
        t.to_f64(),
        frame.iter().map(|v| f64::from(*v)).collect::<Vec<_>>()
    );
}

#[test]
fn a_depth_image_rotates_crops_pads_with_nan_and_scales() {
    let b = bound(
        r#"{"d": {"kind": "depth", "width": 4, "height": 2, "hz": 10}}"#,
        r#"{"hz": 10, "inputs": {"d": {"kind": "depth", "at": "d", "upside_down": true, "crop": 0.5,
            "size": [1, 4],
            "scale": [2]}}, "allow": ["rotate180", "resize", "pad"]}"#,
    );
    let sample = encode(DType::F32, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let depth = input(&b, "d", &[&sample]);
    assert_eq!(depth.len(), 4);
    assert!(depth[0].is_nan() && depth[3].is_nan(), "{depth:?}");
    assert_eq!(depth[1..3], [14.0, 12.0]);
}

fn unpacked(packed: &[u8], row: &ActionRow) -> Vec<(String, Vec<f64>)> {
    let command = row
        .part
        .as_ref()
        .and_then(|p| p.command.as_ref())
        .expect("command");
    let Ok(Value::Dict(dict)) = unpack_actions(&command.fields, packed) else {
        panic!("a dict");
    };
    dict.into_iter().map(|(n, t)| (n, t.to_f64())).collect()
}

fn f32s(values: &[f64]) -> Vec<f64> {
    values.iter().map(|x| f64::from(*x as f32)).collect()
}

#[test]
fn a_pose_chunk_packs_each_action_and_converts_only_the_unit_field() {
    let b = bound(
        r#"{"tcp": {"kind": "pose", "frame": "b", "child": "t", "hz": 10, "command": "delta",
            "reference": "current", "safe": "stop"}}"#,
        r#"{"hz": 10, "actions": {"p": {"kind": "pose", "at": "tcp", "command": "delta",
            "reference": "current", "units": {"pos": "mm"}, "chunk": 2}}, "allow": ["units"]}"#,
    );
    let p = b.action("p").expect("p");
    let chunk = [
        100.0, 200.0, 300.0, 0.1, 0.2, 0.3, 400.0, 500.0, 600.0, 0.4, 0.5, 0.6,
    ];
    let packed = p
        .pack(&Value::Tensor(Tensor::from_f64(
            DType::F32,
            vec![2, 6],
            &chunk,
        )))
        .expect("pack");
    assert_eq!(
        unpacked(&packed, p),
        [
            ("pos".into(), f32s(&[0.1, 0.2, 0.3, 0.4, 0.5, 0.6])),
            ("rot".into(), f32s(&[0.1, 0.2, 0.3, 0.4, 0.5, 0.6])),
        ]
    );
}

#[test]
fn a_pose_chunk_with_the_models_rotation_encoding_packs_as_the_commands() {
    let quarter = core::f64::consts::FRAC_PI_2;
    let (s, c) = (
        core::f64::consts::FRAC_1_SQRT_2,
        core::f64::consts::FRAC_1_SQRT_2,
    );
    for (rotation, turn) in [
        ("quat_xyzw", vec![0.0, 0.0, s, c]),
        ("quat_wxyz", vec![c, 0.0, 0.0, s]),
        ("rot6d", vec![0.0, 1.0, 0.0, -1.0, 0.0, 0.0]),
    ] {
        let b = bound(
            r#"{"tcp": {"kind": "pose", "frame": "b", "child": "t", "hz": 10, "command": "delta",
                "reference": "current", "safe": "stop"}}"#,
            &format!(
                r#"{{"hz": 10, "actions": {{"p": {{"kind": "pose", "at": "tcp", "command": "delta",
                    "reference": "current", "rotation": "{rotation}", "chunk": 2}}}},
                    "allow": ["rotation"]}}"#
            ),
        );
        let p = b.action("p").expect("p");
        let width = 3 + turn.len() as u32;
        let chunk: Vec<f64> = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
            .iter()
            .flat_map(|pos| pos.iter().chain(&turn).copied())
            .collect();
        let tensor = Tensor::from_f64(DType::F32, vec![2, width], &chunk);
        let packed = p.pack(&Value::Tensor(tensor)).expect(rotation);
        let fields = unpacked(&packed, p);
        assert_eq!(
            fields[0],
            ("pos".into(), f32s(&[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]))
        );
        let (name, rot) = &fields[1];
        assert_eq!(name, "rot");
        for (got, want) in rot.iter().zip([0.0, 0.0, quarter, 0.0, 0.0, quarter]) {
            assert!((got - want).abs() < 1e-6, "{rotation}: {rot:?}");
        }
        assert_eq!(rot.len(), 6, "{rotation}");
    }
}

#[test]
fn a_dict_chunk_packs_by_name_and_unpacks_to_the_same_arrays() {
    let schema = r#"{"a": ["float32", [2]], "b": ["uint8", []]}"#;
    let b = bound(
        &format!(
            r#"{{"rig": {{"kind": "rig/x", "hz": 10, "fields": {schema}, "command": "set",
                "safe": "hold"}}}}"#
        ),
        &format!(
            r#"{{"hz": 10, "actions": {{"r": {{"kind": "rig/x", "at": "rig", "command": "set",
                "fields": {schema}, "chunk": 2}}}}}}"#
        ),
    );
    let r = b.action("r").expect("r");
    let a = Tensor::from_f64(DType::F32, vec![2, 2], &[1.0, 2.0, 3.0, 4.0]);
    let flags = Tensor::from_f64(DType::U8, vec![2], &[7.0, 9.0]);
    let chunk = Value::Dict(vec![("b".into(), flags.clone()), ("a".into(), a.clone())]);
    let packed = r.pack(&chunk).expect("pack");
    assert_eq!(
        unpacked(&packed, r),
        [
            ("a".into(), vec![1.0, 2.0, 3.0, 4.0]),
            ("b".into(), vec![7.0, 9.0])
        ]
    );
    let short = Tensor::from_f64(DType::F32, vec![1, 2], &[1.0, 2.0]);
    assert!(
        r.pack(&Value::Dict(vec![("a".into(), short), ("b".into(), flags)]))
            .is_err()
    );
}

#[test]
fn a_range_reaches_the_declared_one_whatever_unit_either_side_is_in() {
    let joints = |mode: &str, field: &str, more: &str| {
        format!(
            r#""kind": "joints", "count": 1, "fields": ["{field}"], "command": "{mode}",
                "safe": "stop"{more}"#
        )
    };
    let pos = joints("position", "pos", "");
    let slide = joints("position", "pos", r#", "prismatic": true"#);
    let vel = joints("velocity", "vel", "");
    let effort = joints("torque", "effort", "");
    let grip = r#""kind": "gripper", "command": "position", "safe": "stop""#.to_string();
    let wide = format!(r#"{grip}, "width_m": [0.02, 0.1]"#);
    let turns: &[&str] = &["", "rad", "deg"];
    let lengths: &[&str] = &["", "m", "mm"];
    let opens: &[&str] = &["", "normalized", "m"];
    for (part, field, unit, declared, units) in [
        (&pos, "pos", "rad", Some((-3.0, 1.0)), turns),
        (&pos, "pos", "deg", Some((-180.0, 90.0)), turns),
        (&slide, "pos", "m", Some((0.0, 0.5)), lengths),
        (&slide, "pos", "mm", Some((-100.0, 500.0)), lengths),
        (&vel, "vel", "rad/s", Some((-2.0, 2.0)), &["", "deg/s"]),
        (&vel, "vel", "deg/s", Some((-90.0, 180.0)), &["", "deg/s"]),
        (&effort, "effort", "N*m", Some((-30.0, 30.0)), &[""]),
        (&grip, "pos", "normalized", None, &["", "normalized"]),
        (&wide, "pos", "m", None, opens),
    ] {
        let range = declared.map_or(String::new(), |(low, high)| {
            format!(r#", "range": {{"{field}": [{low}, {high}]}}"#)
        });
        let robot =
            format!(r#"{{"p": {{{part}, "hz": 10, "units": {{"{field}": "{unit}"}}{range}}}}}"#);
        let (low, high) = declared.unwrap_or(match unit {
            "m" => (0.02, 0.1),
            _ => (0.0, 1.0),
        });
        let kind = if part.contains("gripper") {
            "gripper"
        } else {
            "joints"
        };
        for own in units {
            let units = match *own {
                "" => String::new(),
                own => format!(r#", "units": {{"{field}": "{own}"}}"#),
            };
            let entry = format!(r#""kind": "{kind}", "at": "p", "range": [-1, 1]{units}"#);
            let b = bound(
                &robot,
                &format!(
                    r#"{{"hz": 10, "inputs": {{"i": {{{entry}}}}},
                        "actions": {{"a": {{{entry}, "chunk": 4}}}}, "allow": ["units", "rescale"]}}"#
                ),
            );
            let models = [-1.0, 0.0, 0.5, 1.0];
            let robots: [f64; 4] = models.map(|v| low + (v + 1.0) / 2.0 * (high - low));
            let close = |got: &[f64], want: &[f64]| {
                let size = want.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                got.iter()
                    .zip(want)
                    .all(|(g, w)| (g - w).abs() <= 1e-5 * size)
            };
            let place = format!("{kind} {field} in {unit}, the model in {own:?}");
            let read: Vec<f64> = robots
                .iter()
                .flat_map(|v| input(&b, "i", &[&packed(fields(&b, "i"), &[&[*v]])]))
                .collect();
            assert!(
                close(&read, &models),
                "{place} reads {robots:?} as {read:?}"
            );
            let a = b.action("a").expect("a");
            let chunk = Tensor::from_f64(DType::F32, vec![4, 1], &models);
            let sent = a.pack(&Value::Tensor(chunk)).expect("pack");
            let sent = &unpacked(&sent, a)[0].1;
            assert!(
                close(sent, &robots),
                "{place} commands {models:?} as {sent:?}"
            );
        }
    }
}

#[test]
fn a_gripper_opens_and_closes_where_its_model_says_in_any_unit() {
    for (part, wide) in [
        ("", (0.0, 1.0)),
        (r#", "units": {"pos": "m"}"#, (0.02, 0.1)),
    ] {
        let robot = format!(
            r#"{{"g": {{"kind": "gripper", "hz": 10, "command": "position", "safe": "stop",
                "width_m": [0.02, 0.1]{part}}}}}"#
        );
        for (own, (closed, open)) in [
            (r#""open": 1, "closed": -1"#, (-1.0, 1.0)),
            (r#""open": 0, "closed": 1"#, (1.0, 0.0)),
            (r#""open": 255, "closed": 0"#, (0.0, 255.0)),
            (
                r#""open": 0.1, "closed": 0.02, "units": {"pos": "m"}"#,
                (0.02, 0.1),
            ),
            (
                r#""open": 0, "closed": 0.05, "units": {"pos": "m"}"#,
                (0.05, 0.0),
            ),
            (r#""open": 0.5"#, (0.0, 0.5)),
            (
                r#""closed": 0.5, "units": {"pos": "normalized"}"#,
                (0.5, 1.0),
            ),
            (r#""units": {"pos": "m"}"#, (0.02, 0.1)),
        ] {
            let b = bound(
                &robot,
                &format!(
                    r#"{{"hz": 10, "actions": {{"g": {{"kind": "gripper", "at": "g", {own},
                        "chunk": 3}}}}, "allow": ["units", "rescale"]}}"#
                ),
            );
            let g = b.action("g").expect("g");
            let ways = [0.0, 0.25, 1.0];
            let models = ways.map(|way| closed + way * (open - closed));
            let chunk = Tensor::from_f64(DType::F32, vec![3, 1], &models);
            let sent = g.pack(&Value::Tensor(chunk)).expect("pack");
            let sent = &unpacked(&sent, g)[0].1;
            for (got, way) in sent.iter().zip(ways) {
                let want = wide.0 + way * (wide.1 - wide.0);
                assert!(
                    (got - want).abs() < 1e-6,
                    "{part} {own}: {models:?} as {sent:?}"
                );
            }
        }
    }
}
