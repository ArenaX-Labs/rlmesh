use core::time::Duration;

use crate::wire::{FieldLimit, FieldSpec, MergePolicy};

use super::*;

fn command(fields: Vec<FieldSpec>, limits: Vec<FieldLimit>, binary: bool) -> CommandSpec {
    CommandSpec {
        mode: "delta".into(),
        fields,
        limits,
        safe_behavior: "stop".into(),
        hold_max: Duration::from_millis(100),
        max_action_age: Duration::from_millis(200),
        max_clock_error: Duration::from_millis(50),
        merge: MergePolicy::Replace,
        reference: "current".into(),
        group: None,
        binary,
        hold_last: false,
        latch: false,
    }
}

fn f32s(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn values(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn rot(name: &str, width: u32, encoding: &str) -> FieldSpec {
    let mut field = FieldSpec::new(name, DType::F32, &[width]);
    field.rotation = encoding.into();
    field
}

#[test]
fn limits_clamp_and_norm_bounds_scale_without_touching_valid_actions() {
    let check = CommandCheck::new(&command(
        vec![
            FieldSpec::new("pos", DType::F32, &[3]),
            FieldSpec::new("dpos", DType::F32, &[3]),
        ],
        vec![
            FieldLimit {
                field: "pos".into(),
                low: vec![-1.0, -2.0, -3.0],
                high: vec![1.0, 2.0, 3.0],
                max_norm: None,
            },
            FieldLimit {
                field: "dpos".into(),
                low: Vec::new(),
                high: Vec::new(),
                max_norm: Some(0.1),
            },
        ],
        false,
    ))
    .expect("check");
    assert_eq!(
        check.stride(),
        32,
        "two 12-byte fields at 8-aligned offsets"
    );
    let mut action = f32s(&[5.0, -5.0, 0.5]);
    action.extend([0; 4]);
    action.extend(f32s(&[0.3, 0.4, 0.0]));
    action.extend([0; 4]);
    let mut ok = f32s(&[0.1, 0.2, 0.3]);
    ok.extend([0; 4]);
    ok.extend(f32s(&[0.01, 0.0, 0.0]));
    ok.extend([0; 4]);
    let both = Bytes::from([action, ok.clone()].concat());
    let checked = check.check(&both, 2).expect("valid");
    assert_eq!(checked.clamped, 1, "one action of two");
    assert_eq!(values(&checked.actions[0..12]), vec![1.0, -2.0, 0.5]);
    let scaled = values(&checked.actions[16..28]);
    assert!((scaled[0] - 0.06).abs() < 1e-6 && (scaled[1] - 0.08).abs() < 1e-6);
    assert_eq!(
        &checked.actions[32..],
        &ok[..],
        "the valid action is untouched"
    );
    assert_eq!(
        check.check(&both, 3).map(|_| ()),
        Err(ActionError::Length {
            bytes: 64,
            count: 3,
            stride: 32
        }),
        "a length mismatch"
    );
}

#[test]
fn rotations_are_validated_and_quaternions_renormalised() {
    let check = CommandCheck::new(&command(
        vec![rot("q", 4, "quat_xyzw"), rot("r", 3, "axis_angle")],
        Vec::new(),
        false,
    ))
    .expect("check");
    let action = |q: [f32; 4], r: [f32; 3]| {
        let mut a = f32s(&q);
        a.extend(f32s(&r));
        a.extend([0; 4]);
        Bytes::from(a)
    };
    let nearly = check
        .check(&action([0.0, 0.0, 0.0, 1.0005], [0.0, 0.0, 3.0]), 1)
        .expect("within tolerance");
    let q = values(&nearly.actions[0..16]);
    assert!((q[3] - 1.0).abs() < 1e-6, "renormalised: {q:?}");
    assert_eq!(nearly.clamped, 0, "renormalising is not clamping");
    let wrapped = check
        .check(&action([0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 6.083]), 1)
        .expect("a rotation vector up to 2π");
    let r = values(&wrapped.actions[16..28]);
    assert!(
        (f64::from(r[2]) - (6.083 - core::f64::consts::TAU)).abs() < 1e-5,
        "wrapped to the same rotation: {r:?}"
    );
    for (bad, error) in [
        (
            action([0.0, 0.0, 0.0, 1.01], [0.0; 3]),
            ActionError::Rotation(Rotation::QuatXyzw),
        ),
        (
            action([0.0; 4], [0.0; 3]),
            ActionError::Rotation(Rotation::QuatXyzw),
        ),
        (
            action([0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 6.3]),
            ActionError::Rotation(Rotation::AxisAngle),
        ),
        (
            action([0.0, 0.0, 0.0, f32::NAN], [0.0; 3]),
            ActionError::NonFinite,
        ),
    ] {
        assert_eq!(check.check(&bad, 1).map(|_| ()), Err(error), "{bad:?}");
    }
    let six = CommandCheck::new(&command(
        vec![rot("m", 6, "rot6d"), rot("n", 6, "rot6d_rowmajor")],
        Vec::new(),
        false,
    ))
    .expect("check");
    let mut good = f32s(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    good.extend(f32s(&[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]));
    assert!(six.check(&Bytes::from(good), 1).is_ok());
    let mut skew = f32s(&[1.0, 0.0, 0.0, 0.5, 1.0, 0.0]);
    skew.extend(f32s(&[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]));
    assert_eq!(
        six.check(&Bytes::from(skew), 1).map(|_| ()),
        Err(ActionError::Rotation(Rotation::Rot6d))
    );
    let matrix = CommandCheck::new(&command(
        vec![{
            let mut m = FieldSpec::new("m", DType::F64, &[3, 3]);
            m.rotation = "matrix".into();
            m
        }],
        Vec::new(),
        false,
    ))
    .expect("check");
    let identity: Vec<u8> = [1.0_f64, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert!(matrix.check(&Bytes::from(identity), 1).is_ok());
}

#[test]
fn binary_parts_snap_and_bools_must_be_zero_or_one() {
    let check = CommandCheck::new(&command(
        vec![
            FieldSpec::new("pos", DType::F32, &[1]),
            FieldSpec::new("on", DType::Bool, &[]),
        ],
        Vec::new(),
        true,
    ))
    .expect("check");
    let action = |pos: f32, on: u8| {
        let mut a = f32s(&[pos]);
        a.extend([0; 4]);
        a.push(on);
        a.extend([0; 7]);
        Bytes::from(a)
    };
    let checked = check.check(&action(0.7, 1), 1).expect("valid");
    assert_eq!(values(&checked.actions[0..4]), vec![1.0]);
    assert_eq!(checked.clamped, 1);
    assert_eq!(
        check.check(&action(0.2, 2), 1).map(|_| ()),
        Err(ActionError::Bool)
    );
    assert_eq!(
        ActionError::Rotation(Rotation::Rot6d).to_string(),
        "an invalid rot6d rotation"
    );
    let plain = CommandCheck::new(&command(
        vec![FieldSpec::new("v", DType::F32, &[6])],
        Vec::new(),
        false,
    ))
    .expect("check");
    let zeros = Bytes::from(vec![0_u8; 24]);
    let checked = plain.check(&zeros, 1).expect("valid");
    assert_eq!(checked.actions.as_ptr(), zeros.as_ptr(), "no copy");
}
