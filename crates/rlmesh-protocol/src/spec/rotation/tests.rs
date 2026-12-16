use super::*;
use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

fn close(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-9)
}

fn one(value: &[f64], from: Rotation, to: Rotation) -> Vec<f64> {
    let mut out = Vec::new();
    convert(value, from, to, &mut out);
    out
}

fn distance(a: &Matrix, b: &Matrix) -> f64 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .map(|(l, r)| (l - r) * (l - r))
        .sum::<f64>()
        .sqrt()
}

#[test]
fn quaternion_order_is_automatic_and_keeps_the_sign() {
    assert_eq!(
        change(Rotation::QuatWxyz, Rotation::QuatXyzw),
        RotationChange::Auto
    );
    assert_eq!(
        change(Rotation::QuatWxyz, Rotation::GravityXyz),
        RotationChange::Allowed
    );
    assert_eq!(
        change(Rotation::GravityXyz, Rotation::Matrix),
        RotationChange::Incompatible
    );
    let mut out = Vec::new();
    convert(
        &[-1.0, 0.0, 0.0, 0.0],
        Rotation::QuatWxyz,
        Rotation::QuatXyzw,
        &mut out,
    );
    assert_eq!(out, [0.0, 0.0, 0.0, -1.0], "sign kept");
}

#[test]
fn a_rotation_vector_past_pi_keeps_its_quaternion_and_comes_back() {
    use Rotation::{AxisAngle, QuatWxyz, QuatXyzw};
    for angle in [PI - 1e-6, PI, PI + 1e-6, 1.5 * PI, FRAC_PI_2, 0.0] {
        let axis = [0.48, -0.6, 0.64];
        let rotvec = axis.map(|c| c * angle);
        let mut quat = Vec::new();
        axis_angle_to_quat(&rotvec, QuatXyzw, &mut quat);
        assert_eq!(quat[3] < 0.0, angle > PI, "{angle}: {quat:?}");
        assert!(close(&one(&quat, QuatXyzw, AxisAngle), &rotvec), "{angle}");
        let mut wxyz = Vec::new();
        axis_angle_to_quat(&rotvec, QuatWxyz, &mut wxyz);
        assert!(
            close(&wxyz, &[quat[3], quat[0], quat[1], quat[2]]),
            "{angle}"
        );
    }
}

#[test]
fn euler_xyz_is_extrinsic_roll_then_pitch_then_yaw() {
    use Rotation::{EulerXyz, Matrix};
    for (row, euler, matrix) in [
        (
            "roll then yaw",
            [FRAC_PI_2, 0.0, FRAC_PI_2],
            [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        ),
        (
            "roll then pitch",
            [FRAC_PI_2, FRAC_PI_2, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, -1.0, -1.0, 0.0, 0.0],
        ),
        (
            "pitch then yaw",
            [0.0, FRAC_PI_2, FRAC_PI_2],
            [0.0, -1.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0],
        ),
        (
            "all three",
            [FRAC_PI_2, PI, FRAC_PI_2],
            [0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0],
        ),
    ] {
        let got = one(&euler, EulerXyz, Matrix);
        assert!(close(&got, &matrix), "{row}: {got:?}");
    }
    let back = one(
        &[0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        Matrix,
        EulerXyz,
    );
    assert!(close(&back, &[FRAC_PI_2, 0.0, FRAC_PI_2]), "{back:?}");
}

#[test]
fn euler_to_matrix_is_pinned_to_the_bit() {
    let m = to_matrix(&[2.5, 0.0, 0.0], Rotation::EulerXyz);
    assert_eq!(m[2][1].to_bits(), 0x3fe3_26af_0dcf_cab0);
}

#[test]
fn a_quaternion_from_another_encoding_has_the_largest_diagonal_sign() {
    use Rotation::{EulerXyz, QuatXyzw};
    let angle = -170_f64.to_radians();
    let q = one(&[angle, 0.0, 0.0], EulerXyz, QuatXyzw);
    let h = angle / 2.0;
    assert!(
        close(&q, &[-math::sin(h), 0.0, 0.0, -math::cos(h)]),
        "{q:?}"
    );
    assert!(q[3] < 0.0, "{q:?}");
}

#[test]
fn every_encoding_round_trips_through_quat_xyzw() {
    let quarter_z = [0.0, 0.0, math::sin(FRAC_PI_4), math::cos(FRAC_PI_4)];
    let axis = [1.0, 2.0, 3.0].map(|c: f64| c / 14_f64.sqrt());
    let (s, c) = math::sin_cos(0.35);
    let general = [axis[0] * s, axis[1] * s, axis[2] * s, c];
    for q in [quarter_z, general] {
        for to in Rotation::ALL.into_iter().filter(|r| r.is_source()) {
            let encoded = one(&q, Rotation::QuatXyzw, to);
            assert_eq!(encoded.len(), to.width() as usize);
            let back = one(&encoded, to, Rotation::QuatXyzw);
            assert!(close(&back, &q), "{to}: {back:?}");
        }
    }
    let rotvec = one(&general, Rotation::QuatXyzw, Rotation::AxisAngle);
    assert!(close(&rotvec, &axis.map(|c| c * 0.7)), "{rotvec:?}");
}

#[test]
fn rot6d_is_orthonormalised_column_by_column() {
    let m = one(
        &[1.0, 2.0, 2.0, 1.0, 0.0, 0.0],
        Rotation::Rot6d,
        Rotation::Matrix,
    );
    let col = |j: usize| [m[j], m[3 + j], m[6 + j]];
    assert!(close(&col(0), &[1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0]), "{m:?}");
    let k = 1.0 / (6.0 * 2_f64.sqrt());
    assert!(close(&col(1), &[8.0 * k, -2.0 * k, -2.0 * k]), "{m:?}");
    let h = core::f64::consts::FRAC_1_SQRT_2;
    assert!(close(&col(2), &[0.0, h, -h]), "b1 × b2: {m:?}");
}

#[test]
fn a_matrix_reads_back_through_its_largest_diagonal_with_that_component_positive() {
    use Rotation::{Matrix, QuatXyzw};
    let (s, c) = math::sin_cos(85_f64.to_radians());
    for axis in [
        [-1.0, 0.3, 0.5],
        [0.3, -1.0, 0.2],
        [0.2, 0.4, -1.0],
        [1.0, -0.3, 0.5],
    ] {
        let n = axis.iter().map(|a| a * a).sum::<f64>().sqrt();
        let q = [axis[0] / n * s, axis[1] / n * s, axis[2] / n * s, c];
        let back = one(&one(&q, QuatXyzw, Matrix), Matrix, QuatXyzw);
        let lead = (0..3)
            .max_by(|&i, &j| q[i].abs().total_cmp(&q[j].abs()))
            .expect("three");
        let sign = q[lead].signum();
        assert!(close(&back, &q.map(|c| c * sign)), "{axis:?}: {back:?}");
    }
    let h = core::f64::consts::FRAC_1_SQRT_2;
    let r3 = 3_f64.sqrt() / 2.0;
    for (m, q) in [
        (
            [1.0, 0.0, 0.0, 0.0, -0.5, r3, 0.0, -r3, -0.5],
            [r3, 0.0, 0.0, -0.5],
        ),
        (
            [0.0, -1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, -1.0],
            [-h, h, 0.0, 0.0],
        ),
        (
            [0.0, 0.0, -1.0, 0.0, -1.0, 0.0, -1.0, 0.0, 0.0],
            [-h, 0.0, h, 0.0],
        ),
        (
            [-1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, -1.0, 0.0],
            [0.0, -h, h, 0.0],
        ),
    ] {
        let got = one(&m, Matrix, QuatXyzw);
        assert!(close(&got, &q), "{m:?}: {got:?}");
    }
}

#[test]
fn a_zero_rotation_vector_and_degenerate_inputs_read_as_the_identity() {
    use Rotation::{AxisAngle, Matrix, QuatXyzw, Rot6d};
    for (value, from) in [
        (&[0.0; 3][..], AxisAngle),
        (&[0.0; 4], QuatXyzw),
        (&[0.0; 6], Rot6d),
    ] {
        let m = one(value, from, Matrix);
        assert!(
            close(&m, &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
            "{from}: {m:?}"
        );
    }
}

#[test]
fn gravity_is_down_in_the_sensor_frame() {
    let down = one(
        &[0.0, 0.0, 0.0, 1.0],
        Rotation::QuatXyzw,
        Rotation::GravityXyz,
    );
    assert!(close(&down, &[0.0, 0.0, -1.0]));
    let rolled = one(
        &[math::sin(FRAC_PI_4), 0.0, 0.0, math::cos(FRAC_PI_4)],
        Rotation::QuatXyzw,
        Rotation::GravityXyz,
    );
    assert!(close(&rolled, &[0.0, -1.0, 0.0]), "{rolled:?}");
    let nose = one(
        &[0.0, FRAC_PI_2, 0.0],
        Rotation::EulerXyz,
        Rotation::GravityXyz,
    );
    assert!(close(&nose, &[1.0, 0.0, 0.0]), "{nose:?}");
}

#[test]
fn axis_angle_keeps_a_quaternions_hemisphere_and_is_minimal_otherwise() {
    use Rotation::{AxisAngle, Matrix, QuatXyzw};
    let q = [0.0, 0.0, 0.1, -0.995];
    let kept = one(&q, QuatXyzw, AxisAngle);
    assert!(kept[2] > PI && kept[2] < 2.0 * PI, "{kept:?}");
    let m: Vec<f64> = to_matrix(&q, QuatXyzw).iter().flatten().copied().collect();
    let minimal = one(&m, Matrix, AxisAngle);
    assert!(minimal[2] < 0.0 && minimal[2].abs() <= PI, "{minimal:?}");
    assert!(
        distance(
            &to_matrix(&kept, AxisAngle),
            &to_matrix(&minimal, AxisAngle)
        ) < 1e-9
    );
}

#[test]
fn matrix_to_axis_angle_is_stable_near_zero_and_pi() {
    use Rotation::{AxisAngle, EulerXyz, Rot6d};
    for offset in [1e-4, 3e-4, 4e-4, 1e-3, 1e-2, 0.5] {
        for angle in [offset, PI - offset, offset - PI] {
            let got = one(&[angle, 0.0, 0.0], EulerXyz, AxisAngle);
            assert!(
                (got[0] - angle).abs() < 1e-9 && got[1].abs() < 1e-9 && got[2].abs() < 1e-9,
                "Rx({angle}) -> {got:?}"
            );
        }
    }
    let half_turn = one(&[1.0, 0.0, 0.0, 0.0, -1.0, 0.0], Rot6d, AxisAngle);
    assert!((half_turn[0].abs() - PI).abs() < 1e-9, "{half_turn:?}");
}

#[test]
fn euler_xyz_pins_yaw_at_gimbal_lock_and_reconstructs_the_rotation() {
    use Rotation::{EulerXyz, QuatXyzw};
    for pitch in [FRAC_PI_2, -FRAC_PI_2] {
        let euler = [0.3, pitch, 1.1];
        let q = one(&euler, EulerXyz, QuatXyzw);
        let back = one(&q, QuatXyzw, EulerXyz);
        assert_eq!(back[2], 0.0, "yaw pinned: {back:?}");
        let d = distance(&to_matrix(&euler, EulerXyz), &to_matrix(&back, EulerXyz));
        assert!(d < 1e-9, "pitch {pitch}: {back:?} is {d} away");
    }
    let q = [0.455_530_7_f32, -0.540_825_07, 0.455_530_7, 0.540_825_07].map(f64::from);
    let euler = one(&q, QuatXyzw, EulerXyz);
    let d = distance(&to_matrix(&q, QuatXyzw), &to_matrix(&euler, EulerXyz));
    assert!(d < 1e-5, "{euler:?} is {d} away");
}

#[test]
fn a_post_rotation_right_multiplies_even_onto_the_same_encoding() {
    use Rotation::{QuatXyzw, Rot6d};
    let post = to_matrix(&[0.0, -1.0, 0.0, 1.0, 0.0, 0.0], Rot6d);
    let mut out = Vec::new();
    convert_with(
        &[0.0, 0.0, 0.0, 1.0],
        QuatXyzw,
        Rot6d,
        Some(&post),
        &mut out,
    );
    assert!(close(&out, &[0.0, -1.0, 0.0, 1.0, 0.0, 0.0]), "{out:?}");
    out.clear();
    convert_with(
        &[0.0, 0.0, 0.0, 1.0],
        QuatXyzw,
        QuatXyzw,
        Some(&post),
        &mut out,
    );
    let h = FRAC_PI_4;
    assert!(
        close(&out, &[0.0, 0.0, -math::sin(h), math::cos(h)]),
        "{out:?}"
    );
}

#[test]
fn rot6d_layouts_are_the_column_block_and_its_row_major_flatten() {
    use Rotation::{QuatXyzw, Rot6d, Rot6dRowMajor};
    let q = [0.0, 0.0, math::sin(FRAC_PI_4), math::cos(FRAC_PI_4)];
    assert!(close(
        &one(&q, QuatXyzw, Rot6d),
        &[0.0, 1.0, 0.0, -1.0, 0.0, 0.0]
    ));
    assert!(close(
        &one(&q, QuatXyzw, Rot6dRowMajor),
        &[0.0, -1.0, 1.0, 0.0, 0.0, 0.0]
    ));
}

#[test]
fn a_quaternion_reads_the_same_at_any_norm_above_the_degenerate_one() {
    use Rotation::{AxisAngle, QuatWxyz, QuatXyzw};
    let quarter_z = [0.0, 0.0, math::sin(FRAC_PI_4), math::cos(FRAC_PI_4)];
    for scale in [1e-6, 3.0] {
        let scaled = quarter_z.map(|c| c * scale);
        let rotvec = one(&scaled, QuatXyzw, AxisAngle);
        assert!(
            close(&rotvec, &[0.0, 0.0, FRAC_PI_2]),
            "{scale}: {rotvec:?}"
        );
        let wxyz = [scaled[3], scaled[0], scaled[1], scaled[2]];
        assert!(close(&one(&wxyz, QuatWxyz, AxisAngle), &rotvec), "{scale}");
    }
}
