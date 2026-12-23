//! Rotation encodings and the one codec between them.
//!
//! `quat_xyzw` is canonical. `quat_xyzw ↔ quat_wxyz` is a sign-preserving component permutation
//! and is automatic; every other re-encoding needs `allow: rotation`. `gravity_xyz` is a target
//! only: it discards yaw, so nothing converts from it. [`convert`] states the sign conventions;
//! [`axis_angle_to_quat`] is the exact inverse of its quaternion-to-`axis_angle` direction.

#[allow(unused_imports)]
use crate::prelude::*;

use core::fmt;

use crate::math;

/// A rotation encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Rotation {
    /// Unit quaternion, scalar last (canonical).
    QuatXyzw,
    /// Unit quaternion, scalar first (MuJoCo, Isaac, Unitree).
    QuatWxyz,
    /// Rotation vector: axis × angle (rad). Canonical for deltas. Norm at most
    /// π, except converted from a quaternion with w < 0 (see [`convert`]).
    AxisAngle,
    /// The first two rotation-matrix columns, column-major.
    Rot6d,
    /// The same block, row-major.
    Rot6dRowMajor,
    /// Row-major 3×3.
    Matrix,
    /// Roll, pitch, yaw in rad, extrinsic XYZ.
    EulerXyz,
    /// `Rᵀ · (0, 0, -1)` for an orientation `R`. Target only.
    GravityXyz,
}

impl Rotation {
    /// Every encoding.
    pub const ALL: [Self; 8] = [
        Self::QuatXyzw,
        Self::QuatWxyz,
        Self::AxisAngle,
        Self::Rot6d,
        Self::Rot6dRowMajor,
        Self::Matrix,
        Self::EulerXyz,
        Self::GravityXyz,
    ];

    /// Its name in declarations and on the wire.
    pub fn name(self) -> &'static str {
        match self {
            Self::QuatXyzw => "quat_xyzw",
            Self::QuatWxyz => "quat_wxyz",
            Self::AxisAngle => "axis_angle",
            Self::Rot6d => "rot6d",
            Self::Rot6dRowMajor => "rot6d_rowmajor",
            Self::Matrix => "matrix",
            Self::EulerXyz => "euler_xyz",
            Self::GravityXyz => "gravity_xyz",
        }
    }

    /// The encoding `name` names.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|r| r.name() == name)
    }

    /// Elements per rotation.
    pub fn width(self) -> u32 {
        match self {
            Self::QuatXyzw | Self::QuatWxyz => 4,
            Self::AxisAngle | Self::EulerXyz | Self::GravityXyz => 3,
            Self::Rot6d | Self::Rot6dRowMajor => 6,
            Self::Matrix => 9,
        }
    }

    /// Whether it is a quaternion.
    pub fn is_quaternion(self) -> bool {
        matches!(self, Self::QuatXyzw | Self::QuatWxyz)
    }

    /// Whether a source may publish it (everything but `gravity_xyz`).
    pub fn is_source(self) -> bool {
        self != Self::GravityXyz
    }
}

impl fmt::Display for Rotation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// How one encoding becomes another.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RotationChange {
    /// The same encoding.
    Same,
    /// Quaternion component order: automatic.
    Auto,
    /// Any other re-encoding: needs `allow: rotation`.
    Allowed,
    /// Nothing converts from `gravity_xyz`.
    Incompatible,
}

/// The change from `from` to `to`.
pub fn change(from: Rotation, to: Rotation) -> RotationChange {
    if from == to {
        RotationChange::Same
    } else if !from.is_source() {
        RotationChange::Incompatible
    } else if from.is_quaternion() && to.is_quaternion() {
        RotationChange::Auto
    } else {
        RotationChange::Allowed
    }
}

/// A 3×3 rotation matrix, row-major.
pub type Matrix = [[f64; 3]; 3];

const EPS: f64 = 1e-8;
const GIMBAL_EPS: f64 = 1e-4;

/// The identity rotation.
pub fn identity() -> Matrix {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

fn as_xyzw(value: &[f64], from: Rotation) -> [f64; 4] {
    if from == Rotation::QuatWxyz {
        [value[1], value[2], value[3], value[0]]
    } else {
        [value[0], value[1], value[2], value[3]]
    }
}

fn quat_to_axis_angle(q: [f64; 4]) -> [f64; 3] {
    let n = q.iter().map(|c| c * c).sum::<f64>().sqrt();
    if n <= EPS {
        return [0.0; 3];
    }
    let [x, y, z, w] = q.map(|c| c / n);
    let s = (x * x + y * y + z * z).sqrt();
    if s <= EPS {
        return [0.0; 3];
    }
    let k = 2.0 * math::atan2(s, w) / s;
    [x * k, y * k, z * k]
}

/// `value` (one rotation in `from`) as a matrix. `gravity_xyz` is no source
/// ([`Rotation::is_source`]); it reads as the identity.
pub fn to_matrix(value: &[f64], from: Rotation) -> Matrix {
    match from {
        Rotation::QuatXyzw | Rotation::QuatWxyz => {
            let n = as_xyzw(value, from)
                .iter()
                .map(|c| c * c)
                .sum::<f64>()
                .sqrt();
            if n <= EPS {
                return identity();
            }
            let [x, y, z, w] = as_xyzw(value, from).map(|c| c / n);
            [
                [
                    1.0 - 2.0 * (y * y + z * z),
                    2.0 * (x * y - z * w),
                    2.0 * (x * z + y * w),
                ],
                [
                    2.0 * (x * y + z * w),
                    1.0 - 2.0 * (x * x + z * z),
                    2.0 * (y * z - x * w),
                ],
                [
                    2.0 * (x * z - y * w),
                    2.0 * (y * z + x * w),
                    1.0 - 2.0 * (x * x + y * y),
                ],
            ]
        }
        Rotation::AxisAngle => {
            let (rx, ry, rz) = (value[0], value[1], value[2]);
            let angle = (rx * rx + ry * ry + rz * rz).sqrt();
            if angle <= EPS {
                return identity();
            }
            let (x, y, z) = (rx / angle, ry / angle, rz / angle);
            let (s, c) = math::sin_cos(angle);
            let t = 1.0 - c;
            [
                [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
                [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
                [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
            ]
        }
        Rotation::Rot6d | Rotation::Rot6dRowMajor => {
            // Column-major: [a1, a2] are the first two columns; row-major stores the 3×2 block by rows.
            let (a1, a2) = if from == Rotation::Rot6d {
                (
                    [value[0], value[1], value[2]],
                    [value[3], value[4], value[5]],
                )
            } else {
                (
                    [value[0], value[2], value[4]],
                    [value[1], value[3], value[5]],
                )
            };
            gram_schmidt(a1, a2)
        }
        Rotation::Matrix => [
            [value[0], value[1], value[2]],
            [value[3], value[4], value[5]],
            [value[6], value[7], value[8]],
        ],
        Rotation::EulerXyz => {
            let (sr, cr) = math::sin_cos(value[0]);
            let (sp, cp) = math::sin_cos(value[1]);
            let (sy, cy) = math::sin_cos(value[2]);
            // Extrinsic XYZ: R = Rz(yaw) · Ry(pitch) · Rx(roll).
            [
                [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                [-sp, cp * sr, cp * cr],
            ]
        }
        Rotation::GravityXyz => identity(),
    }
}

/// Below this a quaternion or a column has no direction, and two columns no plane, that a network
/// can have meant.
const FAINT: f64 = 0.1;

/// `value` (one rotation in `from`) as the nearest thing that is one, as each encoding defines it:
/// a quaternion over its norm, the columns of a 6D rotation through Gram-Schmidt. Every other
/// encoding is kept. `None` for one with no direction left: near zero, its two columns nearly
/// parallel, or not finite.
pub fn proper(value: &[f64], from: Rotation) -> Option<Vec<f64>> {
    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if value.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let (first, second) = match from {
        Rotation::QuatXyzw | Rotation::QuatWxyz => {
            let n = norm(value);
            return (n >= FAINT).then(|| value.iter().map(|v| v / n).collect());
        }
        Rotation::Rot6d => ([0, 1, 2], [3, 4, 5]),
        Rotation::Rot6dRowMajor => ([0, 2, 4], [1, 3, 5]),
        _ => return Some(value.to_vec()),
    };
    let (a1, a2) = (first.map(|i| value[i]), second.map(|i| value[i]));
    let (n1, n2) = (norm(&a1), norm(&a2));
    if n1 < FAINT || n2 < FAINT {
        return None;
    }
    let along = (0..3).map(|i| a1[i] * a2[i]).sum::<f64>() / (n1 * n2);
    if 1.0 - along * along < FAINT * FAINT {
        return None;
    }
    let m = gram_schmidt(a1, a2);
    let mut out = value.to_vec();
    for i in 0..3 {
        out[first[i]] = m[i][0];
        out[second[i]] = m[i][1];
    }
    Some(out)
}

fn gram_schmidt(a1: [f64; 3], a2: [f64; 3]) -> Matrix {
    let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let scale = |v: [f64; 3], s: f64| [v[0] * s, v[1] * s, v[2] * s];
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let n1 = norm(a1);
    if n1 == 0.0 {
        return identity();
    }
    let b1 = scale(a1, 1.0 / n1);
    let d = dot(b1, a2);
    let u2 = [a2[0] - d * b1[0], a2[1] - d * b1[1], a2[2] - d * b1[2]];
    let n2 = norm(u2);
    if n2 == 0.0 {
        return identity();
    }
    let b2 = scale(u2, 1.0 / n2);
    let b3 = [
        b1[1] * b2[2] - b1[2] * b2[1],
        b1[2] * b2[0] - b1[0] * b2[2],
        b1[0] * b2[1] - b1[1] * b2[0],
    ];
    [
        [b1[0], b2[0], b3[0]],
        [b1[1], b2[1], b3[1]],
        [b1[2], b2[2], b3[2]],
    ]
}

fn matrix_to_quat(m: &Matrix) -> [f64; 4] {
    let trace = m[0][0] + m[1][1] + m[2][2];
    if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        [
            (m[2][1] - m[1][2]) / s,
            (m[0][2] - m[2][0]) / s,
            (m[1][0] - m[0][1]) / s,
            0.25 * s,
        ]
    } else if m[0][0] > m[1][1] && m[0][0] > m[2][2] {
        let s = (1.0 + m[0][0] - m[1][1] - m[2][2]).sqrt() * 2.0;
        [
            0.25 * s,
            (m[0][1] + m[1][0]) / s,
            (m[0][2] + m[2][0]) / s,
            (m[2][1] - m[1][2]) / s,
        ]
    } else if m[1][1] > m[2][2] {
        let s = (1.0 + m[1][1] - m[0][0] - m[2][2]).sqrt() * 2.0;
        [
            (m[0][1] + m[1][0]) / s,
            0.25 * s,
            (m[1][2] + m[2][1]) / s,
            (m[0][2] - m[2][0]) / s,
        ]
    } else {
        let s = (1.0 + m[2][2] - m[0][0] - m[1][1]).sqrt() * 2.0;
        [
            (m[0][2] + m[2][0]) / s,
            (m[1][2] + m[2][1]) / s,
            0.25 * s,
            (m[1][0] - m[0][1]) / s,
        ]
    }
}

fn put_quat(q: [f64; 4], to: Rotation, out: &mut Vec<f64>) {
    let [x, y, z, w] = q;
    if to == Rotation::QuatWxyz {
        out.extend([w, x, y, z]);
    } else {
        out.extend([x, y, z, w]);
    }
}

fn from_matrix(m: &Matrix, to: Rotation, out: &mut Vec<f64>) {
    match to {
        Rotation::QuatXyzw | Rotation::QuatWxyz => put_quat(matrix_to_quat(m), to, out),
        // Through the quaternion: the angle read off the trace loses precision near 0 and π.
        Rotation::AxisAngle => {
            let q = matrix_to_quat(m);
            let q = if q[3] < 0.0 { q.map(|c| -c) } else { q };
            out.extend(quat_to_axis_angle(q));
        }
        Rotation::Rot6d => out.extend([m[0][0], m[1][0], m[2][0], m[0][1], m[1][1], m[2][1]]),
        Rotation::Rot6dRowMajor => {
            out.extend([m[0][0], m[0][1], m[1][0], m[1][1], m[2][0], m[2][1]])
        }
        Rotation::Matrix => out.extend(m.iter().flatten()),
        Rotation::EulerXyz => {
            // cos(pitch) comes from the entries roll and yaw are read from, not sqrt(1 - sin²), which is ~3e-4 at an f32 gimbal lock.
            let sin_pitch = (-m[2][0]).clamp(-1.0, 1.0);
            let cos_pitch = math::hypot(m[2][1], m[2][2]);
            let pitch = math::atan2(sin_pitch, cos_pitch);
            let (roll, yaw) = if cos_pitch > GIMBAL_EPS {
                (math::atan2(m[2][1], m[2][2]), math::atan2(m[1][0], m[0][0]))
            } else {
                // Gimbal lock: yaw is 0 (scipy's and transforms3d's choice) and roll carries the coupled angle.
                (math::atan2(sin_pitch * m[0][1], m[1][1]), 0.0)
            };
            out.extend([roll, pitch, yaw]);
        }
        Rotation::GravityXyz => out.extend([-m[2][0], -m[2][1], -m[2][2]]),
    }
}

fn mat_mul(left: &Matrix, right: &Matrix) -> Matrix {
    let mut out = [[0.0; 3]; 3];
    for (row, entry) in out.iter_mut().enumerate() {
        for (col, cell) in entry.iter_mut().enumerate() {
            *cell = (0..3).map(|k| left[row][k] * right[k][col]).sum();
        }
    }
    out
}

/// Re-encodes a run of rotations in `from` (a whole number of them) into
/// `to`, appending to `out`.
///
/// The sign conventions, one rule each:
///
/// - The other quaternion order is a permutation: it keeps the sign (and the
///   norm). A quaternion from any other encoding has the sign the
///   largest-diagonal method gives, as in 0.1.
/// - `axis_angle` from a quaternion is that quaternion's own rotation vector
///   (robosuite's `quat2axisangle`, which LIBERO checkpoints read): its
///   hemisphere is kept, so the norm may exceed π. From any other encoding
///   the norm is at most π.
/// - `euler_xyz` at gimbal lock has yaw 0.
pub fn convert(values: &[f64], from: Rotation, to: Rotation, out: &mut Vec<f64>) {
    convert_with(values, from, to, None, out);
}

/// [`convert`] with a fixed rotation right-multiplied onto each value first
/// (`R_out = R_in · post`). With a `post` every value goes through the
/// matrix, including a conversion to its own encoding.
pub fn convert_with(
    values: &[f64],
    from: Rotation,
    to: Rotation,
    post: Option<&Matrix>,
    out: &mut Vec<f64>,
) {
    let width = from.width() as usize;
    for value in values.chunks_exact(width) {
        match post {
            Some(post) => from_matrix(&mat_mul(&to_matrix(value, from), post), to, out),
            None if from == to => out.extend_from_slice(value),
            None if from.is_quaternion() && to.is_quaternion() => {
                put_quat(as_xyzw(value, from), to, out);
            }
            None if from.is_quaternion() && to == Rotation::AxisAngle => {
                out.extend(quat_to_axis_angle(as_xyzw(value, from)));
            }
            None => from_matrix(&to_matrix(value, from), to, out),
        }
    }
}

/// Re-encodes a run of `axis_angle` rotations as the quaternions (`to`, either order) whose own
/// rotation vectors they are: `[axis · sin(θ/2), cos(θ/2)]`. Converting one back to `axis_angle`
/// with [`convert`] returns the input for any angle below 2π, so an angle past π keeps its
/// negative scalar part. [`convert`] goes through the matrix for this pair instead, which folds an
/// angle past π and gives some angles above 2π/3 the other sign; the adapters keep that.
pub fn axis_angle_to_quat(values: &[f64], to: Rotation, out: &mut Vec<f64>) {
    let (rotvecs, _) = values.as_chunks::<3>();
    for value in rotvecs {
        let angle = (value[0] * value[0] + value[1] * value[1] + value[2] * value[2]).sqrt();
        let q = if angle <= EPS {
            [0.0, 0.0, 0.0, 1.0]
        } else {
            let (s, c) = math::sin_cos(angle / 2.0);
            let k = s / angle;
            [value[0] * k, value[1] * k, value[2] * k, c]
        };
        put_quat(q, to, out);
    }
}

#[cfg(test)]
mod tests;
