//! Command validation and limits, on packed actions.
//!
//! Every action of a chunk is checked before anything is spliced: float values are finite,
//! booleans are 0 or 1, a quaternion's norm is within 1 ± 1e-3 (it is renormalised, never replaced
//! with identity), a rotation vector's norm is at most 2π (wrapped to at most π), and matrices and
//! 6D rotations are orthonormal within 1e-3. A chunk with any invalid action is rejected whole.
//!
//! Then each element is clamped to its field's `limits`, a `max_norm` scales a delta vector down to
//! the bound, and a `binary` part snaps every value to 0 or 1 at 0.5. The clamped value is what the
//! edge dispatches and what `_applied` shows.

#[allow(unused_imports)]
use crate::prelude::*;

use crate::spec::{Rotation, convert};
use crate::wire::{CommandSpec, DType, Layout};
use bytes::Bytes;

const UNIT_TOLERANCE: f64 = 1e-3;
const PI_SLACK: f64 = 1e-6;

/// Why a chunk's actions were rejected. Plain data: the message is built only when displayed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ActionError {
    /// The payload is not `count` actions of `stride` bytes.
    #[error("{bytes} bytes for {count} actions of {stride}")]
    Length {
        /// Payload length.
        bytes: usize,
        /// Declared action count.
        count: usize,
        /// Bytes per action.
        stride: usize,
    },
    /// A bool other than 0 or 1.
    #[error("a bool other than 0 or 1")]
    Bool,
    /// An infinite or NaN value.
    #[error("a non-finite value")]
    NonFinite,
    /// A rotation outside its encoding's tolerance.
    #[error("an invalid {0} rotation")]
    Rotation(Rotation),
}

#[derive(Clone, Debug)]
struct Field {
    dtype: DType,
    range: core::ops::Range<usize>,
    rotation: Option<(Rotation, usize)>,
    bounds: Vec<(f64, f64)>,
    max_norm: Option<f64>,
}

/// What [`CommandCheck::check`] found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Checked {
    /// The actions, clamped and renormalised (the input when unchanged).
    pub actions: Bytes,
    /// Actions a limit, a norm bound or the binary snap changed.
    pub clamped: u32,
}

/// The validation and limits of one commandable part.
#[derive(Clone, Debug)]
pub struct CommandCheck {
    fields: Vec<Field>,
    stride: usize,
    binary: bool,
    rewrites: bool,
}

impl CommandCheck {
    /// Prepares the checks of `command`; `None` for a text command (the host never declares
    /// one).
    pub fn new(command: &CommandSpec) -> Option<Self> {
        let layout = command.layout().ok()?;
        let stride = layout.stride()?;
        let fields: Vec<Field> = command
            .fields
            .iter()
            .enumerate()
            .map(|(i, spec)| {
                let limit = command.limit(&spec.name);
                Field {
                    dtype: spec.dtype,
                    range: layout_field(&layout, i),
                    rotation: Rotation::from_name(&spec.rotation)
                        .filter(|r| validated(*r) && matches!(spec.dtype, DType::F32 | DType::F64))
                        .map(|r| (r, r.width() as usize)),
                    bounds: limit
                        .map(|l| l.low.iter().copied().zip(l.high.iter().copied()).collect())
                        .unwrap_or_default(),
                    max_norm: limit.and_then(|l| l.max_norm),
                }
            })
            .collect();
        let rewrites = command.binary
            || fields.iter().any(|f| {
                !f.bounds.is_empty()
                    || f.max_norm.is_some()
                    || f.rotation.is_some_and(|(r, _)| r.is_quaternion())
            });
        Some(Self {
            fields,
            stride,
            binary: command.binary,
            rewrites,
        })
    }

    /// One action's packed size.
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Validates `count` packed actions and applies the limits; `Err` when any action is
    /// invalid (the chunk is rejected whole).
    pub fn check(&self, actions: &Bytes, count: usize) -> Result<Checked, ActionError> {
        if count == 0 || Some(actions.len()) != count.checked_mul(self.stride) {
            return Err(ActionError::Length {
                bytes: actions.len(),
                count,
                stride: self.stride,
            });
        }
        if !self.rewrites {
            for action in actions.chunks_exact(self.stride) {
                self.validate(action)?;
            }
            return Ok(Checked {
                actions: actions.clone(),
                clamped: 0,
            });
        }
        let mut out = actions.to_vec();
        let mut clamped = 0;
        let mut changed = false;
        for action in out.chunks_exact_mut(self.stride) {
            self.validate(action)?;
            let (normalised, limited) = self.apply(action);
            changed |= normalised || limited;
            clamped += u32::from(limited);
        }
        Ok(Checked {
            actions: if changed {
                Bytes::from(out)
            } else {
                actions.clone()
            },
            clamped,
        })
    }

    fn validate(&self, action: &[u8]) -> Result<(), ActionError> {
        for field in &self.fields {
            let bytes = &action[field.range.clone()];
            match field.dtype {
                DType::Bool if bytes.iter().any(|b| *b > 1) => {
                    return Err(ActionError::Bool);
                }
                DType::F16
                    if bytes
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .any(|b| u16::from_le_bytes(*b) & 0x7C00 == 0x7C00) =>
                {
                    return Err(ActionError::NonFinite);
                }
                DType::F32 | DType::F64 => {
                    let values = read(field.dtype, bytes);
                    if values.iter().any(|v| !v.is_finite()) {
                        return Err(ActionError::NonFinite);
                    }
                    if let Some((rotation, width)) = field.rotation {
                        for group in values.chunks_exact(width) {
                            check_rotation(rotation, group)?;
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn apply(&self, action: &mut [u8]) -> (bool, bool) {
        let (mut normalised, mut limited) = (false, false);
        for field in &self.fields {
            if !matches!(field.dtype, DType::F32 | DType::F64) {
                continue;
            }
            let bytes = &mut action[field.range.clone()];
            let mut values = read(field.dtype, bytes);
            let before = values.clone();
            if let Some((rotation, width)) = field.rotation {
                for group in values.chunks_exact_mut(width) {
                    normalised |= canonical(rotation, group);
                }
            }
            for (i, v) in values.iter_mut().enumerate() {
                let bound = match field.bounds.as_slice() {
                    [] => None,
                    [one] => Some(*one),
                    many => many.get(i).copied(),
                };
                if let Some((low, high)) = bound {
                    let c = v.clamp(low, high);
                    limited |= c != *v;
                    *v = c;
                }
            }
            if let Some(max) = field.max_norm {
                let n = norm(&values);
                if n > max {
                    values.iter_mut().for_each(|v| *v *= max / n);
                    limited = true;
                }
            }
            if self.binary {
                for v in &mut values {
                    let snapped = convert::binary(*v, 0.0, 1.0);
                    limited |= snapped != *v;
                    *v = snapped;
                }
            }
            if values != before {
                write(field.dtype, bytes, &values);
            }
        }
        (normalised, limited)
    }
}

fn layout_field(layout: &Layout, i: usize) -> core::ops::Range<usize> {
    layout.field(i).unwrap_or(0..0)
}

fn read(dtype: DType, bytes: &[u8]) -> Vec<f64> {
    match dtype {
        DType::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f64::from(f32::from_le_bytes(*b)))
            .collect(),
        DType::F64 => bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| f64::from_le_bytes(*b))
            .collect(),
        _ => Vec::new(),
    }
}

#[allow(clippy::cast_possible_truncation)]
fn write(dtype: DType, bytes: &mut [u8], values: &[f64]) {
    match dtype {
        DType::F32 => {
            for (b, v) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(values) {
                *b = (*v as f32).to_le_bytes();
            }
        }
        DType::F64 => {
            for (b, v) in bytes.as_chunks_mut::<8>().0.iter_mut().zip(values) {
                *b = v.to_le_bytes();
            }
        }
        _ => {}
    }
}

fn norm(values: &[f64]) -> f64 {
    values.iter().map(|v| v * v).sum::<f64>().sqrt()
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn orthonormal(vectors: &[[f64; 3]]) -> bool {
    vectors.iter().enumerate().all(|(i, a)| {
        (dot(*a, *a).sqrt() - 1.0).abs() <= UNIT_TOLERANCE
            && vectors[i + 1..]
                .iter()
                .all(|b| dot(*a, *b).abs() <= UNIT_TOLERANCE)
    })
}

fn validated(rotation: Rotation) -> bool {
    !matches!(rotation, Rotation::EulerXyz | Rotation::GravityXyz)
}

fn canonical(rotation: Rotation, v: &mut [f64]) -> bool {
    let n = norm(v);
    let scale = match rotation {
        _ if rotation.is_quaternion() && (n - 1.0).abs() > f64::EPSILON => 1.0 / n,
        Rotation::AxisAngle if n > core::f64::consts::PI => (n - core::f64::consts::TAU) / n,
        _ => return false,
    };
    v.iter_mut().for_each(|x| *x *= scale);
    true
}

fn check_rotation(rotation: Rotation, v: &[f64]) -> Result<(), ActionError> {
    let ok = match rotation {
        Rotation::QuatXyzw | Rotation::QuatWxyz => (norm(v) - 1.0).abs() <= UNIT_TOLERANCE,
        Rotation::AxisAngle => norm(v) <= core::f64::consts::TAU + PI_SLACK,
        Rotation::Matrix => {
            orthonormal(&[[v[0], v[1], v[2]], [v[3], v[4], v[5]], [v[6], v[7], v[8]]])
        }
        Rotation::Rot6d => orthonormal(&[[v[0], v[1], v[2]], [v[3], v[4], v[5]]]),
        Rotation::Rot6dRowMajor => orthonormal(&[[v[0], v[2], v[4]], [v[1], v[3], v[5]]]),
        Rotation::EulerXyz | Rotation::GravityXyz => true,
    };
    if ok {
        Ok(())
    } else {
        Err(ActionError::Rotation(rotation))
    }
}

#[cfg(test)]
mod tests;
