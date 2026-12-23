//! Values are `f32` between the steps; rotations and affines are computed in `f64`, range maps in
//! `f32`.

mod action;
mod geometry;
mod image;
mod state;

use rlmesh_protocol::spec::apply::{ApplyError, Tensor, encode};
use rlmesh_protocol::wire::part::DType;

pub(in crate::binder) use action::{stuck_splits, with_threshold};
pub use image::Codec;

#[derive(Clone, Copy, Debug)]
pub struct Array<'a> {
    pub dtype: DType,
    pub shape: &'a [usize],
    pub data: &'a [u8],
}

pub(crate) fn err(message: impl Into<String>) -> ApplyError {
    ApplyError(message.into())
}

pub(crate) fn cast(values: &[f64], shape: Vec<u32>, target: DType) -> Result<Tensor, ApplyError> {
    if !target.is_float() {
        let (low, high) = int_range(target);
        for &value in values {
            if value.fract() != 0.0 {
                return Err(err(format!(
                    "cannot cast non-integral value {value} to {}",
                    target.name()
                )));
            }
            if !(low..=high).contains(&value) {
                return Err(err(format!(
                    "value {} is out of range for {}",
                    value as i64,
                    target.name()
                )));
            }
        }
    }
    Ok(Tensor {
        dtype: target,
        shape,
        data: encode(target, values),
    })
}

fn int_range(dtype: DType) -> (f64, f64) {
    match dtype {
        DType::Bool => (0.0, 1.0),
        DType::U8 => (0.0, f64::from(u8::MAX)),
        DType::I8 => (f64::from(i8::MIN), f64::from(i8::MAX)),
        DType::U16 => (0.0, f64::from(u16::MAX)),
        DType::I16 => (f64::from(i16::MIN), f64::from(i16::MAX)),
        DType::U32 => (0.0, f64::from(u32::MAX)),
        DType::I32 => (f64::from(i32::MIN), f64::from(i32::MAX)),
        DType::I64 => (i64::MIN as f64, i64::MAX as f64),
        DType::U64 => (0.0, i64::MAX as f64),
        _ => (f64::NEG_INFINITY, f64::INFINITY),
    }
}

pub(crate) fn f32_tensor(shape: Vec<u32>, values: &[f32]) -> Tensor {
    Tensor {
        dtype: DType::F32,
        shape,
        data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integer_casts_take_exactly_their_dtypes_range_and_refuse_fractions() {
        for (dtype, low, high) in [
            (DType::Bool, 0.0, 1.0),
            (DType::U8, 0.0, 255.0),
            (DType::I8, -128.0, 127.0),
            (DType::U16, 0.0, 65_535.0),
            (DType::I16, -32_768.0, 32_767.0),
            (DType::U32, 0.0, 4_294_967_295.0),
            (DType::I32, -2_147_483_648.0, 2_147_483_647.0),
            (DType::I64, -(2_f64.powi(63)), 2_f64.powi(62)),
            (DType::U64, 0.0, 2_f64.powi(62)),
        ] {
            assert!(cast(&[low, high], vec![2], dtype).is_ok(), "{dtype:?}");
            let below = if low == 0.0 { -1.0 } else { low * 2.0 };
            for out in [below, high * 4.0] {
                assert!(cast(&[out], vec![1], dtype).is_err(), "{dtype:?} {out}");
            }
        }
        assert!(cast(&[0.5], vec![1], DType::I32).is_err(), "a fraction");
        assert!(cast(&[0.5, 1e300], vec![2], DType::F32).is_ok());
    }
}
