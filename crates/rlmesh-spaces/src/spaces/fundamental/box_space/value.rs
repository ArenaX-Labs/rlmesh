use half::f16;

use crate::BoxBounds;
use crate::dtype::{DType, dtype_size};
use crate::errors::{SpaceError, err_space};
use crate::scalar::{Scalar, ScalarError, decode_scalar};
use crate::spaces::{Conformance, SpaceKind, SpaceSpec, SpaceValue};

type Bound = (Option<Scalar>, Option<Scalar>);

const BLOCK: usize = 4096;

pub(crate) fn conform_box(space: &SpaceSpec, value: &SpaceValue, path: &str) -> Conformance {
    let tensor = match value {
        SpaceValue::Box(tensor) => tensor,
        _ => return Conformance::Structural(SpaceError::invalid(path, "expected Box value")),
    };

    if tensor.shape() != space.shape.as_slice() {
        return Conformance::Structural(SpaceError::invalid(
            path,
            format!(
                "shape mismatch: expected {:?}, got {:?}",
                space.shape,
                tensor.shape()
            ),
        ));
    }

    if tensor.dtype() != space.dtype {
        return Conformance::Structural(SpaceError::invalid(
            path,
            format!(
                "dtype mismatch: expected {:?}, got {:?}",
                space.dtype,
                tensor.dtype()
            ),
        ));
    }

    let dtype = tensor.dtype();
    if dtype == DType::Unspecified {
        return Conformance::Structural(SpaceError::invalid(
            path,
            "Box value dtype is unspecified",
        ));
    }

    let numel = tensor.numel();
    let bounds = match box_bounds(space, numel, dtype, path) {
        Ok(bounds) => bounds,
        Err(err) => return Conformance::Structural(err),
    };

    let data = tensor.to_contiguous_bytes();
    let elem = dtype_size(dtype);
    if !data.len().is_multiple_of(elem) {
        let err = ScalarError::ByteLengthMismatch {
            len: data.len(),
            elem,
            dtype,
        };
        return Conformance::Structural(SpaceError::invalid(
            path,
            format!("cannot decode Box value: {err}"),
        ));
    }

    // NaN is a structural rejection that outranks any out-of-bounds element seen earlier.
    let finding = match bounds {
        Bounds::Uniform(bound) => scan_uniform(&data, dtype, bound),
        Bounds::Elementwise { low, high } => scan_elementwise(&data, dtype, low, high),
        Bounds::TypedElementwise { low, high } => scan_typed_elementwise(&data, dtype, low, high),
    };

    match finding {
        None => Conformance::Ok,
        Some(Finding::Nan(index)) => Conformance::Structural(SpaceError::invalid(
            path,
            format!("Box value at element {index} is NaN"),
        )),
        Some(Finding::Range(index, side)) => Conformance::Range(SpaceError::invalid(
            path,
            format!(
                "Box value at element {index} out of bounds: {}",
                match side {
                    Side::Below => "below low bound",
                    Side::Above => "above high bound",
                }
            ),
        )),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Finding {
    /// The first NaN element (structural).
    Nan(usize),
    /// The first out-of-bounds element, when there is no NaN (range).
    Range(usize, Side),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Side {
    Below,
    Above,
}

enum Bounds<'a> {
    /// The same bound for every element (uniform or absent bounds).
    Uniform(Bound),
    /// One `double` bound per element.
    Elementwise { low: &'a [f64], high: &'a [f64] },
    /// One dtype-typed little-endian bound per element.
    TypedElementwise { low: &'a [u8], high: &'a [u8] },
}

fn box_bounds<'a>(
    space: &'a SpaceSpec,
    numel: usize,
    dtype: DType,
    path: &str,
) -> Result<Bounds<'a>, SpaceError> {
    let spec = match &space.spec {
        Some(SpaceKind::Box(spec)) => spec,
        _ => return err_space!(path, "space is not Box"),
    };

    Ok(match &spec.bounds {
        Some(BoxBounds::Uniform(bounds)) => {
            Bounds::Uniform((finite_float(bounds.low), finite_float(bounds.high)))
        }
        Some(BoxBounds::Elementwise(bounds)) => {
            if bounds.low.len() != numel || bounds.high.len() != numel {
                return err_space!(
                    path,
                    format!(
                        "Box elementwise bounds length mismatch: expected {numel} \
                         elements, got low={}, high={}",
                        bounds.low.len(),
                        bounds.high.len()
                    )
                );
            }
            Bounds::Elementwise {
                low: &bounds.low,
                high: &bounds.high,
            }
        }
        Some(BoxBounds::TypedUniform(bounds)) => {
            check_typed_bounds(&bounds.low, 1, dtype, path)?;
            check_typed_bounds(&bounds.high, 1, dtype, path)?;
            Bounds::Uniform((
                Some(decode_scalar(&bounds.low, dtype)),
                Some(decode_scalar(&bounds.high, dtype)),
            ))
        }
        Some(BoxBounds::TypedElementwise(bounds)) => {
            check_typed_bounds(&bounds.low, numel, dtype, path)?;
            check_typed_bounds(&bounds.high, numel, dtype, path)?;
            Bounds::TypedElementwise {
                low: &bounds.low,
                high: &bounds.high,
            }
        }
        Some(BoxBounds::Unbounded(_)) | None => Bounds::Uniform((None, None)),
    })
}

fn finite_float(value: f64) -> Option<Scalar> {
    value.is_finite().then_some(Scalar::Float(value))
}

fn check_typed_bounds(
    bytes: &[u8],
    count: usize,
    dtype: DType,
    path: &str,
) -> Result<(), SpaceError> {
    let elem = dtype_size(dtype);
    if !bytes.len().is_multiple_of(elem) {
        let err = ScalarError::ByteLengthMismatch {
            len: bytes.len(),
            elem,
            dtype,
        };
        return err_space!(path, format!("cannot decode typed Box bounds: {err}"));
    }
    let got = bytes.len() / elem;
    if got != count {
        return err_space!(
            path,
            format!("Box typed bounds length mismatch: expected {count} elements, got {got}")
        );
    }
    Ok(())
}

fn scan_uniform(data: &[u8], dtype: DType, (low, high): Bound) -> Option<Finding> {
    if dtype.is_float() {
        let (low, high) = (float_low(low, dtype), float_high(high, dtype));
        return match dtype {
            DType::Float16 => scan_float::<2>(data, read_f16, low, high),
            DType::Float32 => scan_float::<4>(data, read_f32, low, high),
            _ => scan_float::<8>(data, f64::from_le_bytes, low, high),
        };
    }
    let (low, high) = (int_low(low, dtype), int_high(high, dtype));
    match dtype {
        DType::Bool => scan_int::<u8, 1>(data, |[b]| u8::from(b != 0), (low, high), (0, 1)),
        DType::Uint8 => scan_int::<u8, 1>(data, |[b]| b, (low, high), range::<u8>()),
        DType::Int8 => scan_int::<i8, 1>(data, i8::from_le_bytes, (low, high), range::<i8>()),
        DType::Uint16 => scan_int::<u16, 2>(data, u16::from_le_bytes, (low, high), range::<u16>()),
        DType::Int16 => scan_int::<i16, 2>(data, i16::from_le_bytes, (low, high), range::<i16>()),
        DType::Uint32 => scan_int::<u32, 4>(data, u32::from_le_bytes, (low, high), range::<u32>()),
        DType::Int32 => scan_int::<i32, 4>(data, i32::from_le_bytes, (low, high), range::<i32>()),
        DType::Uint64 => scan_int::<u64, 8>(data, u64::from_le_bytes, (low, high), range::<u64>()),
        DType::Int64 => scan_int::<i64, 8>(data, i64::from_le_bytes, (low, high), range::<i64>()),
        _ => unreachable!("conform_box rejects an unspecified dtype"),
    }
}

fn range<T: Bounded + Into<i128>>() -> (i128, i128) {
    (T::MIN.into(), T::MAX.into())
}

trait Bounded {
    const MIN: Self;
    const MAX: Self;
}

macro_rules! bounded {
    ($($t:ty),*) => {$(impl Bounded for $t {
        const MIN: Self = <$t>::MIN;
        const MAX: Self = <$t>::MAX;
    })*};
}
bounded!(u8, i8, u16, i16, u32, i32, u64, i64);

fn float_low(low: Option<Scalar>, dtype: DType) -> f64 {
    low.map_or(f64::NEG_INFINITY, |low| low.to_f64(dtype))
}

fn float_high(high: Option<Scalar>, dtype: DType) -> f64 {
    high.map_or(f64::INFINITY, |high| high.to_f64(dtype))
}

fn int_low(low: Option<Scalar>, dtype: DType) -> i128 {
    match low {
        None => i128::MIN,
        Some(Scalar::Float(f)) if f.is_nan() => i128::MIN,
        Some(Scalar::Float(f)) => f.ceil() as i128,
        Some(int) => int_scalar(int, dtype),
    }
}

fn int_high(high: Option<Scalar>, dtype: DType) -> i128 {
    match high {
        None => i128::MAX,
        Some(Scalar::Float(f)) if f.is_nan() => i128::MAX,
        Some(Scalar::Float(f)) => f.floor() as i128,
        Some(int) => int_scalar(int, dtype),
    }
}

fn int_scalar(value: Scalar, dtype: DType) -> i128 {
    if dtype == DType::Uint64 {
        i128::from(value.as_u64())
    } else {
        i128::from(value.as_i64())
    }
}

fn scan_elementwise(data: &[u8], dtype: DType, low: &[f64], high: &[f64]) -> Option<Finding> {
    let float = |index: usize| {
        let (low, high) = (low[index], high[index]);
        (
            if low.is_finite() {
                low
            } else {
                f64::NEG_INFINITY
            },
            if high.is_finite() {
                high
            } else {
                f64::INFINITY
            },
        )
    };
    let int = |index: usize| {
        let (low, high) = (low[index], high[index]);
        (
            if low.is_finite() {
                low.ceil() as i128
            } else {
                i128::MIN
            },
            if high.is_finite() {
                high.floor() as i128
            } else {
                i128::MAX
            },
        )
    };
    match dtype {
        DType::Float16 => scan_at::<_, 2>(data, read_f16, float),
        DType::Float32 => scan_at::<_, 4>(data, read_f32, float),
        DType::Float64 => scan_at::<_, 8>(data, f64::from_le_bytes, float),
        DType::Bool => scan_at::<_, 1>(data, |[b]| i128::from(b != 0), int),
        DType::Uint8 => scan_at::<_, 1>(data, |[b]| i128::from(b), int),
        DType::Int8 => scan_at::<_, 1>(data, |b| i128::from(i8::from_le_bytes(b)), int),
        DType::Uint16 => scan_at::<_, 2>(data, |b| i128::from(u16::from_le_bytes(b)), int),
        DType::Int16 => scan_at::<_, 2>(data, |b| i128::from(i16::from_le_bytes(b)), int),
        DType::Uint32 => scan_at::<_, 4>(data, |b| i128::from(u32::from_le_bytes(b)), int),
        DType::Int32 => scan_at::<_, 4>(data, |b| i128::from(i32::from_le_bytes(b)), int),
        DType::Uint64 => scan_at::<_, 8>(data, |b| i128::from(u64::from_le_bytes(b)), int),
        DType::Int64 => scan_at::<_, 8>(data, |b| i128::from(i64::from_le_bytes(b)), int),
        DType::Unspecified => unreachable!("conform_box rejects an unspecified dtype"),
    }
}

fn scan_typed_elementwise(data: &[u8], dtype: DType, low: &[u8], high: &[u8]) -> Option<Finding> {
    fn typed<V: PartialOrd + Copy, const N: usize>(
        data: &[u8],
        low: &[u8],
        high: &[u8],
        read: impl Fn([u8; N]) -> V + Copy,
    ) -> Option<Finding> {
        let (low, _) = low.as_chunks::<N>();
        let (high, _) = high.as_chunks::<N>();
        scan_at(data, read, |index| (read(low[index]), read(high[index])))
    }
    match dtype {
        DType::Float16 => typed(data, low, high, read_f16),
        DType::Float32 => typed(data, low, high, read_f32),
        DType::Float64 => typed(data, low, high, f64::from_le_bytes),
        DType::Bool => typed(data, low, high, |[b]: [u8; 1]| b != 0),
        DType::Uint8 => typed(data, low, high, |[b]: [u8; 1]| b),
        DType::Int8 => typed(data, low, high, i8::from_le_bytes),
        DType::Uint16 => typed(data, low, high, u16::from_le_bytes),
        DType::Int16 => typed(data, low, high, i16::from_le_bytes),
        DType::Uint32 => typed(data, low, high, u32::from_le_bytes),
        DType::Int32 => typed(data, low, high, i32::from_le_bytes),
        DType::Uint64 => typed(data, low, high, u64::from_le_bytes),
        DType::Int64 => typed(data, low, high, i64::from_le_bytes),
        DType::Unspecified => unreachable!("conform_box rejects an unspecified dtype"),
    }
}

fn read_f16(bytes: [u8; 2]) -> f64 {
    f16::from_le_bytes(bytes).to_f64()
}

fn read_f32(bytes: [u8; 4]) -> f64 {
    f64::from(f32::from_le_bytes(bytes))
}

fn scan_at<V: PartialOrd + Copy, const N: usize>(
    data: &[u8],
    read: impl Fn([u8; N]) -> V,
    bound_at: impl Fn(usize) -> (V, V),
) -> Option<Finding> {
    let (elements, _) = data.as_chunks::<N>();
    let mut range = None;
    for (index, &bytes) in elements.iter().enumerate() {
        let v = read(bytes);
        if v.partial_cmp(&v).is_none() {
            return Some(Finding::Nan(index));
        }
        if range.is_none() {
            let (low, high) = bound_at(index);
            if low > v {
                range = Some(Finding::Range(index, Side::Below));
            } else if v > high {
                range = Some(Finding::Range(index, Side::Above));
            }
        }
    }
    range
}

fn scan_float<const N: usize>(
    data: &[u8],
    read: impl Fn([u8; N]) -> f64 + Copy,
    low: f64,
    high: f64,
) -> Option<Finding> {
    let (elements, _) = data.as_chunks::<N>();
    let below = |v: f64| low > v;
    let above = |v: f64| v > high;
    let mut range = None;
    for (block_index, block) in elements.chunks(BLOCK).enumerate() {
        let base = block_index * BLOCK;
        let (nan, out) = block.iter().fold((false, false), |(nan, out), &bytes| {
            let v = read(bytes);
            (nan | v.is_nan(), out | below(v) | above(v))
        });
        if nan {
            let offset = block.iter().position(|&bytes| read(bytes).is_nan());
            return Some(Finding::Nan(base + offset.unwrap_or_default()));
        }
        if out && range.is_none() {
            range = block.iter().enumerate().find_map(|(offset, &bytes)| {
                let v = read(bytes);
                let side = if below(v) {
                    Side::Below
                } else if above(v) {
                    Side::Above
                } else {
                    return None;
                };
                Some(Finding::Range(base + offset, side))
            });
        }
    }
    range
}

fn scan_int<T, const N: usize>(
    data: &[u8],
    read: impl Fn([u8; N]) -> T + Copy,
    (low, high): (i128, i128),
    (min, max): (i128, i128),
) -> Option<Finding>
where
    T: Copy + Ord + Into<i128> + TryFrom<i128>,
{
    let (elements, _) = data.as_chunks::<N>();
    let first = elements.first()?;
    if low <= min && high >= max {
        return None;
    }
    if low > max || high < min {
        let side = if read(*first).into() < low {
            Side::Below
        } else {
            Side::Above
        };
        return Some(Finding::Range(0, side));
    }
    let (Ok(low), Ok(high)) = (T::try_from(low.max(min)), T::try_from(high.min(max))) else {
        unreachable!("clamped bounds lie in the dtype's range");
    };
    for (block_index, block) in elements.chunks(BLOCK).enumerate() {
        let out = block.iter().fold(false, |out, &bytes| {
            let v = read(bytes);
            out | (v < low) | (v > high)
        });
        if out {
            let base = block_index * BLOCK;
            return block.iter().enumerate().find_map(|(offset, &bytes)| {
                let v = read(bytes);
                let side = if v < low {
                    Side::Below
                } else if v > high {
                    Side::Above
                } else {
                    return None;
                };
                Some(Finding::Range(base + offset, side))
            });
        }
    }
    None
}

#[cfg(test)]
mod tests;
