use std::borrow::Cow;

use crate::dtype::dtype_size;
use crate::errors::{SpaceError, err_space};
use crate::scalar::{
    Scalar, check_int_in_dtype_range, check_uint_in_dtype_range, decode_scalars,
    encode_i64_scalars, encode_scalars, nearest_scalar,
};
use crate::spaces::{SpaceKind, SpaceSpec};
use crate::{BoxBounds, BoxSpec, DType};

impl BoxBounds {
    pub fn uniform(low: f64, high: f64, dtype: DType) -> Result<Self, SpaceError> {
        Ok(Self::Uniform {
            low: encode_float_bound(&[low], BoundSide::Low, dtype)?,
            high: encode_float_bound(&[high], BoundSide::High, dtype)?,
        })
    }

    pub fn elementwise(low: &[f64], high: &[f64], dtype: DType) -> Result<Self, SpaceError> {
        Ok(Self::Elementwise {
            low: encode_float_bound(low, BoundSide::Low, dtype)?,
            high: encode_float_bound(high, BoundSide::High, dtype)?,
        })
    }

    /// From the lowest value of the dtype to its highest.
    pub fn full_range(dtype: DType) -> Self {
        let [low, high] = full_edges(dtype);
        Self::Uniform { low, high }
    }

    /// `[low, high]`, where a Box without bounds has the full range.
    pub fn edges(&self, dtype: DType) -> [Cow<'_, [u8]>; 2] {
        match self {
            Self::Unbounded => full_edges(dtype).map(Cow::Owned),
            Self::Uniform { low, high } | Self::Elementwise { low, high } => {
                [low, high].map(|edge| Cow::Borrowed(edge.as_slice()))
            }
        }
    }
}

fn full_edges(dtype: DType) -> [Vec<u8>; 2] {
    [f64::NEG_INFINITY, f64::INFINITY]
        .map(|edge| encode_scalars(&[nearest_scalar(edge, dtype)], dtype).unwrap_or_default())
}

enum Edge {
    Floats(Vec<f64>),
    Ints(Vec<i64>),
    Uints(Vec<u64>),
}

impl Edge {
    fn encode(&self, side: BoundSide, dtype: DType) -> Result<Vec<u8>, SpaceError> {
        match self {
            Edge::Floats(values) => encode_float_bound(values, side, dtype),
            Edge::Ints(values) => encode_int_bound(values, dtype),
            Edge::Uints(values) => encode_uint_bound(values, dtype),
        }
    }
}

enum Declared {
    Unbounded,
    Uniform(Edge, Edge),
    Elementwise(Edge, Edge),
}

#[must_use = "a space builder does nothing until .build() is called"]
pub struct BoxSpaceBuilder {
    shape: Vec<i64>,
    dtype: DType,
    bounds: Declared,
}

impl BoxSpaceBuilder {
    fn new(shape: impl Into<Vec<i64>>, dtype: DType, bounds: Declared) -> Self {
        Self {
            shape: shape.into(),
            dtype,
            bounds,
        }
    }

    pub fn unbounded(shape: impl Into<Vec<i64>>) -> Self {
        Self::new(shape, DType::Float32, Declared::Unbounded)
    }

    pub fn scalar(low: f64, high: f64, shape: impl Into<Vec<i64>>) -> Self {
        let bounds = Declared::Uniform(Edge::Floats(vec![low]), Edge::Floats(vec![high]));
        Self::new(shape, DType::Float32, bounds)
    }

    pub fn tensor(low: Vec<f64>, high: Vec<f64>, shape: impl Into<Vec<i64>>) -> Self {
        let bounds = Declared::Elementwise(Edge::Floats(low), Edge::Floats(high));
        Self::new(shape, DType::Float32, bounds)
    }

    pub fn int_scalar(low: i64, high: i64, shape: impl Into<Vec<i64>>) -> Self {
        let bounds = Declared::Uniform(Edge::Ints(vec![low]), Edge::Ints(vec![high]));
        Self::new(shape, DType::Int64, bounds)
    }

    pub fn int_tensor(low: Vec<i64>, high: Vec<i64>, shape: impl Into<Vec<i64>>) -> Self {
        let bounds = Declared::Elementwise(Edge::Ints(low), Edge::Ints(high));
        Self::new(shape, DType::Int64, bounds)
    }

    pub fn uint_scalar(low: u64, high: u64, shape: impl Into<Vec<i64>>) -> Self {
        let bounds = Declared::Uniform(Edge::Uints(vec![low]), Edge::Uints(vec![high]));
        Self::new(shape, DType::Uint64, bounds)
    }

    pub fn uint_tensor(low: Vec<u64>, high: Vec<u64>, shape: impl Into<Vec<i64>>) -> Self {
        let bounds = Declared::Elementwise(Edge::Uints(low), Edge::Uints(high));
        Self::new(shape, DType::Uint64, bounds)
    }

    pub fn dtype(mut self, dtype: DType) -> Self {
        self.dtype = dtype;
        self
    }

    pub fn build(self) -> Result<SpaceSpec, SpaceError> {
        let dtype = self.dtype;
        let low = |edge: &Edge| edge.encode(BoundSide::Low, dtype);
        let high = |edge: &Edge| edge.encode(BoundSide::High, dtype);
        let bounds = match &self.bounds {
            Declared::Unbounded => BoxBounds::Unbounded,
            Declared::Uniform(l, h) => BoxBounds::Uniform {
                low: low(l)?,
                high: high(h)?,
            },
            Declared::Elementwise(l, h) => BoxBounds::Elementwise {
                low: low(l)?,
                high: high(h)?,
            },
        };
        let spec = SpaceSpec {
            shape: self.shape,
            dtype,
            spec: Some(SpaceKind::Box(BoxSpec {
                bounds: Some(bounds),
            })),
        };
        crate::spaces::validate_space(&spec)?;
        Ok(spec)
    }
}

fn encode_float_bound(
    values: &[f64],
    side: BoundSide,
    dtype: DType,
) -> Result<Vec<u8>, SpaceError> {
    let mut bytes = Vec::with_capacity(values.len() * dtype_size(dtype));
    for some in values.chunks(4096) {
        let scalars = some
            .iter()
            .map(|&value| bound_scalar(value, side, dtype))
            .collect::<Result<Vec<_>, _>>()?;
        bytes.extend(encode_scalars(&scalars, dtype).map_err(bound_encode_error)?);
    }
    Ok(bytes)
}

fn encode_int_bound(values: &[i64], dtype: DType) -> Result<Vec<u8>, SpaceError> {
    for &value in values {
        check_int_in_dtype_range(value, dtype).map_err(bound_encode_error)?;
    }
    encode_i64_scalars(values, dtype).map_err(bound_encode_error)
}

fn encode_uint_bound(values: &[u64], dtype: DType) -> Result<Vec<u8>, SpaceError> {
    if matches!(dtype, DType::Float16 | DType::Float32 | DType::Float64) {
        let mut scalars = Vec::with_capacity(values.len());
        for &value in values {
            check_uint_in_dtype_range(value, dtype).map_err(bound_encode_error)?;
            scalars.push(Scalar::Float(value as f64));
        }
        return encode_scalars(&scalars, dtype).map_err(bound_encode_error);
    }

    let mut signed = Vec::with_capacity(values.len());
    for &value in values {
        check_uint_in_dtype_range(value, dtype).map_err(bound_encode_error)?;
        signed.push(value as i64);
    }
    encode_i64_scalars(&signed, dtype).map_err(bound_encode_error)
}

fn bound_encode_error(err: crate::scalar::ScalarError) -> SpaceError {
    SpaceError::Invalid {
        path: "Box".to_string(),
        msg: format!("cannot encode Box bounds: {err}"),
    }
}

#[derive(Clone, Copy)]
pub enum BoundSide {
    Low,
    High,
}

impl BoundSide {
    fn label(self) -> &'static str {
        match self {
            BoundSide::Low => "low",
            BoundSide::High => "high",
        }
    }
}

/// Refused is what would admit other values once the dtype holds it.
pub fn bound_scalar(value: f64, side: BoundSide, dtype: DType) -> Result<Scalar, SpaceError> {
    let name = side.label();
    if value.is_nan() {
        return err_space!("$", "Box", format!("bound {name} is NaN"));
    }
    if dtype.is_integer() {
        if !value.is_finite() || value.fract() != 0.0 {
            return err_space!(
                "$",
                "Box",
                format!("integer-dtype bound {name}={value} must be a finite whole number")
            );
        }
        // The largest 64-bit integers are no `f64`, so the upper limit is exclusive.
        let (min, max_exclusive) = int_dtype_f64_bounds(dtype);
        let changes_admitted_set = match side {
            BoundSide::Low => value >= max_exclusive,
            BoundSide::High => value < min,
        };
        if changes_admitted_set {
            return err_space!(
                "$",
                "Box",
                format!(
                    "integer-dtype bound {name}={value} is not representable in {dtype} \
                     and would saturate to a different admitted set"
                )
            );
        }
    }
    Ok(nearest_scalar(value, dtype))
}

fn int_dtype_f64_bounds(dtype: DType) -> (f64, f64) {
    let bits = 8 * dtype_size(dtype) as i32;
    if matches!(
        dtype,
        DType::Uint8 | DType::Uint16 | DType::Uint32 | DType::Uint64
    ) {
        (0.0, 2.0_f64.powi(bits))
    } else {
        (-(2.0_f64.powi(bits - 1)), 2.0_f64.powi(bits - 1))
    }
}

pub(crate) fn validate_box_at(space: &SpaceSpec, path: &str) -> Result<(), SpaceError> {
    if space.dtype == DType::Unspecified {
        return err_space!(path, "Box", "dtype must be set");
    }

    for (i, &d) in space.shape.iter().enumerate() {
        if d <= 0 {
            return err_space!(path, "Box", format!("shape[{i}] must be > 0"));
        }
    }

    let b = match &space.spec {
        Some(SpaceKind::Box(b)) => b,
        _ => return err_space!(path, "Box", "spec.box must be set"),
    };

    let numel: usize = space
        .shape
        .iter()
        .try_fold(1usize, |acc, &d| (d as usize).checked_mul(acc))
        .ok_or_else(|| SpaceError::Invalid {
            path: path.to_string(),
            msg: "Box.shape product overflowed".to_string(),
        })?;

    match &b.bounds {
        Some(BoxBounds::Unbounded) => Ok(()),
        Some(BoxBounds::Uniform { low, high }) => validate_bounds(low, high, 1, space.dtype, path),
        Some(BoxBounds::Elementwise { low, high }) => {
            validate_bounds(low, high, numel, space.dtype, path)
        }
        None => err_space!(path, "Box", "bounds must be set"),
    }
}

fn validate_bounds(
    low: &[u8],
    high: &[u8],
    count: usize,
    dtype: DType,
    path: &str,
) -> Result<(), SpaceError> {
    let elem = dtype_size(dtype);
    let expected = count.checked_mul(elem).ok_or_else(|| SpaceError::Invalid {
        path: path.to_string(),
        msg: "Box bounds length overflowed".to_string(),
    })?;
    if low.len() != expected || high.len() != expected {
        return err_space!(
            path,
            "Box",
            format!(
                "bounds invalid: expected {expected} bytes each \
                 ({count} x {elem}-byte {dtype}), got low={}, high={}",
                low.len(),
                high.len()
            )
        );
    }

    const CHUNK: usize = 4096;
    let mut elements = 0..;
    for (low, high) in low.chunks(CHUNK * elem).zip(high.chunks(CHUNK * elem)) {
        let low = decode_bounds(low, dtype, path)?;
        let high = decode_bounds(high, dtype, path)?;
        validate_chunk(&low, &high, &mut elements, dtype, path)?;
    }
    Ok(())
}

fn validate_chunk(
    low: &[Scalar],
    high: &[Scalar],
    elements: &mut std::ops::RangeFrom<usize>,
    dtype: DType,
    path: &str,
) -> Result<(), SpaceError> {
    for ((lo, hi), index) in low.iter().zip(high).zip(elements) {
        if matches!(*lo, Scalar::Float(v) if v.is_nan())
            || matches!(*hi, Scalar::Float(v) if v.is_nan())
        {
            return err_space!(
                path,
                "Box",
                format!("bounds invalid: NaN bound at element {index}")
            );
        }
        if scalar_gt(*lo, *hi, dtype) {
            return err_space!(
                path,
                "Box",
                format!("bounds invalid: low>high at element {index}")
            );
        }
    }
    Ok(())
}

fn decode_bounds(bytes: &[u8], dtype: DType, path: &str) -> Result<Vec<Scalar>, SpaceError> {
    decode_scalars(bytes, dtype).map_err(|err| SpaceError::Invalid {
        path: path.to_string(),
        msg: format!("cannot decode Box bounds: {err}"),
    })
}

pub(crate) fn scalar_gt(low: Scalar, high: Scalar, dtype: DType) -> bool {
    low.cmp_typed(high, dtype) == Some(std::cmp::Ordering::Greater)
}

#[cfg(test)]
mod tests;
