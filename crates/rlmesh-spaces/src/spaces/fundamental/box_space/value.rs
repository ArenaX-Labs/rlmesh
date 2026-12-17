use crate::BoxBounds;
use crate::dtype::{DType, dtype_size};
use crate::errors::{SpaceError, err_space};
use crate::scalar::{Scalar, decode_scalar, decode_scalars, scalar_width};
use crate::spaces::{Conformance, SpaceKind, SpaceSpec, SpaceValue};

/// A per-element low/high bound. `None` means "unbounded on this side" so
/// integer bounds never have to invent a sentinel that collides with a real
/// value (`i64::MIN`/`u64::MAX` are legitimate bounds).
type Bound = (Option<Scalar>, Option<Scalar>);

/// Elements folded per step of an interval scan before looking at the result.
const SCAN_BLOCK: usize = 1024;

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
        // Tensor constructors reject Unspecified, so this cannot occur.
        return Conformance::Structural(SpaceError::invalid(
            path,
            "Box value dtype is unspecified",
        ));
    }

    let bounds = match box_bounds(space, tensor.numel(), dtype, path) {
        Ok(bounds) => bounds,
        Err(err) => return Conformance::Structural(err),
    };

    // A NaN is never a member of any space, so it is a structural rejection
    // that outranks an out-of-bounds element found earlier in the tensor; an
    // out-of-bounds value is only a range deviation the serving side may
    // tolerate.
    let (nan, range) = match Scan::plan(&bounds, dtype) {
        Scan::Skip => return Conformance::Ok,
        Scan::IntInterval { low, high } => {
            let data = tensor.to_contiguous_bytes();
            (None, first_outside_int(&data, dtype, low, high))
        }
        Scan::FloatInterval { low, high } => {
            let data = tensor.to_contiguous_bytes();
            first_nan_and_outside_float(&data, dtype, low, high)
        }
        Scan::Elementwise => {
            return conform_elementwise(&tensor.to_contiguous_bytes(), dtype, &bounds, path);
        }
    };

    if let Some(index) = nan {
        return Conformance::Structural(nan_error(path, index));
    }
    let deviation = range.and_then(|index| {
        let width = dtype_size(dtype);
        let data = tensor.to_contiguous_bytes();
        let value = decode_scalar(&data[index * width..(index + 1) * width], dtype);
        let (low, high) = bounds.at(index, dtype);
        box_scalar_range(value, low.as_ref(), high.as_ref(), dtype, path, index)
    });
    match deviation {
        Some(err) => Conformance::Range(err),
        None => Conformance::Ok,
    }
}

/// How a Box value's elements are checked against its bounds.
#[derive(Debug, PartialEq)]
enum Scan {
    /// An integer dtype whose whole range lies within the bounds: no element
    /// can deviate, so none is read.
    Skip,
    /// Integer elements against one inclusive interval inside the dtype's range.
    IntInterval { low: i128, high: i128 },
    /// Float elements against one interval; an absent bound is an infinity.
    FloatInterval { low: f64, high: f64 },
    /// Every element decoded and compared against its own bounds.
    Elementwise,
}

impl Scan {
    fn plan(bounds: &Bounds<'_>, dtype: DType) -> Self {
        let Bounds::Uniform((low, high)) = bounds else {
            return Scan::Elementwise;
        };
        if let Some((min, max)) = int_range(dtype) {
            let low = low.map_or(i128::MIN, |bound| lowest_admitted(bound, dtype));
            let high = high.map_or(i128::MAX, |bound| highest_admitted(bound, dtype));
            if low <= min && high >= max {
                return Scan::Skip;
            }
            if dtype == DType::Bool || low > max || high < min {
                return Scan::Elementwise;
            }
            return Scan::IntInterval {
                low: low.max(min),
                high: high.min(max),
            };
        }
        match (
            dtype,
            float_bound(*low, f64::NEG_INFINITY),
            float_bound(*high, f64::INFINITY),
        ) {
            (DType::Float32 | DType::Float64, Some(low), Some(high)) => {
                Scan::FloatInterval { low, high }
            }
            _ => Scan::Elementwise,
        }
    }
}

/// The value range of an integer or bool dtype; `None` for the float dtypes.
fn int_range(dtype: DType) -> Option<(i128, i128)> {
    Some(match dtype {
        DType::Bool => (0, 1),
        DType::Uint8 => (u8::MIN.into(), u8::MAX.into()),
        DType::Uint16 => (u16::MIN.into(), u16::MAX.into()),
        DType::Uint32 => (u32::MIN.into(), u32::MAX.into()),
        DType::Uint64 => (u64::MIN.into(), u64::MAX.into()),
        DType::Int8 => (i8::MIN.into(), i8::MAX.into()),
        DType::Int16 => (i16::MIN.into(), i16::MAX.into()),
        DType::Int32 => (i32::MIN.into(), i32::MAX.into()),
        DType::Int64 => (i64::MIN.into(), i64::MAX.into()),
        DType::Float16 | DType::Float32 | DType::Float64 | DType::Unspecified => return None,
    })
}

/// The smallest integer a low bound admits. A NaN bound is unordered and so
/// excludes nothing.
fn lowest_admitted(bound: Scalar, dtype: DType) -> i128 {
    match bound {
        Scalar::Float(value) if value.is_nan() => i128::MIN,
        Scalar::Float(value) => value.ceil() as i128,
        integral => int_value(integral, dtype),
    }
}

/// The largest integer a high bound admits.
fn highest_admitted(bound: Scalar, dtype: DType) -> i128 {
    match bound {
        Scalar::Float(value) if value.is_nan() => i128::MAX,
        Scalar::Float(value) => value.floor() as i128,
        integral => int_value(integral, dtype),
    }
}

fn int_value(scalar: Scalar, dtype: DType) -> i128 {
    if dtype == DType::Uint64 {
        scalar.as_u64().into()
    } else {
        scalar.as_i64().into()
    }
}

/// A float dtype's bound as an `f64`, `unbounded` when absent. `None` when the
/// bound is not a float and so needs the exact mixed comparison.
fn float_bound(bound: Option<Scalar>, unbounded: f64) -> Option<f64> {
    match bound {
        None => Some(unbounded),
        Some(Scalar::Float(value)) => Some(value),
        Some(_) => None,
    }
}

/// Index of the first `N`-byte element of `data` that `hit` matches.
fn first_where<const N: usize>(data: &[u8], hit: impl Fn(&[u8; N]) -> bool) -> Option<usize> {
    let (elements, _) = data.as_chunks::<N>();
    for (block_index, block) in elements.chunks(SCAN_BLOCK).enumerate() {
        if block.iter().fold(false, |any, element| any | hit(element)) {
            return block
                .iter()
                .position(&hit)
                .map(|index| block_index * SCAN_BLOCK + index);
        }
    }
    None
}

/// Index of the first integer element outside `low..=high`, both of which lie
/// within `dtype`'s range.
fn first_outside_int(data: &[u8], dtype: DType, low: i128, high: i128) -> Option<usize> {
    macro_rules! scan {
        ($ty:ty) => {{
            let (low, high) = (low as $ty, high as $ty);
            first_where(data, |element| {
                let value = <$ty>::from_le_bytes(*element);
                (value < low) | (value > high)
            })
        }};
    }
    match dtype {
        DType::Uint8 => scan!(u8),
        DType::Uint16 => scan!(u16),
        DType::Uint32 => scan!(u32),
        DType::Uint64 => scan!(u64),
        DType::Int8 => scan!(i8),
        DType::Int16 => scan!(i16),
        DType::Int32 => scan!(i32),
        DType::Int64 => scan!(i64),
        _ => unreachable!("only an integer dtype plans an integer interval scan"),
    }
}

/// Indices of the first NaN element and of the first element outside
/// `low..=high`. The scan stops at the first NaN.
fn first_nan_and_outside_float(
    data: &[u8],
    dtype: DType,
    low: f64,
    high: f64,
) -> (Option<usize>, Option<usize>) {
    macro_rules! scan {
        ($ty:ty) => {{
            let (elements, _) = data.as_chunks::<{ size_of::<$ty>() }>();
            let value =
                |element: &[u8; size_of::<$ty>()]| f64::from(<$ty>::from_le_bytes(*element));
            let outside = |value: f64| (low > value) | (value > high);
            let mut range = None;
            for (block_index, block) in elements.chunks(SCAN_BLOCK).enumerate() {
                let start = block_index * SCAN_BLOCK;
                let (any_nan, any_outside) =
                    block.iter().fold((false, false), |(nan, out), element| {
                        let value = value(element);
                        (nan | value.is_nan(), out | outside(value))
                    });
                if any_outside && range.is_none() {
                    range = block
                        .iter()
                        .position(|element| outside(value(element)))
                        .map(|index| start + index);
                }
                if any_nan {
                    let nan = block
                        .iter()
                        .position(|element| value(element).is_nan())
                        .map(|index| start + index);
                    return (nan, range);
                }
            }
            (None, range)
        }};
    }
    match dtype {
        DType::Float32 => scan!(f32),
        DType::Float64 => scan!(f64),
        _ => unreachable!("only float32 and float64 plan a float interval scan"),
    }
}

/// Decode and check one element at a time, each against its own bounds.
fn conform_elementwise(data: &[u8], dtype: DType, bounds: &Bounds<'_>, path: &str) -> Conformance {
    let width = match scalar_width(data, dtype) {
        Ok(width) => width,
        Err(err) => {
            return Conformance::Structural(SpaceError::invalid(
                path,
                format!("cannot decode Box value: {err}"),
            ));
        }
    };

    // Keep scanning every element for NaN even after a range deviation is
    // recorded so a later NaN can still take priority.
    let mut range: Option<SpaceError> = None;
    for (index, chunk) in data.chunks_exact(width).enumerate() {
        let value = decode_scalar(chunk, dtype);
        if let Scalar::Float(v) = value
            && v.is_nan()
        {
            return Conformance::Structural(nan_error(path, index));
        }
        if range.is_none() {
            let (low, high) = bounds.at(index, dtype);
            range = box_scalar_range(value, low.as_ref(), high.as_ref(), dtype, path, index);
        }
    }

    match range {
        Some(err) => Conformance::Range(err),
        None => Conformance::Ok,
    }
}

fn nan_error(path: &str, index: usize) -> SpaceError {
    SpaceError::invalid(path, format!("Box value at element {index} is NaN"))
}

/// A Box's bounds, resolved once per check and read per element, comparing in
/// the dtype's native domain. Float bounds carried as `double`
/// (`Uniform`/`Elementwise`) read as `Scalar::Float`; dtype-typed byte bounds
/// are decoded with the space's dtype so integer ranges stay exact.
enum Bounds<'a> {
    /// One pair for every element.
    Uniform(Bound),
    Elementwise {
        low: &'a [f64],
        high: &'a [f64],
    },
    /// Per-element bounds as the little-endian bytes of `width`-byte scalars.
    TypedElementwise {
        low: &'a [u8],
        high: &'a [u8],
        width: usize,
    },
}

impl Bounds<'_> {
    fn at(&self, index: usize, dtype: DType) -> Bound {
        match self {
            Bounds::Uniform(bound) => *bound,
            Bounds::Elementwise { low, high } => {
                (finite_float(low[index]), finite_float(high[index]))
            }
            Bounds::TypedElementwise { low, high, width } => {
                let element = index * width..(index + 1) * width;
                (
                    Some(decode_scalar(&low[element.clone()], dtype)),
                    Some(decode_scalar(&high[element], dtype)),
                )
            }
        }
    }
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
        // Elementwise bounds carry one value per element; the validator
        // guarantees low.len() == high.len() == numel, so a length mismatch
        // here means an unvalidated/corrupt spec reached containment. Error
        // rather than silently cycling or truncating the bounds.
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
            let low = decode_typed_bounds(&bounds.low, 1, dtype, path)?;
            let high = decode_typed_bounds(&bounds.high, 1, dtype, path)?;
            Bounds::Uniform((Some(low[0]), Some(high[0])))
        }
        Some(BoxBounds::TypedElementwise(bounds)) => {
            let width = check_typed_bounds(&bounds.low, numel, dtype, path)?;
            check_typed_bounds(&bounds.high, numel, dtype, path)?;
            Bounds::TypedElementwise {
                low: &bounds.low,
                high: &bounds.high,
                width,
            }
        }
        Some(BoxBounds::Unbounded(_)) | None => Bounds::Uniform((None, None)),
    })
}

/// An infinite `double` bound means "unbounded on this side"; a finite one is
/// a real `Scalar::Float` comparison value.
fn finite_float(value: f64) -> Option<Scalar> {
    value.is_finite().then_some(Scalar::Float(value))
}

fn decode_typed_bounds(
    bytes: &[u8],
    count: usize,
    dtype: DType,
    path: &str,
) -> Result<Vec<Scalar>, SpaceError> {
    let scalars = decode_scalars(bytes, dtype).map_err(|err| SpaceError::Invalid {
        path: path.to_string(),
        msg: format!("cannot decode typed Box bounds: {err}"),
    })?;
    if scalars.len() != count {
        return err_space!(
            path,
            format!(
                "Box typed bounds length mismatch: expected {count} elements, got {}",
                scalars.len()
            )
        );
    }
    Ok(scalars)
}

/// Check that `bytes` holds exactly `count` typed bounds, as
/// [`decode_typed_bounds`] does, without decoding them. Returns the element
/// width.
fn check_typed_bounds(
    bytes: &[u8],
    count: usize,
    dtype: DType,
    path: &str,
) -> Result<usize, SpaceError> {
    let width = scalar_width(bytes, dtype).map_err(|err| SpaceError::Invalid {
        path: path.to_string(),
        msg: format!("cannot decode typed Box bounds: {err}"),
    })?;
    if bytes.len() / width != count {
        return err_space!(
            path,
            format!(
                "Box typed bounds length mismatch: expected {count} elements, got {}",
                bytes.len() / width
            )
        );
    }
    Ok(width)
}

/// Out-of-bounds check for a single in-domain (non-NaN) scalar, returning a range
/// deviation if it falls outside its bounds. NaN is handled by the caller as a
/// structural rejection, so it never reaches here.
fn box_scalar_range(
    value: Scalar,
    low: Option<&Scalar>,
    high: Option<&Scalar>,
    dtype: DType,
    path: &str,
    index: usize,
) -> Option<SpaceError> {
    if let Some(low) = low
        && super::space::scalar_gt(*low, value, dtype)
    {
        return Some(SpaceError::invalid(
            path,
            format!("Box value at element {index} out of bounds: below low bound"),
        ));
    }
    if let Some(high) = high
        && super::space::scalar_gt(value, *high, dtype)
    {
        return Some(SpaceError::invalid(
            path,
            format!("Box value at element {index} out of bounds: above high bound"),
        ));
    }
    None
}

#[cfg(test)]
mod proptests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spaces::fundamental::BoxSpaceBuilder;
    use crate::spaces::{Conformance, conform, contains};
    use crate::tensor::{Storage, Tensor};

    fn box_space(low: f64, high: f64, shape: Vec<i64>, dtype: DType) -> SpaceSpec {
        BoxSpaceBuilder::scalar(low, high, shape)
            .dtype(dtype)
            .build()
            .expect("valid space")
    }

    #[test]
    fn test_box_contains() {
        let space = box_space(0.0, 1.0, vec![2, 3], DType::Float32);

        let valid = SpaceValue::Box(
            Tensor::from_vec(vec![0u8; 24], vec![2, 3], DType::Float32).expect("valid tensor"),
        );
        assert!(contains(&space, &valid).is_ok());

        let wrong_shape = SpaceValue::Box(
            Tensor::from_vec(vec![0u8; 24], vec![3, 2], DType::Float32).expect("valid tensor"),
        );
        assert!(contains(&space, &wrong_shape).is_err());

        let wrong_dtype = SpaceValue::Box(
            Tensor::from_vec(vec![0u8; 48], vec![2, 3], DType::Float64).expect("valid tensor"),
        );
        assert!(contains(&space, &wrong_dtype).is_err());
    }

    #[test]
    fn test_box_contains_rejects_out_of_bounds_values() {
        let space = box_space(0.0, 1.0, vec![2], DType::Float32);

        let data: Vec<u8> = [0.5f32, 2.5f32]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let invalid =
            SpaceValue::Box(Tensor::from_vec(data, vec![2], DType::Float32).expect("valid tensor"));

        assert!(contains(&space, &invalid).is_err());
    }

    #[test]
    fn test_box_conform_classifies_deviations() {
        let space = box_space(0.0, 1.0, vec![2], DType::Float32);

        // Out of bounds is a Range deviation the serving side may tolerate.
        let oob: Vec<u8> = [0.5f32, 2.5].iter().flat_map(|v| v.to_le_bytes()).collect();
        let oob = SpaceValue::Box(Tensor::from_vec(oob, vec![2], DType::Float32).expect("tensor"));
        assert!(matches!(conform(&space, &oob), Conformance::Range(_)));

        // NaN is Structural even when another element is also out of bounds, so a
        // NaN is never masked by a range deviation found earlier in the scan.
        let nan_and_oob: Vec<u8> = [2.5f32, f32::NAN]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let nan_and_oob = SpaceValue::Box(
            Tensor::from_vec(nan_and_oob, vec![2], DType::Float32).expect("tensor"),
        );
        assert!(matches!(
            conform(&space, &nan_and_oob),
            Conformance::Structural(_)
        ));
    }

    #[test]
    fn test_box_contains_rejects_nan_even_when_unbounded() {
        // An unbounded Box accepts any finite value but never NaN: NaN is not a
        // member of any space, so it is rejected regardless of bounds.
        let space = box_space(f64::NEG_INFINITY, f64::INFINITY, vec![2], DType::Float32);
        let data: Vec<u8> = [f32::NAN, 0.5]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let value =
            SpaceValue::Box(Tensor::from_vec(data, vec![2], DType::Float32).expect("tensor"));
        assert!(contains(&space, &value).is_err());
        assert!(matches!(
            conform(&space, &value),
            Conformance::Structural(_)
        ));
    }

    #[test]
    fn test_box_contains_rejects_nan_for_bounded_float_values() {
        let space = box_space(0.0, 1.0, vec![2], DType::Float32);

        let data: Vec<u8> = [f32::NAN, 0.5]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let invalid =
            SpaceValue::Box(Tensor::from_vec(data, vec![2], DType::Float32).expect("valid tensor"));

        assert!(contains(&space, &invalid).is_err());
    }

    #[test]
    fn test_box_contains_new_int_dtypes() {
        let space = box_space(-100.0, 100.0, vec![2], DType::Int16);
        let in_bounds: Vec<u8> = [(-50i16), 99]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let valid = SpaceValue::Box(
            Tensor::from_vec(in_bounds, vec![2], DType::Int16).expect("valid tensor"),
        );
        assert!(contains(&space, &valid).is_ok());

        let out_of_bounds: Vec<u8> = [(-50i16), 101]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let invalid = SpaceValue::Box(
            Tensor::from_vec(out_of_bounds, vec![2], DType::Int16).expect("valid tensor"),
        );
        assert!(contains(&space, &invalid).is_err());

        let space = box_space(0.0, 70000.0, vec![1], DType::Uint32);
        let value = SpaceValue::Box(
            Tensor::from_vec(65536u32.to_le_bytes().to_vec(), vec![1], DType::Uint32)
                .expect("valid tensor"),
        );
        assert!(contains(&space, &value).is_ok());
    }

    #[test]
    fn test_box_contains_rejects_mismatched_elementwise_bounds() {
        use crate::{BoxSpec, ElementwiseBounds};

        // A hand-built (unvalidated) spec whose elementwise bounds carry fewer
        // values than the tensor has elements. Containment must reject this
        // rather than silently cycling the bounds to fit.
        let space = SpaceSpec {
            shape: vec![3],
            dtype: DType::Float32,
            spec: Some(SpaceKind::Box(BoxSpec {
                bounds: Some(BoxBounds::Elementwise(ElementwiseBounds {
                    low: vec![0.0],
                    high: vec![1.0],
                })),
            })),
        };

        let value = SpaceValue::Box(
            Tensor::from_vec(vec![0u8; 12], vec![3], DType::Float32).expect("valid tensor"),
        );
        assert!(contains(&space, &value).is_err());
    }

    #[test]
    fn test_strided_view_passes_contains() {
        // Storage holds [0.5, 9.0, 0.5, 9.0]; the stride-2 view sees only
        // [0.5, 0.5], so the out-of-bounds 9.0s must not be inspected.
        let data: Vec<u8> = [0.5f32, 9.0, 0.5, 9.0]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let storage = Storage::from_slice(&data);
        let view = Tensor::from_storage(storage, DType::Float32, vec![2], Some(vec![2]), 0)
            .expect("valid tensor");
        assert!(!view.is_contiguous());

        let space = box_space(0.0, 1.0, vec![2], DType::Float32);
        assert!(contains(&space, &SpaceValue::Box(view)).is_ok());
    }

    fn i64_box(low: i64, high: i64, shape: Vec<i64>, dtype: DType) -> SpaceSpec {
        BoxSpaceBuilder::int_scalar(low, high, shape)
            .dtype(dtype)
            .build()
            .expect("valid space")
    }

    #[test]
    fn test_box_contains_int64_extreme_bounds_are_exact() {
        // Bounds at the very top of the i64 range: 2^63 - 2 .. 2^63 - 1.
        // An f64 round-trip would round both to 2^63 and accept 2^63 - 1 even
        // when it is the only in-bounds value, or reject it entirely. The
        // native-domain comparison keeps the one-ULP distinction exact.
        let space = i64_box(i64::MAX - 1, i64::MAX, vec![3], DType::Int64);

        let inside: Vec<u8> = [i64::MAX - 1, i64::MAX, i64::MAX - 1]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert!(
            contains(
                &space,
                &SpaceValue::Box(Tensor::from_vec(inside, vec![3], DType::Int64).expect("tensor")),
            )
            .is_ok()
        );

        // i64::MAX - 2 is just below the low bound and must be rejected even
        // though it is f64-indistinguishable from the bound.
        let below: Vec<u8> = [i64::MAX - 2, i64::MAX, i64::MAX]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert!(
            contains(
                &space,
                &SpaceValue::Box(Tensor::from_vec(below, vec![3], DType::Int64).expect("tensor")),
            )
            .is_err()
        );
    }

    #[test]
    fn test_box_contains_int64_min_bound() {
        let space = i64_box(i64::MIN, i64::MIN + 1, vec![2], DType::Int64);

        let inside: Vec<u8> = [i64::MIN, i64::MIN + 1]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert!(
            contains(
                &space,
                &SpaceValue::Box(Tensor::from_vec(inside, vec![2], DType::Int64).expect("tensor")),
            )
            .is_ok()
        );

        // i64::MIN + 2 is above the high bound.
        let above: Vec<u8> = [i64::MIN, i64::MIN + 2]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert!(
            contains(
                &space,
                &SpaceValue::Box(Tensor::from_vec(above, vec![2], DType::Int64).expect("tensor")),
            )
            .is_err()
        );
    }

    #[test]
    fn test_box_contains_uint64_max_bound() {
        // u64::MAX as a bound, compared in the unsigned domain. The largest
        // value (u64::MAX) is in bounds; u64::MAX as i64 is -1, so an i64
        // comparison would wrongly reject it.
        let space = BoxSpaceBuilder::uint_scalar(0, u64::MAX, vec![1])
            .build()
            .expect("valid space");

        let top: Vec<u8> = u64::MAX.to_le_bytes().to_vec();
        assert!(
            contains(
                &space,
                &SpaceValue::Box(Tensor::from_vec(top, vec![1], DType::Uint64).expect("tensor")),
            )
            .is_ok()
        );

        // A mid-range value is also in bounds.
        let mid: Vec<u8> = (1u64 << 63).to_le_bytes().to_vec();
        assert!(
            contains(
                &space,
                &SpaceValue::Box(Tensor::from_vec(mid, vec![1], DType::Uint64).expect("tensor")),
            )
            .is_ok()
        );
    }

    #[test]
    fn test_box_contains_typed_elementwise_bounds() {
        let space = BoxSpaceBuilder::int_tensor(vec![0, 100], vec![10, i64::MAX], vec![2])
            .dtype(DType::Int64)
            .build()
            .expect("valid space");

        let inside: Vec<u8> = [5i64, i64::MAX]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert!(
            contains(
                &space,
                &SpaceValue::Box(Tensor::from_vec(inside, vec![2], DType::Int64).expect("tensor")),
            )
            .is_ok()
        );

        // Second element below its low bound (100).
        let below: Vec<u8> = [5i64, 99].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert!(
            contains(
                &space,
                &SpaceValue::Box(Tensor::from_vec(below, vec![2], DType::Int64).expect("tensor")),
            )
            .is_err()
        );
    }

    #[test]
    fn test_box_contains_float_bound_uint64_dtype_no_truncation() {
        let space = box_space(-1.0, 100.0, vec![1], DType::Uint64);
        for v in [0u64, 1, 50, 100] {
            let value = SpaceValue::Box(
                Tensor::from_vec(v.to_le_bytes().to_vec(), vec![1], DType::Uint64).expect("tensor"),
            );
            assert!(
                contains(&space, &value).is_ok(),
                "u64 {v} must be in [-1.0, 100.0]"
            );
        }
        // 101 is above the high bound.
        let above = SpaceValue::Box(
            Tensor::from_vec(101u64.to_le_bytes().to_vec(), vec![1], DType::Uint64)
                .expect("tensor"),
        );
        assert!(contains(&space, &above).is_err());
    }

    #[test]
    fn test_box_rejects_fractional_float_bound_on_int_dtype() {
        // A fractional float-form bound on an integer dtype cannot be packed
        // onto the bytes-only wire without truncation (0.5 -> 0), which would
        // silently widen the space's admitted set. Reject it at construction.
        let err = BoxSpaceBuilder::scalar(0.5, 10.0, vec![1])
            .dtype(DType::Int64)
            .build()
            .expect_err("fractional int-dtype bound must be rejected");
        assert!(
            err.to_string().contains("finite whole number"),
            "unexpected error: {err}"
        );
        // An infinite bound on an integer dtype is rejected for the same reason
        // (it would saturate to the dtype min/max).
        assert!(
            BoxSpaceBuilder::scalar(f64::NEG_INFINITY, 10.0, vec![1])
                .dtype(DType::Int64)
                .build()
                .is_err()
        );

        // Integral float bounds round-trip exactly and remain valid.
        let space = box_space(0.0, 10.0, vec![1], DType::Int64);
        let one = SpaceValue::Box(
            Tensor::from_vec(1i64.to_le_bytes().to_vec(), vec![1], DType::Int64).expect("tensor"),
        );
        assert!(contains(&space, &one).is_ok());
        let neg = SpaceValue::Box(
            Tensor::from_vec((-1i64).to_le_bytes().to_vec(), vec![1], DType::Int64)
                .expect("tensor"),
        );
        assert!(contains(&space, &neg).is_err(), "-1 < 0 must be rejected");
        let eleven = SpaceValue::Box(
            Tensor::from_vec(11i64.to_le_bytes().to_vec(), vec![1], DType::Int64).expect("tensor"),
        );
        assert!(
            contains(&space, &eleven).is_err(),
            "11 > 10 must be rejected"
        );
    }

    #[test]
    fn test_validate_rejects_typed_bounds_byte_length_mismatch() {
        use crate::{BoxSpec, TypedUniformBounds};

        // A Uint64 typed-uniform bound whose `low` is only 4 bytes (half a
        // scalar) must be rejected by validation.
        let space = SpaceSpec {
            shape: vec![1],
            dtype: DType::Uint64,
            spec: Some(SpaceKind::Box(BoxSpec {
                bounds: Some(BoxBounds::TypedUniform(TypedUniformBounds {
                    low: vec![0u8; 4],
                    high: vec![0u8; 8],
                })),
            })),
        };
        assert!(crate::spaces::validate_space(&space).is_err());
    }

    fn planned(space: &SpaceSpec) -> Scan {
        let numel = space.shape.iter().product::<i64>() as usize;
        let bounds = box_bounds(space, numel, space.dtype, "$").expect("valid bounds");
        Scan::plan(&bounds, space.dtype)
    }

    #[test]
    fn test_bounds_covering_an_integer_dtype_read_no_element() {
        // The image case: every uint8 is within [0, 255], whichever form the
        // bounds take.
        assert_eq!(
            planned(&box_space(0.0, 255.0, vec![4, 4, 3], DType::Uint8)),
            Scan::Skip
        );
        assert_eq!(
            planned(&i64_box(0, 255, vec![4, 4, 3], DType::Uint8)),
            Scan::Skip
        );
        assert_eq!(
            planned(&box_space(-1e9, 1e9, vec![2], DType::Int16)),
            Scan::Skip
        );
        assert_eq!(
            planned(&i64_box(i64::MIN, i64::MAX, vec![2], DType::Int64)),
            Scan::Skip
        );
        let unbounded = SpaceSpec {
            shape: vec![2],
            dtype: DType::Uint32,
            spec: Some(SpaceKind::Box(crate::BoxSpec { bounds: None })),
        };
        assert_eq!(planned(&unbounded), Scan::Skip);
    }

    #[test]
    fn test_bounds_narrower_than_the_dtype_are_scanned() {
        assert_eq!(
            planned(&box_space(0.0, 254.0, vec![2], DType::Uint8)),
            Scan::IntInterval { low: 0, high: 254 }
        );
        assert_eq!(
            planned(&box_space(-100.0, 1e9, vec![2], DType::Int16)),
            Scan::IntInterval {
                low: -100,
                high: i16::MAX.into()
            }
        );
        // A float can always be NaN, so a float dtype is never skipped.
        assert_eq!(
            planned(&box_space(
                f64::NEG_INFINITY,
                f64::INFINITY,
                vec![2],
                DType::Float32
            )),
            Scan::FloatInterval {
                low: f64::NEG_INFINITY,
                high: f64::INFINITY
            }
        );
    }

    #[test]
    fn test_interval_scan_names_the_first_deviation_past_a_block() {
        let space = box_space(0.0, 254.0, vec![3000], DType::Uint8);
        let mut data = vec![7u8; 3000];
        data[2500] = 255;
        data[2900] = 255;
        let value = SpaceValue::Box(Tensor::from_vec(data, vec![3000], DType::Uint8).unwrap());
        let Conformance::Range(err) = conform(&space, &value) else {
            panic!("expected a range deviation");
        };
        assert_eq!(
            err.to_string(),
            "$: Box value at element 2500 out of bounds: above high bound"
        );
    }
}
