use proptest::prelude::*;

use super::{Bound, box_scalar_range, conform_box, decode_typed_bounds, finite_float};
use crate::dtype::{DType, dtype_size};
use crate::errors::{SpaceError, err_space};
use crate::scalar::{Scalar, decode_scalars};
use crate::spaces::{Conformance, SpaceKind, SpaceSpec, SpaceValue};
use crate::tensor::Tensor;
use crate::{
    BoxBounds, BoxSpec, ElementwiseBounds, TypedElementwiseBounds, TypedUniformBounds,
    UniformBounds,
};

/// The check as a decode of every element and of a bound pair per element,
/// which the scans in [`conform_box`] must agree with on every input.
fn conform_decoded(space: &SpaceSpec, tensor: &Tensor, path: &str) -> Conformance {
    let dtype = tensor.dtype();
    let bounds = match decoded_bounds(space, tensor.numel(), dtype, path) {
        Ok(bounds) => bounds,
        Err(err) => return Conformance::Structural(err),
    };
    let values = decode_scalars(&tensor.to_contiguous_bytes(), dtype).expect("whole elements");

    let mut range: Option<SpaceError> = None;
    for (index, value) in values.iter().enumerate() {
        if let Scalar::Float(v) = value
            && v.is_nan()
        {
            return Conformance::Structural(SpaceError::invalid(
                path,
                format!("Box value at element {index} is NaN"),
            ));
        }
        if range.is_none() {
            let (low, high) = &bounds[index];
            range = box_scalar_range(*value, low.as_ref(), high.as_ref(), dtype, path, index);
        }
    }
    match range {
        Some(err) => Conformance::Range(err),
        None => Conformance::Ok,
    }
}

fn decoded_bounds(
    space: &SpaceSpec,
    numel: usize,
    dtype: DType,
    path: &str,
) -> Result<Vec<Bound>, SpaceError> {
    let Some(SpaceKind::Box(spec)) = &space.spec else {
        return err_space!(path, "space is not Box");
    };
    Ok(match &spec.bounds {
        Some(BoxBounds::Uniform(bounds)) => {
            vec![(finite_float(bounds.low), finite_float(bounds.high)); numel]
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
            bounds
                .low
                .iter()
                .zip(bounds.high.iter())
                .map(|(lo, hi)| (finite_float(*lo), finite_float(*hi)))
                .collect()
        }
        Some(BoxBounds::TypedUniform(bounds)) => {
            let low = decode_typed_bounds(&bounds.low, 1, dtype, path)?;
            let high = decode_typed_bounds(&bounds.high, 1, dtype, path)?;
            vec![(Some(low[0]), Some(high[0])); numel]
        }
        Some(BoxBounds::TypedElementwise(bounds)) => {
            let low = decode_typed_bounds(&bounds.low, numel, dtype, path)?;
            let high = decode_typed_bounds(&bounds.high, numel, dtype, path)?;
            low.into_iter()
                .zip(high)
                .map(|(lo, hi)| (Some(lo), Some(hi)))
                .collect()
        }
        Some(BoxBounds::Unbounded(_)) | None => vec![(None, None); numel],
    })
}

fn concrete_dtype() -> impl Strategy<Value = DType> {
    prop::sample::select(
        DType::ALL
            .into_iter()
            .filter(|&dtype| dtype != DType::Unspecified)
            .collect::<Vec<_>>(),
    )
}

/// Bounds at and around every dtype's limits, with the values no validated
/// space carries (NaN, a fraction on an integer dtype) included.
fn float_bound() -> impl Strategy<Value = f64> {
    prop::sample::select(vec![
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NAN,
        -1e30,
        -9_223_372_036_854_775_808.0,
        -129.0,
        -128.0,
        -1.5,
        -1.0,
        -0.0,
        0.0,
        0.5,
        1.0,
        1.5,
        127.0,
        254.0,
        255.0,
        255.5,
        256.0,
        65535.0,
        9_223_372_036_854_775_807.0,
        18_446_744_073_709_551_615.0,
        1e30,
    ])
}

/// Element bytes that land on, next to, and far from those bounds.
fn element(dtype: DType) -> BoxedStrategy<Vec<u8>> {
    let width = dtype_size(dtype);
    let edge = prop::sample::select(vec![0x00u8, 0x01, 0x7f, 0x80, 0xfe, 0xff]);
    let edges = prop::collection::vec(edge, width);
    let small = (0u8..=2).prop_map(move |value| {
        let mut bytes = vec![0u8; width];
        bytes[0] = value;
        bytes
    });
    let floats = prop::sample::select(vec![
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        -1.5,
        -0.0,
        0.25,
        1.0,
        255.0,
        255.5,
        1e30,
    ]);
    match dtype {
        DType::Float32 => prop_oneof![
            floats.prop_map(|value| (value as f32).to_le_bytes().to_vec()),
            edges,
        ]
        .boxed(),
        DType::Float64 => {
            prop_oneof![floats.prop_map(|value| value.to_le_bytes().to_vec()), edges,].boxed()
        }
        _ => prop_oneof![small, edges].boxed(),
    }
}

fn bounds(dtype: DType, numel: usize) -> impl Strategy<Value = Option<BoxBounds>> {
    let width = dtype_size(dtype);
    // An unvalidated spec can carry bounds of the wrong length.
    let count = prop_oneof![
        8 => Just(numel),
        1 => Just(numel + 1),
        1 => Just(numel.saturating_sub(1)),
    ];
    let typed = move |count: usize| {
        prop::collection::vec(element(dtype), count)
            .prop_map(|elements| elements.concat())
            .boxed()
    };
    prop_oneof![
        Just(None),
        Just(Some(BoxBounds::Unbounded(true))),
        (float_bound(), float_bound())
            .prop_map(|(low, high)| Some(BoxBounds::Uniform(UniformBounds { low, high }))),
        (typed(1), typed(1), 0usize..=1).prop_map(move |(low, mut high, cut)| {
            high.truncate(width - cut);
            Some(BoxBounds::TypedUniform(TypedUniformBounds { low, high }))
        }),
        count.clone().prop_flat_map(|count| {
            (
                prop::collection::vec(float_bound(), count),
                prop::collection::vec(float_bound(), count),
            )
                .prop_map(|(low, high)| {
                    Some(BoxBounds::Elementwise(ElementwiseBounds { low, high }))
                })
        }),
        count.prop_flat_map(move |count| {
            (typed(count), typed(count)).prop_map(|(low, high)| {
                Some(BoxBounds::TypedElementwise(TypedElementwiseBounds {
                    low,
                    high,
                }))
            })
        }),
    ]
}

/// A Box space and a tensor of its shape and dtype. Larger tensors repeat one
/// element with a few others written over it, so a deviation can sit anywhere
/// across several scan blocks.
fn space_and_tensor() -> impl Strategy<Value = (SpaceSpec, Tensor)> {
    let numel = prop_oneof![3 => 0usize..=6, 1 => 1000usize..=2200];
    (concrete_dtype(), numel).prop_flat_map(|(dtype, numel)| {
        let pokes = prop::collection::vec((0..numel.max(1), element(dtype)), 0..=3);
        let data = if numel <= 6 {
            prop::collection::vec(element(dtype), numel)
                .prop_map(|elements| elements.concat())
                .boxed()
        } else {
            (element(dtype), pokes)
                .prop_map(move |(fill, pokes)| {
                    let mut data = fill.repeat(numel);
                    for (index, bytes) in pokes {
                        data[index * fill.len()..(index + 1) * fill.len()].copy_from_slice(&bytes);
                    }
                    data
                })
                .boxed()
        };
        (data, bounds(dtype, numel)).prop_map(move |(data, bounds)| {
            let shape = vec![numel as i64];
            let space = SpaceSpec {
                shape: shape.clone(),
                dtype,
                spec: Some(SpaceKind::Box(BoxSpec { bounds })),
            };
            let tensor = Tensor::from_vec(data, shape, dtype).expect("whole elements");
            (space, tensor)
        })
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(4096))]

    /// Whichever scan a space plans, the verdict, the element it names and
    /// its message are those of decoding and comparing every element.
    #[test]
    fn prop_conform_box_matches_the_decoded_check((space, tensor) in space_and_tensor()) {
        let expected = conform_decoded(&space, &tensor, "$.obs");
        let actual = conform_box(&space, &SpaceValue::Box(tensor), "$.obs");
        prop_assert_eq!(format!("{actual:?}"), format!("{expected:?}"));
    }
}
