use super::*;
use crate::spaces::{
    BoxSpaceBuilder, DictSpaceBuilder, DiscreteBuilder, MultiDiscreteBuilder, TextBuilder,
    TupleSpaceBuilder, contains,
};
use crate::types::{BoxSpec, DiscreteSpec};
use crate::{TypedUniformBounds, encode_i64_scalars};
use rand::SeedableRng;

fn typed_uniform_spec(low: i64, high: i64, dtype: DType) -> BoxSpec {
    BoxSpec {
        bounds: Some(BoxBounds::TypedUniform(TypedUniformBounds {
            low: encode_i64_scalars(&[low], dtype).expect("encode low"),
            high: encode_i64_scalars(&[high], dtype).expect("encode high"),
        })),
    }
}

#[test]
fn same_seed_reproduces_identical_samples() {
    let dict = DictSpaceBuilder::new()
        .insert("choice", DiscreteBuilder::new(5).start(-2).build().unwrap())
        .insert(
            "vec",
            BoxSpaceBuilder::scalar(-1.0, 1.0, vec![2, 3])
                .dtype(DType::Float32)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap();
    let specs = [
        BoxSpaceBuilder::unbounded(vec![4])
            .dtype(DType::Float32)
            .build()
            .unwrap(),
        BoxSpaceBuilder::int_scalar(0, 9, vec![3])
            .dtype(DType::Int32)
            .build()
            .unwrap(),
        DiscreteBuilder::new(7).start(3).build().unwrap(),
        MultiDiscreteBuilder::vector(vec![2, 3, 4]).build().unwrap(),
        TextBuilder::new(12).min_length(3).build().unwrap(),
        TupleSpaceBuilder::new()
            .with(DiscreteBuilder::new(3).build().unwrap())
            .with(TextBuilder::new(8).build().unwrap())
            .build()
            .unwrap(),
        dict,
    ];

    for spec in &specs {
        let a = sample_seeded(spec, 0xC0FFEE).unwrap();
        let b = sample_seeded(spec, 0xC0FFEE).unwrap();
        assert_eq!(a, b, "same seed must reproduce the same sample for {spec}");

        assert!(
            contains(spec, &a).is_ok(),
            "sample must be a member of {spec}"
        );
    }
}

#[test]
fn golden_samples_are_frozen() {
    const SEED: u64 = 0xC0FFEE;

    let unbounded = BoxSpaceBuilder::unbounded(vec![3])
        .dtype(DType::Float64)
        .build()
        .unwrap();
    let SpaceValue::Box(tensor) = sample_seeded(&unbounded, SEED).unwrap() else {
        panic!("expected a Box value");
    };
    assert_eq!(
        tensor.to_contiguous_bytes().to_vec(),
        vec![
            88, 45, 25, 14, 242, 232, 239, 63, 168, 199, 73, 102, 128, 93, 1, 192, 192, 106, 194,
            145, 59, 178, 222, 191
        ]
    );

    let int_box = BoxSpaceBuilder::int_scalar(0, 100, vec![4])
        .dtype(DType::Int32)
        .build()
        .unwrap();
    let SpaceValue::Box(tensor) = sample_seeded(&int_box, SEED).unwrap() else {
        panic!("expected a Box value");
    };
    assert_eq!(
        tensor.to_contiguous_bytes().to_vec(),
        vec![60, 0, 0, 0, 98, 0, 0, 0, 9, 0, 0, 0, 50, 0, 0, 0]
    );

    let discrete = DiscreteBuilder::new(1_000).start(-50).build().unwrap();
    assert_eq!(
        sample_seeded(&discrete, SEED).unwrap(),
        SpaceValue::Discrete(551)
    );

    let multi = MultiDiscreteBuilder::vector(vec![5, 7, 9]).build().unwrap();
    assert_eq!(
        sample_seeded(&multi, SEED).unwrap(),
        SpaceValue::MultiDiscrete(vec![3, 6, 0])
    );

    let text = TextBuilder::new(10).min_length(5).build().unwrap();
    assert_eq!(
        sample_seeded(&text, SEED).unwrap(),
        SpaceValue::Text("I!XgKHTz".to_string())
    );
}

#[test]
fn text_with_zero_bounds_samples_within_bounds() {
    let empty_only = TextBuilder::new(0).min_length(0).build().unwrap();
    assert_eq!(
        sample_seeded(&empty_only, 7).unwrap(),
        SpaceValue::Text(String::new())
    );

    let space = TextBuilder::new(3).min_length(0).build().unwrap();
    for seed in 0..32 {
        let value = sample_seeded(&space, seed).unwrap();
        assert!(contains(&space, &value).is_ok(), "seed {seed}: {value:?}");
    }
}

#[test]
fn rng_stream_advances_across_calls() {
    let spec = BoxSpaceBuilder::unbounded(vec![4])
        .dtype(DType::Float64)
        .build()
        .unwrap();
    let mut rng = ChaCha12Rng::seed_from_u64(42);
    let first = sample_with(&spec, &mut rng).unwrap();
    let second = sample_with(&spec, &mut rng).unwrap();
    assert_ne!(first, second);
}

#[test]
fn degenerate_specs_are_rng_independent() {
    assert_eq!(
        sample_seeded(&DiscreteBuilder::new(1).build().unwrap(), 1).unwrap(),
        SpaceValue::Discrete(0)
    );
    assert_eq!(
        sample_seeded(
            &MultiDiscreteBuilder::vector(vec![1, 1, 1]).build().unwrap(),
            1
        )
        .unwrap(),
        SpaceValue::MultiDiscrete(vec![0, 0, 0])
    );
    let degenerate_box = sample_seeded(
        &BoxSpaceBuilder::scalar(5.0, 5.0, vec![1])
            .dtype(DType::Float32)
            .build()
            .unwrap(),
        1,
    )
    .unwrap();
    let SpaceValue::Box(tensor) = degenerate_box else {
        panic!("expected a Box value");
    };
    assert_eq!(
        tensor.to_contiguous_bytes().to_vec(),
        5.0f32.to_le_bytes().to_vec()
    );
}

#[test]
fn box_sample_storage_is_aligned() {
    let spec = BoxSpaceBuilder::scalar(-1.0, 1.0, vec![8])
        .dtype(DType::Float64)
        .build()
        .unwrap();
    let SpaceValue::Box(tensor) = sample_seeded(&spec, 7).unwrap() else {
        panic!("expected a Box value");
    };
    assert_eq!(
        tensor.storage().as_slice().as_ptr() as usize % 64,
        0,
        "sampled Box tensor must use 64-byte-aligned storage"
    );
}

#[test]
fn uint64_max_bound_decodes_to_positive_for_sampling() {
    let spec = typed_uniform_spec(0, -1, DType::Uint64);
    let (low, high) = integer_box_bounds(&spec, 1, DType::Uint64);
    assert_eq!(low.at(0), Some(0));
    assert_eq!(
        high.at(0),
        Some(i128::from(u64::MAX)),
        "u64::MAX must decode positive and exact"
    );

    let mut rng = ChaCha12Rng::seed_from_u64(7);
    let sampled = sample_integer_box_scalar(&mut rng, low.at(0), high.at(0), DType::Uint64);
    assert!(
        sampled.is_ok(),
        "sampling a [0, u64::MAX] Uint64 box must not error: {sampled:?}"
    );
}

fn box_u64_samples(spec: &SpaceSpec, seeds: std::ops::Range<u64>) -> Vec<u64> {
    seeds
        .flat_map(|seed| {
            let SpaceValue::Box(tensor) = sample_seeded(spec, seed).unwrap() else {
                panic!("expected a Box value");
            };
            tensor
                .to_contiguous_bytes()
                .as_chunks::<8>()
                .0
                .iter()
                .map(|chunk| u64::from_le_bytes(*chunk))
                .collect::<Vec<_>>()
        })
        .collect()
}

#[test]
fn uint64_bounds_above_i64_max_sample_exactly() {
    let low = (1u64 << 63) + 10;
    let high = (1u64 << 63) + 13;
    let spec = BoxSpaceBuilder::uint_scalar(low, high, vec![16])
        .dtype(DType::Uint64)
        .build()
        .unwrap();
    let samples = box_u64_samples(&spec, 0..8);
    assert!(
        samples.iter().all(|v| (low..=high).contains(v)),
        "{samples:?}"
    );
    for v in low..=high {
        assert!(samples.contains(&v), "{v} never sampled: {samples:?}");
    }
}

#[test]
fn int64_bounds_beyond_2_53_sample_exactly() {
    let low = (1i64 << 60) + 1;
    let high = (1i64 << 60) + 3;
    let spec = BoxSpaceBuilder::int_scalar(low, high, vec![16])
        .dtype(DType::Int64)
        .build()
        .unwrap();
    let samples = box_u64_samples(&spec, 0..8);
    for v in &samples {
        let v = *v as i64;
        assert!((low..=high).contains(&v), "{v} outside [{low}, {high}]");
    }
    assert!(
        samples.contains(&((low + 1) as u64)),
        "inner value never sampled"
    );
}

#[test]
fn scalar_to_f64_matches_dtype() {
    assert_eq!(Scalar::Int(-1).to_f64(DType::Uint64), u64::MAX as f64);
    assert_eq!(Scalar::Int(-1).to_f64(DType::Int64), -1.0);
}

#[test]
fn empty_discrete_is_an_error() {
    let spec = SpaceSpec {
        shape: vec![],
        dtype: DType::Int64,
        spec: Some(SpaceKind::Discrete(DiscreteSpec { n: 0, start: 0 })),
    };
    assert!(sample_seeded(&spec, 1).is_err());
}

#[test]
fn discrete_samples_the_entire_signed_boundary() {
    for start in [i64::MIN, i64::MAX] {
        let spec = DiscreteBuilder::new(1).start(start).build().unwrap();
        assert_eq!(
            sample_seeded(&spec, 0).unwrap(),
            SpaceValue::Discrete(start)
        );
    }
    let spec = DiscreteBuilder::new(2).start(i64::MAX - 1).build().unwrap();
    for seed in 0..20 {
        let SpaceValue::Discrete(value) = sample_seeded(&spec, seed).unwrap() else {
            panic!()
        };
        assert!((i64::MAX - 1..=i64::MAX).contains(&value));
    }
}
