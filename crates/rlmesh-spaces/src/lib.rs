//! Space specifications, values and tensors for RLMesh.

pub mod errors;

pub mod advisory;
mod display;
pub mod dtype;
pub mod leaves;
pub mod meta;
pub mod sample;
pub mod scalar;
pub mod spaces;
pub mod tensor;
pub mod types;

pub use advisory::{Advisory, AdvisorySeverity};
pub use dtype::{DType, dtype_size};
pub use meta::{MetaMap, MetaValue};
pub use sample::{ChaCha12Rng, sample_seeded, sample_with};
pub use scalar::{
    Scalar, ScalarError, check_int_in_dtype_range, decode_scalars, encode_i64_scalars,
    encode_scalars, f64_to_f16_bits,
};
pub use spaces::{
    Conformance, PolicyOutcome, SpaceValue, ValidationPolicy, assemble_value, conform, contains,
    flatten_leaves, leaf_specs, validate_space,
};
pub use tensor::{
    DLPackType, Device, Storage, Tensor, TensorError, contiguous_strides, dlpack_type,
    dtype_from_dlpack,
};
pub use types::{
    AutoresetMode, BoxBounds, BoxSpec, DictSpec, DiscreteSpec, ElementwiseBounds, EnvContract,
    MultiBinarySpec, MultiDiscreteSpec, SpaceKind, SpaceSpec, SpaceType, TextSpec, TupleSpec,
    TypedElementwiseBounds, TypedUniformBounds, UniformBounds, UnknownAutoresetMode,
};
