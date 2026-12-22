//! Thin-bytes leaf codec: a value's bytes are a pure function of its route
//! `SpaceSpec`. [`flatten_leaves`](crate::flatten_leaves),
//! [`leaf_specs`](crate::leaf_specs) and [`assemble_value`](crate::assemble_value)
//! give the canonical pre-order; this module turns each fundamental leaf into
//! raw little-endian bytes and back.
//!
//! Single value: one `Bytes` per leaf (Text is raw UTF-8). Batch: one `Bytes`
//! per leaf holding the row-major `(N, *shape)` slab, the per-lane bytes
//! concatenated for fixed-stride leaves; Text carries an explicit
//! `[u64 count][u64 byte_len…]` header. **N is an authoritative input on
//! decode, never recovered by division.**

use std::borrow::Cow;

use bytes::Bytes;
use rayon::prelude::*;

use crate::{self as native, Scalar, SpaceKind, SpaceSpec, SpaceValue};

/// What the leaf codec refuses.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum LeafError {
    /// A value that does not fit its leaf space.
    #[error("encode error: {0}")]
    Encode(String),
    /// Bytes that do not decode as their leaf space.
    #[error("decode error: {0}")]
    Decode(String),
    /// An integer value did not fit its declared dtype on encode.
    #[error("out of range: {0}")]
    OutOfRange(String),
    /// A leaf or batch-slab byte length did not match the spec.
    #[error("length mismatch: {0}")]
    LengthMismatch(String),
}

const PARALLEL_SLAB_MIN_BYTES: usize = 64 * 1024;

/// Encode a single typed value into one `Bytes` per canonical leaf.
pub fn encode_leaves(value: &SpaceValue, spec: &SpaceSpec) -> Result<Vec<Bytes>, LeafError> {
    let values = native::flatten_leaves(spec, value).map_err(structural_encode)?;
    native::leaf_specs(spec)
        .into_iter()
        .zip(values)
        .map(|(leaf_spec, leaf_value)| encode_leaf(leaf_value, leaf_spec))
        .collect()
}

/// Rebuild a single typed value from its canonical leaf bytes.
pub fn decode_leaves(leaves: &[Bytes], spec: &SpaceSpec) -> Result<SpaceValue, LeafError> {
    let specs = native::leaf_specs(spec);
    if leaves.len() != specs.len() {
        return Err(LeafError::LengthMismatch(format!(
            "got {} leaves, spec expects {}",
            leaves.len(),
            specs.len()
        )));
    }
    let values = leaves
        .iter()
        .zip(specs)
        .map(|(bytes, leaf_spec)| decode_whole_leaf(bytes, leaf_spec))
        .collect::<Result<Vec<_>, _>>()?;
    native::assemble_value(spec, values).map_err(structural_decode)
}

/// Encode `values.len()` lanes into one slab `Bytes` per canonical leaf.
pub fn encode_leaf_slab(values: &[SpaceValue], spec: &SpaceSpec) -> Result<Vec<Bytes>, LeafError> {
    let specs = native::leaf_specs(spec);
    let lanes = values
        .iter()
        .map(|value| native::flatten_leaves(spec, value))
        .collect::<Result<Vec<_>, _>>()
        .map_err(structural_encode)?;

    let encode_column = |(p, leaf_spec): (usize, &SpaceSpec)| -> Result<Bytes, LeafError> {
        let column = lanes.iter().map(|lane| lane[p]);
        if matches!(leaf_spec.spec.as_ref(), Some(SpaceKind::Text(_))) {
            encode_text_slab(column, lanes.len())
        } else if matches!(leaf_spec.spec.as_ref(), Some(SpaceKind::Box(_))) && !lanes.is_empty() {
            let tensors = column
                .map(|leaf_value| box_leaf(leaf_value, leaf_spec).cloned())
                .collect::<Result<Vec<_>, _>>()?;
            let slab = match tensors.as_slice() {
                [only] => only.clone(),
                lanes => native::Tensor::stack(lanes)
                    .map_err(|err| LeafError::Encode(err.to_string()))?,
            };
            Ok(tensor_wire_bytes(&slab))
        } else {
            // A fixed-stride slab has no per-lane framing: a wrong-arity lane would be re-sliced across lanes on decode.
            let stride = leaf_stride(leaf_spec)?;
            let mut slab = Slab::new(stride, lanes.len());
            for (lane, leaf_value) in column.enumerate() {
                let leaf = encode_leaf(leaf_value, leaf_spec)?;
                if leaf.len() != stride {
                    return Err(LeafError::LengthMismatch(format!(
                        "batch lane {lane} leaf: got {} bytes, expected stride {stride}",
                        leaf.len()
                    )));
                }
                slab.push(leaf);
            }
            Ok(slab.finish())
        }
    };
    let estimated_bytes = specs
        .iter()
        .map(|&leaf_spec| leaf_stride(leaf_spec).unwrap_or(0))
        .sum::<usize>()
        .saturating_mul(values.len());
    if estimated_bytes >= PARALLEL_SLAB_MIN_BYTES && specs.len() > 1 {
        specs
            .par_iter()
            .copied()
            .enumerate()
            .map(encode_column)
            .collect()
    } else {
        specs
            .iter()
            .copied()
            .enumerate()
            .map(encode_column)
            .collect()
    }
}

/// Split each leaf slab into `n` lanes and reassemble `n` typed values, each with memory of its
/// own.
pub fn decode_leaf_slab(
    leaves: &[Bytes],
    spec: &SpaceSpec,
    n: usize,
) -> Result<Vec<SpaceValue>, LeafError> {
    decode_slabs(leaves, spec, n, false)
}

/// [`decode_leaf_slab`] whose box lanes are views over their slab, for a caller that stacks them
/// again ([`Tensor::stack`](crate::Tensor::stack) then copies nothing): one lane kept keeps every
/// lane's memory.
pub fn decode_leaf_slab_views(
    leaves: &[Bytes],
    spec: &SpaceSpec,
    n: usize,
) -> Result<Vec<SpaceValue>, LeafError> {
    decode_slabs(leaves, spec, n, true)
}

fn decode_slabs(
    leaves: &[Bytes],
    spec: &SpaceSpec,
    n: usize,
    views: bool,
) -> Result<Vec<SpaceValue>, LeafError> {
    let specs = native::leaf_specs(spec);
    if leaves.len() != specs.len() {
        return Err(LeafError::LengthMismatch(format!(
            "got {} leaf slabs, spec expects {}",
            leaves.len(),
            specs.len()
        )));
    }
    let total_bytes: usize = leaves.iter().map(|slab| slab.len()).sum();
    let columns: Vec<Vec<SpaceValue>> = if total_bytes >= PARALLEL_SLAB_MIN_BYTES && specs.len() > 1
    {
        leaves
            .par_iter()
            .zip(specs.par_iter())
            .map(|(slab, &leaf_spec)| decode_leaf_column(slab, leaf_spec, n, views))
            .collect::<Result<_, _>>()?
    } else {
        leaves
            .iter()
            .zip(&specs)
            .map(|(slab, &leaf_spec)| decode_leaf_column(slab, leaf_spec, n, views))
            .collect::<Result<_, _>>()?
    };
    let mut per_lane: Vec<Vec<SpaceValue>> =
        (0..n).map(|_| Vec::with_capacity(specs.len())).collect();
    for column in columns {
        for (lane, value) in column.into_iter().enumerate() {
            per_lane[lane].push(value);
        }
    }
    per_lane
        .into_iter()
        .map(|values| native::assemble_value(spec, values).map_err(structural_decode))
        .collect()
}

/// One lane's leaf is its own slab: only several lanes are copied together.
enum Slab {
    One(Option<Bytes>),
    Many(Vec<u8>),
}

impl Slab {
    fn new(stride: usize, lanes: usize) -> Self {
        if lanes == 1 {
            Self::One(None)
        } else {
            Self::Many(Vec::with_capacity(stride.saturating_mul(lanes)))
        }
    }

    fn push(&mut self, leaf: Bytes) {
        match self {
            Self::One(only) => *only = Some(leaf),
            Self::Many(buf) => buf.extend_from_slice(&leaf),
        }
    }

    fn finish(self) -> Bytes {
        match self {
            Self::One(only) => only.unwrap_or_default(),
            Self::Many(buf) => Bytes::from(buf),
        }
    }
}

fn encode_leaf(value: &SpaceValue, spec: &SpaceSpec) -> Result<Bytes, LeafError> {
    match (spec.spec.as_ref(), value) {
        (Some(SpaceKind::Box(_)), value) => Ok(tensor_wire_bytes(box_leaf(value, spec)?)),
        (Some(SpaceKind::Discrete(_)), SpaceValue::Discrete(index)) => {
            range_check(*index, spec.dtype)?;
            Ok(Bytes::from(encode_int_sequence(&[*index], spec.dtype)?))
        }
        (Some(SpaceKind::MultiBinary(_)), SpaceValue::MultiBinary(flags)) => Ok(Bytes::from(
            flags.iter().map(|f| u8::from(*f)).collect::<Vec<u8>>(),
        )),
        (Some(SpaceKind::MultiDiscrete(_)), SpaceValue::MultiDiscrete(values)) => {
            for value in values {
                range_check(*value, spec.dtype)?;
            }
            Ok(Bytes::from(encode_int_sequence(values, spec.dtype)?))
        }
        (Some(SpaceKind::Text(_)), SpaceValue::Text(text)) => {
            Ok(Bytes::from(text.clone().into_bytes()))
        }
        _ => Err(wrong_kind(spec)),
    }
}

fn wrong_kind(spec: &SpaceSpec) -> LeafError {
    LeafError::Encode(format!(
        "value kind did not match leaf space {:?}",
        spec.space_type()
    ))
}

/// The tensor of a box leaf. The wire carries raw bytes only: a same-byte-count tensor of
/// another shape or dtype would reinterpret on decode.
fn box_leaf<'a>(value: &'a SpaceValue, spec: &SpaceSpec) -> Result<&'a native::Tensor, LeafError> {
    let SpaceValue::Box(tensor) = value else {
        return Err(wrong_kind(spec));
    };
    if tensor.dtype() != spec.dtype || tensor.shape() != spec.shape.as_slice() {
        return Err(LeafError::Encode(format!(
            "box leaf {:?}{:?} does not match spec {:?}{:?}",
            tensor.dtype(),
            tensor.shape(),
            spec.dtype,
            spec.shape
        )));
    }
    Ok(tensor)
}

/// A leaf that is its whole buffer: a box shares it when it is aligned, so no other lane is
/// kept alive with it. A buffer that is a slice of a larger one keeps that one alive.
fn decode_whole_leaf(leaf: &Bytes, spec: &SpaceSpec) -> Result<SpaceValue, LeafError> {
    match spec.spec.as_ref() {
        Some(SpaceKind::Box(_)) => Ok(SpaceValue::Box(
            native::Tensor::from_bytes(leaf.clone(), &spec.shape, spec.dtype)
                .map_err(|err| LeafError::Decode(format!("invalid box payload: {err}")))?,
        )),
        _ => decode_leaf(leaf, spec),
    }
}

fn decode_leaf(bytes: &[u8], spec: &SpaceSpec) -> Result<SpaceValue, LeafError> {
    match spec.spec.as_ref() {
        Some(SpaceKind::Box(_)) => Ok(SpaceValue::Box(
            native::Tensor::from_slice(bytes, &spec.shape, spec.dtype)
                .map_err(|err| LeafError::Decode(format!("invalid box payload: {err}")))?,
        )),
        Some(SpaceKind::Discrete(_)) => {
            exact_len(bytes.len(), native::dtype_size(spec.dtype), "discrete")?;
            let value = *decode_int_sequence(bytes, spec.dtype)?
                .first()
                .ok_or_else(|| LeafError::LengthMismatch("empty discrete leaf".into()))?;
            range_check(value, spec.dtype)?;
            Ok(SpaceValue::Discrete(value))
        }
        Some(SpaceKind::MultiBinary(_)) => {
            let numel = numel(spec)?;
            exact_len(bytes.len(), numel, "multibinary")?;
            Ok(SpaceValue::MultiBinary(
                crate::spaces::multi_binary_bits(bytes.iter().map(|b| i64::from(*b)))
                    .map_err(|err| LeafError::Decode(err.to_string()))?,
            ))
        }
        Some(SpaceKind::MultiDiscrete(_)) => {
            exact_len(
                bytes.len(),
                numel(spec)? * native::dtype_size(spec.dtype),
                "multidiscrete",
            )?;
            Ok(SpaceValue::MultiDiscrete(decode_int_sequence(
                bytes, spec.dtype,
            )?))
        }
        Some(SpaceKind::Text(_)) => Ok(SpaceValue::Text(decode_utf8(bytes)?)),
        _ => Err(LeafError::Decode(format!(
            "not a fundamental leaf: {:?}",
            spec.space_type()
        ))),
    }
}

fn decode_leaf_column(
    slab: &Bytes,
    spec: &SpaceSpec,
    n: usize,
    views: bool,
) -> Result<Vec<SpaceValue>, LeafError> {
    if matches!(spec.spec.as_ref(), Some(SpaceKind::Text(_))) {
        return decode_text_slab(slab, n);
    }
    let stride = leaf_stride(spec)?;
    let want = stride
        .checked_mul(n)
        .ok_or_else(|| LeafError::Decode("slab size overflow".into()))?;
    if slab.len() != want {
        return Err(LeafError::LengthMismatch(format!(
            "slab: got {} bytes, expected {n} lanes * {stride}",
            slab.len()
        )));
    }
    if stride == 0 {
        return (0..n).map(|_| decode_leaf(&[], spec)).collect();
    }
    if n == 1 {
        return Ok(vec![decode_whole_leaf(slab, spec)?]);
    }
    if views && matches!(spec.spec.as_ref(), Some(SpaceKind::Box(_))) {
        let shape: Vec<i64> = std::iter::once(n as i64)
            .chain(spec.shape.iter().copied())
            .collect();
        return native::Tensor::from_bytes(slab.clone(), &shape, spec.dtype)
            .and_then(|batch| batch.unstack())
            .map(|lanes| lanes.into_iter().map(SpaceValue::Box).collect())
            .map_err(|err| LeafError::Decode(format!("invalid box payload: {err}")));
    }
    if slab.len() >= PARALLEL_SLAB_MIN_BYTES {
        return slab
            .par_chunks(stride)
            .map(|chunk| decode_leaf(chunk, spec))
            .collect();
    }
    slab.chunks_exact(stride)
        .map(|chunk| decode_leaf(chunk, spec))
        .collect()
}

fn encode_text_slab<'a>(
    column: impl Iterator<Item = &'a SpaceValue>,
    n: usize,
) -> Result<Bytes, LeafError> {
    let mut bodies = Vec::with_capacity(n);
    for value in column {
        match value {
            SpaceValue::Text(text) => bodies.push(text.as_str()),
            _ => {
                return Err(LeafError::Encode("expected Text leaf in batch".into()));
            }
        }
    }
    let mut buf = Vec::new();
    buf.extend_from_slice(&(n as u64).to_le_bytes());
    for text in &bodies {
        buf.extend_from_slice(&(text.len() as u64).to_le_bytes());
    }
    for text in &bodies {
        buf.extend_from_slice(text.as_bytes());
    }
    Ok(Bytes::from(buf))
}

fn decode_text_slab(slab: &[u8], n: usize) -> Result<Vec<SpaceValue>, LeafError> {
    let mut cur = 0;
    let count = usize_from_u64(read_u64(slab, &mut cur)?)?;
    if count != n {
        return Err(LeafError::LengthMismatch(format!(
            "text slab count {count} != N {n}"
        )));
    }
    let lens = (0..n)
        .map(|_| read_u64(slab, &mut cur).and_then(usize_from_u64))
        .collect::<Result<Vec<_>, _>>()?;
    let mut out = Vec::with_capacity(n);
    for len in lens {
        let end = cur
            .checked_add(len)
            .ok_or_else(|| LeafError::Decode("text length overflow".into()))?;
        let bytes = slab
            .get(cur..end)
            .ok_or_else(|| LeafError::LengthMismatch("text slab body truncated".into()))?;
        out.push(SpaceValue::Text(decode_utf8(bytes)?));
        cur = end;
    }
    if cur != slab.len() {
        return Err(LeafError::LengthMismatch(
            "trailing bytes in text slab".into(),
        ));
    }
    Ok(out)
}

fn usize_from_u64(v: u64) -> Result<usize, LeafError> {
    usize::try_from(v)
        .map_err(|_| LeafError::LengthMismatch("text slab length exceeds usize".into()))
}

fn read_u64(buf: &[u8], cur: &mut usize) -> Result<u64, LeafError> {
    let end = *cur + 8;
    let bytes = buf
        .get(*cur..end)
        .ok_or_else(|| LeafError::LengthMismatch("text slab header truncated".into()))?;
    *cur = end;
    Ok(u64::from_le_bytes(bytes.try_into().expect("8-byte slice")))
}

fn range_check(value: i64, dtype: native::DType) -> Result<(), LeafError> {
    native::check_int_in_dtype_range(value, dtype)
        .map_err(|err| LeafError::OutOfRange(err.to_string()))
}

fn exact_len(got: usize, want: usize, what: &str) -> Result<(), LeafError> {
    if got != want {
        return Err(LeafError::LengthMismatch(format!(
            "{what} leaf: got {got} bytes, expected {want}"
        )));
    }
    Ok(())
}

fn leaf_stride(spec: &SpaceSpec) -> Result<usize, LeafError> {
    let per_elem = if matches!(spec.spec.as_ref(), Some(SpaceKind::MultiBinary(_))) {
        1
    } else {
        native::dtype_size(spec.dtype)
    };
    numel(spec)?
        .checked_mul(per_elem)
        .ok_or_else(|| LeafError::Decode("leaf stride overflow".into()))
}

fn numel(spec: &SpaceSpec) -> Result<usize, LeafError> {
    let count = match spec.spec.as_ref() {
        Some(SpaceKind::Box(_) | SpaceKind::MultiBinary(_)) => shape_numel(&spec.shape),
        Some(SpaceKind::Discrete(_)) => Some(1),
        Some(SpaceKind::MultiDiscrete(m)) => Some(m.nvec.len()),
        _ => None,
    };
    count.ok_or_else(|| LeafError::Decode(format!("no fixed numel for {:?}", spec.space_type())))
}

fn shape_numel(shape: &[i64]) -> Option<usize> {
    shape.iter().try_fold(1usize, |acc, dim| {
        usize::try_from(*dim).ok().and_then(|d| acc.checked_mul(d))
    })
}

fn decode_utf8(bytes: &[u8]) -> Result<String, LeafError> {
    Ok(std::str::from_utf8(bytes)
        .map_err(|err| LeafError::Decode(format!("text payload is not valid UTF-8: {err}")))?
        .to_owned())
}

fn tensor_wire_bytes(tensor: &native::Tensor) -> Bytes {
    match tensor.to_contiguous_bytes() {
        Cow::Borrowed(_) => {
            let start = tensor.byte_offset();
            Bytes::from_owner(SharedStorage(tensor.storage().clone()))
                .slice(start..start + tensor.nbytes())
        }
        Cow::Owned(gathered) => Bytes::from(gathered),
    }
}

struct SharedStorage(native::Storage);

impl AsRef<[u8]> for SharedStorage {
    fn as_ref(&self) -> &[u8] {
        self.0.as_slice()
    }
}

fn encode_int_sequence(values: &[i64], dtype: native::DType) -> Result<Vec<u8>, LeafError> {
    native::encode_i64_scalars(values, dtype)
        .map_err(|_| LeafError::Encode(format!("unsupported scalar encoding for dtype {dtype:?}")))
}

fn decode_int_sequence(bytes: &[u8], dtype: native::DType) -> Result<Vec<i64>, LeafError> {
    if dtype == native::DType::Unspecified {
        return Err(LeafError::Decode(
            "cannot decode scalar bytes with unspecified dtype".to_string(),
        ));
    }
    native::decode_scalars(bytes, dtype)
        .map_err(|err| LeafError::Decode(err.to_string()))?
        .into_iter()
        .map(|value| match value {
            Scalar::Bool(value) => Ok(i64::from(value)),
            Scalar::Int(value) => Ok(value),
            Scalar::Float(value) => float_to_int(value),
        })
        .collect()
}

fn float_to_int(value: f64) -> Result<i64, LeafError> {
    if !value.is_finite() {
        return Err(LeafError::Decode(format!(
            "non-finite value {value} is not a valid integer"
        )));
    }
    if value.fract() != 0.0 {
        return Err(LeafError::Decode(format!(
            "fractional value {value} is not a valid integer"
        )));
    }
    // `i64::MAX as f64` rounds up to 2^63, so the exclusive upper bound is 2^63.
    if value < i64::MIN as f64 || value >= -(i64::MIN as f64) {
        return Err(LeafError::Decode(format!(
            "value {value} is out of range for a 64-bit integer"
        )));
    }
    Ok(value as i64)
}

fn structural_encode(err: native::errors::SpaceError) -> LeafError {
    LeafError::Encode(err.to_string())
}

fn structural_decode(err: native::errors::SpaceError) -> LeafError {
    LeafError::Decode(err.to_string())
}

#[cfg(test)]
mod tests;
