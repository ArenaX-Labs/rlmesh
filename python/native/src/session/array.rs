//! Arrays from Python as session tensors, with NumPy's `same_kind` casts
//! between their dtypes. No array library is imported.

use std::borrow::Cow;
use std::ffi::{CStr, CString};

use pyo3::buffer::{ElementType, PyUntypedBuffer};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyFloat, PyInt, PyList, PyMemoryView, PyTuple};
use rlmesh_session::spec::apply::Tensor;
use rlmesh_session::wire::{DType, FieldSpec, PartSpec};

use crate::spaces::{PyTensor, c_contiguous_bytes, import_tensor};

/// An array read from Python: its dtype, shape and C-order element bytes,
/// borrowed from the exporter when they can be.
pub(crate) struct Array<'a> {
    pub(crate) dtype: DType,
    pub(crate) shape: Vec<u32>,
    pub(crate) data: Cow<'a, [u8]>,
}

/// Why a Python value is not an array the session takes.
pub(crate) enum Refused {
    /// An array of something other than numbers, with its dtype as Python names it.
    NotNumeric(String),
    /// Any other refusal, already worded.
    Error(PyErr),
}

impl From<PyErr> for Refused {
    fn from(err: PyErr) -> Self {
        Self::Error(err)
    }
}

/// Reads `value` as an array and hands it to `read`, trying in order: a
/// native `Tensor`; a buffer exporter of native-endian numbers (`bytes` is
/// 1-D `uint8`); a `__dlpack__` exporter; a Python `bool`, `int` or `float`,
/// or a rectangular nest of lists and tuples of them.
pub(crate) fn with_array<R>(
    entry: &str,
    value: &Bound<'_, PyAny>,
    read: impl FnOnce(Array<'_>) -> PyResult<R>,
) -> Result<R, Refused> {
    if let Ok(tensor) = value.cast::<PyTensor>() {
        return Ok(read(native(entry, &tensor.get().inner)?)?);
    }
    if let Ok(buffer) = PyUntypedBuffer::get(value) {
        let dtype = buffer_dtype(value, buffer.format(), buffer.item_size())?;
        let shape = dims(entry, buffer.shape().iter().copied())?;
        let data = match c_contiguous_bytes(&buffer) {
            Some(bytes) => Cow::Borrowed(bytes),
            None => Cow::Owned(c_order(value)?),
        };
        return Ok(read(Array { dtype, shape, data })?);
    }
    // A 0-d exporter (a NumPy scalar) leaves out the shape that PyUntypedBuffer requires.
    if let Ok(view) = PyMemoryView::from(value) {
        let format: String = view.getattr("format")?.extract()?;
        let format = CString::new(format).map_err(|err| PyValueError::new_err(err.to_string()))?;
        let dtype = buffer_dtype(value, &format, view.getattr("itemsize")?.extract()?)?;
        let shape = dims(
            entry,
            view.getattr("shape")?.extract::<Vec<usize>>()?.into_iter(),
        )?;
        let data = view
            .call_method0("tobytes")?
            .cast_into::<PyBytes>()
            .map_err(PyErr::from)?;
        return Ok(read(Array {
            dtype,
            shape,
            data: Cow::Borrowed(data.as_bytes()),
        })?);
    }
    if value.hasattr("__dlpack__")? {
        let tensor = import_tensor(value).map_err(|err| {
            let py = value.py();
            PyErr::from_type(err.get_type(py), format!("{entry}: {}", err.value(py)))
        })?;
        return Ok(read(native(entry, &tensor)?)?);
    }
    let mut leaves = Vec::new();
    let shape = nest(entry, value, 0, &mut leaves)?;
    let shape = dims(entry, shape.into_iter())?;
    let (dtype, data) = pack(&leaves);
    Ok(read(Array {
        dtype,
        shape,
        data: Cow::Owned(data),
    })?)
}

fn c_order(value: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    let bytes = PyMemoryView::from(value)?.call_method0("tobytes")?;
    Ok(bytes.cast_into::<PyBytes>()?.as_bytes().to_vec())
}

/// `value` as an owned session tensor, of its own dtype.
pub(crate) fn tensor_from_py(entry: &str, value: &Bound<'_, PyAny>) -> PyResult<Tensor> {
    with_array(entry, value, |array| {
        Ok(Tensor {
            dtype: array.dtype,
            shape: array.shape,
            data: array.data.into_owned(),
        })
    })
    .map_err(|refused| match refused {
        Refused::NotNumeric(dtype) => {
            PyTypeError::new_err(format!("{entry}: {dtype} is not a numeric array"))
        }
        Refused::Error(err) => err,
    })
}

/// One sample of `part` from Python, one value per field in declaration
/// order, as each field's bytes. A text part takes a `str`. Any other field
/// takes an array of its declared element count, cast to its dtype when the
/// cast is `same_kind`.
pub(crate) fn sample_from_py(
    path: &str,
    part: &PartSpec,
    values: &[Bound<'_, PyAny>],
) -> PyResult<Vec<Vec<u8>>> {
    if values.len() != part.fields.len() {
        return Err(PyValueError::new_err(format!(
            "{path}: {} values for {} fields",
            values.len(),
            part.fields.len()
        )));
    }
    part.fields
        .iter()
        .zip(values)
        .map(|(field, value)| {
            if field.dtype == DType::Utf8 {
                return value
                    .extract::<String>()
                    .map(String::into_bytes)
                    .map_err(|_| PyTypeError::new_err(format!("{path} is text: publish a str")));
            }
            field_bytes(&format!("{path}.{}", field.name), field, value)
        })
        .collect()
}

fn field_bytes(entry: &str, field: &FieldSpec, value: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    let to = field.dtype;
    with_array(entry, value, |array| {
        if array.dtype != to && !same_kind(array.dtype, to) {
            return Err(cannot_publish(entry, array.dtype.name(), to));
        }
        let count: u64 = array.shape.iter().map(|&d| u64::from(d)).product();
        let declared = field.elements().unwrap_or(u64::MAX);
        if count != declared {
            return Err(PyValueError::new_err(format!(
                "{entry}: {} has {count} elements, the part declares {:?}",
                tuple(&array.shape),
                field.shape
            )));
        }
        Ok(if array.dtype == to {
            array.data.into_owned()
        } else {
            cast(&array.data, array.dtype, to)
        })
    })
    .map_err(|refused| match refused {
        Refused::NotNumeric(dtype) => cannot_publish(entry, &dtype, to),
        Refused::Error(err) => err,
    })
}

fn cannot_publish(entry: &str, from: &str, to: DType) -> PyErr {
    PyTypeError::new_err(format!("{entry}: cannot publish {from} as {to}"))
}

/// A shape as Python writes a tuple: `()`, `(3,)`, `(2, 3)`.
fn tuple(shape: &[u32]) -> String {
    match shape {
        [one] => format!("({one},)"),
        _ => format!(
            "({})",
            shape
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

fn native<'a>(entry: &str, tensor: &'a rlmesh_spaces::Tensor) -> Result<Array<'a>, Refused> {
    let name = tensor.dtype().name();
    let dtype = DType::from_name(name)
        .filter(|d| *d != DType::Utf8)
        .ok_or_else(|| Refused::NotNumeric(name.to_string()))?;
    Ok(Array {
        dtype,
        shape: dims(entry, tensor.shape().iter().map(|&d| d as usize))?,
        data: tensor.to_contiguous_bytes(),
    })
}

fn dims(entry: &str, shape: impl Iterator<Item = usize>) -> PyResult<Vec<u32>> {
    shape
        .map(|d| {
            u32::try_from(d)
                .map_err(|_| PyValueError::new_err(format!("{entry}: dimension {d} is too large")))
        })
        .collect()
}

fn buffer_dtype(value: &Bound<'_, PyAny>, format: &CStr, size: usize) -> Result<DType, Refused> {
    let element = ElementType::from_format(format);
    let format = format.to_bytes();
    let native = if cfg!(target_endian = "little") {
        b'<'
    } else {
        b'>'
    };
    let foreign =
        matches!(format.first(), Some(b'<' | b'>' | b'!')) && format.first() != Some(&native);
    let dtype = match element {
        _ if foreign => None,
        ElementType::Bool if size == 1 => Some(DType::Bool),
        ElementType::UnsignedInteger { bytes } if bytes == size => match bytes {
            1 => Some(DType::U8),
            2 => Some(DType::U16),
            4 => Some(DType::U32),
            8 => Some(DType::U64),
            _ => None,
        },
        ElementType::SignedInteger { bytes } if bytes == size => match bytes {
            1 => Some(DType::I8),
            2 => Some(DType::I16),
            4 => Some(DType::I32),
            8 => Some(DType::I64),
            _ => None,
        },
        ElementType::Float { bytes } if bytes == size => match bytes {
            2 => Some(DType::F16),
            4 => Some(DType::F32),
            8 => Some(DType::F64),
            _ => None,
        },
        _ => None,
    };
    dtype.ok_or_else(|| {
        let named = value
            .getattr("dtype")
            .and_then(|d| d.str())
            .map(|d| d.to_string());
        Refused::NotNumeric(named.unwrap_or_else(|_| String::from_utf8_lossy(format).into_owned()))
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Leaf {
    Bool(bool),
    Int(i64),
    Float(f64),
}

impl Leaf {
    fn int(self) -> i64 {
        match self {
            Self::Bool(flag) => i64::from(flag),
            Self::Int(number) => number,
            Self::Float(number) => number as i64,
        }
    }

    fn float(self) -> f64 {
        match self {
            Self::Bool(flag) => f64::from(u8::from(flag)),
            Self::Int(number) => number as f64,
            Self::Float(number) => number,
        }
    }
}

/// The most dimensions a nest may have, NumPy's own limit; deeper ones are refused before
/// the recursion can exhaust the stack.
const MAX_DIMS: usize = 64;

/// The shape of a number or a rectangular nest of lists and tuples; pushes its numbers in C order.
fn nest(
    entry: &str,
    value: &Bound<'_, PyAny>,
    depth: usize,
    leaves: &mut Vec<Leaf>,
) -> PyResult<Vec<usize>> {
    let items = if let Ok(list) = value.cast::<PyList>() {
        list.iter().collect::<Vec<_>>()
    } else if let Ok(tuple) = value.cast::<PyTuple>() {
        tuple.iter().collect::<Vec<_>>()
    } else {
        leaves.push(leaf(entry, value)?);
        return Ok(Vec::new());
    };
    if depth == MAX_DIMS {
        return Err(PyValueError::new_err(format!(
            "{entry}: a nested sequence of more than {MAX_DIMS} dimensions is not an array"
        )));
    }
    let mut inner: Option<Vec<usize>> = None;
    for item in &items {
        let shape = nest(entry, item, depth + 1, leaves)?;
        match &inner {
            Some(first) if *first != shape => {
                return Err(PyValueError::new_err(format!(
                    "{entry}: a ragged nested sequence is not an array"
                )));
            }
            Some(_) => {}
            None => inner = Some(shape),
        }
    }
    let mut shape = vec![items.len()];
    shape.extend(inner.unwrap_or_default());
    Ok(shape)
}

fn leaf(entry: &str, value: &Bound<'_, PyAny>) -> PyResult<Leaf> {
    if let Ok(flag) = value.cast::<PyBool>() {
        return Ok(Leaf::Bool(flag.is_true()));
    }
    if value.cast::<PyInt>().is_ok() {
        return value
            .extract::<i64>()
            .map(Leaf::Int)
            .map_err(|_| PyValueError::new_err(format!("{entry}: {value} does not fit int64")));
    }
    if let Ok(number) = value.cast::<PyFloat>() {
        return Ok(Leaf::Float(number.value()));
    }
    // A NumPy or Torch scalar inside a list: a bool, an integer (`__index__`), a float (`__float__`).
    if let Ok(flag) = value.extract::<bool>() {
        return Ok(Leaf::Bool(flag));
    }
    if let Ok(number) = value.extract::<i64>() {
        return Ok(Leaf::Int(number));
    }
    if let Ok(number) = value.extract::<f64>() {
        return Ok(Leaf::Float(number));
    }
    Err(PyTypeError::new_err(format!(
        "{entry}: expected an array, got {}",
        value
            .get_type()
            .name()
            .map_or_else(|_| "?".into(), |n| n.to_string())
    )))
}

/// Numbers as one array: `bool` when all are, else `int64` when none is a
/// float, else `float64`, the type of an empty nest too, as in NumPy.
fn pack(leaves: &[Leaf]) -> (DType, Vec<u8>) {
    if !leaves.is_empty() && leaves.iter().all(|l| matches!(l, Leaf::Bool(_))) {
        let data = leaves
            .iter()
            .map(|l| u8::from(*l == Leaf::Bool(true)))
            .collect();
        return (DType::Bool, data);
    }
    if !leaves.is_empty() && !leaves.iter().any(|l| matches!(l, Leaf::Float(_))) {
        let data = leaves.iter().flat_map(|l| l.int().to_le_bytes()).collect();
        return (DType::I64, data);
    }
    let data = leaves
        .iter()
        .flat_map(|l| l.float().to_le_bytes())
        .collect();
    (DType::F64, data)
}

/// NumPy's kinds, in its `same_kind` order: a cast may go to its own kind or
/// a later one.
fn kind(dtype: DType) -> Option<u8> {
    match dtype {
        DType::Bool => Some(0),
        DType::U8 | DType::U16 | DType::U32 | DType::U64 => Some(1),
        DType::I8 | DType::I16 | DType::I32 | DType::I64 => Some(2),
        DType::F16 | DType::F32 | DType::F64 => Some(3),
        DType::Utf8 => None,
    }
}

/// Whether NumPy casts `from` to `to` under `casting="same_kind"`.
pub(crate) fn same_kind(from: DType, to: DType) -> bool {
    matches!((kind(from), kind(to)), (Some(from), Some(to)) if from <= to)
}

#[derive(Clone, Copy)]
enum Number {
    Unsigned(u64),
    Signed(i64),
    Float(f64),
}

fn read(dtype: DType, bytes: &[u8]) -> Number {
    let mut word = [0u8; 8];
    word[..bytes.len()].copy_from_slice(bytes);
    let unsigned = u64::from_le_bytes(word);
    match dtype {
        DType::Bool => Number::Unsigned(u64::from(unsigned != 0)),
        DType::U8 | DType::U16 | DType::U32 | DType::U64 | DType::Utf8 => {
            Number::Unsigned(unsigned)
        }
        DType::I8 => Number::Signed(i64::from(unsigned as u8 as i8)),
        DType::I16 => Number::Signed(i64::from(unsigned as u16 as i16)),
        DType::I32 => Number::Signed(i64::from(unsigned as u32 as i32)),
        DType::I64 => Number::Signed(unsigned as i64),
        DType::F16 => Number::Float(f64::from(half::f16::from_bits(unsigned as u16))),
        DType::F32 => Number::Float(f64::from(f32::from_bits(unsigned as u32))),
        DType::F64 => Number::Float(f64::from_bits(unsigned)),
    }
}

fn write(dtype: DType, number: Number, out: &mut Vec<u8>) {
    macro_rules! to {
        ($t:ty) => {
            match number {
                Number::Unsigned(v) => v as $t,
                Number::Signed(v) => v as $t,
                Number::Float(v) => v as $t,
            }
        };
    }
    match dtype {
        DType::Bool => out.push(u8::from(to!(f64) != 0.0)),
        DType::U8 | DType::Utf8 => out.push(to!(u8)),
        DType::U16 => out.extend(to!(u16).to_le_bytes()),
        DType::U32 => out.extend(to!(u32).to_le_bytes()),
        DType::U64 => out.extend(to!(u64).to_le_bytes()),
        DType::I8 => out.extend(to!(i8).to_le_bytes()),
        DType::I16 => out.extend(to!(i16).to_le_bytes()),
        DType::I32 => out.extend(to!(i32).to_le_bytes()),
        DType::I64 => out.extend(to!(i64).to_le_bytes()),
        DType::F16 => out.extend(rlmesh_spaces::f64_to_f16_bits(to!(f64)).to_le_bytes()),
        DType::F32 => out.extend(to!(f32).to_le_bytes()),
        DType::F64 => out.extend(to!(f64).to_le_bytes()),
    }
}

/// Little-endian elements of `from` as `to`, converted as NumPy's `astype`
/// converts them: integers wrap, int to float rounds to nearest, float
/// narrowing rounds to nearest even.
pub(crate) fn cast(data: &[u8], from: DType, to: DType) -> Vec<u8> {
    let (step, size) = (from.size() as usize, to.size() as usize);
    let mut out = Vec::with_capacity(data.len() / step * size);
    for element in data.chunks_exact(step) {
        write(to, read(from, element), &mut out);
    }
    out
}

#[cfg(test)]
mod tests;
