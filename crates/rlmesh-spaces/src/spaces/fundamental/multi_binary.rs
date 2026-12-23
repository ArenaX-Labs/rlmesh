use crate::errors::{SpaceError, err_space};
use crate::spaces::{SpaceKind, SpaceSpec, SpaceValue, validate_space};
use crate::{DType, MultiBinarySpec};

#[must_use = "a space builder does nothing until .build() is called"]
pub struct MultiBinaryBuilder {
    shape: Vec<i64>,
    dtype: DType,
}

impl MultiBinaryBuilder {
    /// `MultiBinary(n: int)` sets shape to `[n]`.
    pub fn scalar(n: i64) -> Self {
        Self {
            shape: vec![n],
            dtype: DType::Uint8,
        }
    }

    /// `MultiBinary(shape: [d0, d1, ...])`.
    pub fn shape(shape: impl Into<Vec<i64>>) -> Self {
        Self {
            shape: shape.into(),
            dtype: DType::Uint8,
        }
    }

    pub fn dtype(mut self, dtype: DType) -> Self {
        self.dtype = dtype;
        self
    }

    pub fn build(self) -> Result<SpaceSpec, SpaceError> {
        let spec = SpaceSpec {
            shape: self.shape,
            dtype: self.dtype,
            spec: Some(SpaceKind::MultiBinary(MultiBinarySpec)),
        };

        validate_space(&spec)?;
        Ok(spec)
    }
}

pub(crate) fn validate_multibinary_at(spec: &SpaceSpec, path: &str) -> Result<(), SpaceError> {
    if spec.shape.is_empty() {
        return err_space!(path, "MultiBinary", "shape must be set (rank >= 1)");
    }
    if spec.dtype == DType::Unspecified {
        return err_space!(path, "MultiBinary", "dtype must be set");
    }
    // One byte per bit on the wire: a wider dtype would desync the leaf byte count from the stride.
    if crate::dtype_size(spec.dtype) != 1 {
        return err_space!(
            path,
            "MultiBinary",
            format!(
                "dtype must be a single-byte type (bool/uint8/int8), got {}",
                spec.dtype
            )
        );
    }

    for (i, &d) in spec.shape.iter().enumerate() {
        if d <= 0 {
            return err_space!(path, "MultiBinary", format!("shape[{i}] must be > 0"));
        }
    }

    if !matches!(&spec.spec, Some(SpaceKind::MultiBinary(_))) {
        return err_space!(path, "MultiBinary", "spec.multi_binary must be set");
    }

    Ok(())
}

/// The bits of a MultiBinary value from its elements in C order.
///
/// # Errors
///
/// An element other than 0 or 1, naming its position and value.
pub fn multi_binary_bits(elements: impl IntoIterator<Item = i64>) -> Result<Vec<bool>, SpaceError> {
    elements
        .into_iter()
        .enumerate()
        .map(|(i, element)| match element {
            0 => Ok(false),
            1 => Ok(true),
            other => err_space!(
                "$",
                "MultiBinary",
                format!("element {i} is {other}; an element is 0 or 1")
            ),
        })
        .collect()
}

pub(crate) fn contains_multibinary(
    space: &SpaceSpec,
    value: &SpaceValue,
    path: &str,
) -> Result<(), SpaceError> {
    let vals = match value {
        SpaceValue::MultiBinary(v) => v,
        _ => return err_space!(path, "expected MultiBinary value"),
    };

    if !matches!(&space.spec, Some(SpaceKind::MultiBinary(_))) {
        return err_space!(path, "space is not MultiBinary");
    }

    let expected_size: usize = space
        .shape
        .iter()
        .try_fold(1usize, |acc, &d| {
            usize::try_from(d).ok().and_then(|d| acc.checked_mul(d))
        })
        .ok_or_else(|| {
            SpaceError::invalid(
                path,
                "MultiBinary shape has an invalid or too-large dimension",
            )
        })?;

    if vals.len() != expected_size {
        return err_space!(
            path,
            format!(
                "MultiBinary size mismatch: expected {}, got {}",
                expected_size,
                vals.len()
            )
        );
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::spaces::fundamental::MultiBinaryBuilder;
    use crate::spaces::{SpaceValue, contains};

    #[test]
    fn test_multi_binary_bits_refuse_an_element_other_than_zero_or_one() {
        assert_eq!(
            super::multi_binary_bits([0, 1, 1]).unwrap(),
            vec![false, true, true]
        );
        for bad in [2, -1, 255] {
            let error = super::multi_binary_bits([1, 0, bad])
                .unwrap_err()
                .to_string();
            assert_eq!(
                error,
                format!("$: [MultiBinary] element 2 is {bad}; an element is 0 or 1")
            );
        }
    }

    #[test]
    fn test_multibinary_contains() {
        let space = MultiBinaryBuilder::scalar(3).build().unwrap();

        assert!(contains(&space, &SpaceValue::MultiBinary(vec![true, false, true])).is_ok());
        assert!(contains(&space, &SpaceValue::MultiBinary(vec![true, false])).is_err());
        assert!(contains(&space, &SpaceValue::Discrete(1)).is_err());
    }

    #[test]
    fn test_multibinary_requires_single_byte_dtype() {
        use crate::DType;

        assert!(
            MultiBinaryBuilder::scalar(3)
                .dtype(DType::Int32)
                .build()
                .is_err()
        );
        assert!(
            MultiBinaryBuilder::scalar(3)
                .dtype(DType::Uint16)
                .build()
                .is_err()
        );
        for dtype in [DType::Uint8, DType::Int8, DType::Bool] {
            assert!(
                MultiBinaryBuilder::scalar(3).dtype(dtype).build().is_ok(),
                "{dtype} should be a valid MultiBinary dtype"
            );
        }
    }
}
