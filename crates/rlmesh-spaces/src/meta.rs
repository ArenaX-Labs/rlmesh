use std::collections::BTreeMap;

use crate::{DType, Scalar, Tensor, decode_scalars};

#[derive(Debug, Clone, PartialEq)]
pub enum MetaValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    Bytes(Vec<u8>),
    List(Vec<MetaValue>),
    Map(MetaMap),
    /// A numeric or bool array (a NumPy array; shape `[]` a NumPy scalar).
    Tensor(Tensor),
    /// An array of other elements (a NumPy object array): its shape and its
    /// elements, row-major.
    Array {
        shape: Vec<i64>,
        items: Vec<MetaValue>,
    },
}

pub type MetaMap = BTreeMap<String, MetaValue>;

impl MetaValue {
    /// This value with every array as nested lists by shape (a shape-`[]` array as
    /// its bare element), for a reader that carries no arrays (the v1 wire, the
    /// Rust facade's `Value`).
    pub fn lowered(&self) -> MetaValue {
        match self {
            Self::Tensor(tensor) => {
                let bytes = tensor.to_contiguous_bytes();
                let elements: Vec<MetaValue> = if tensor.dtype() == DType::Uint64 {
                    bytes
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|raw| {
                            let n = u64::from_le_bytes(*raw);
                            i64::try_from(n).map_or(Self::Float(n as f64), Self::Int)
                        })
                        .collect()
                } else {
                    decode_scalars(&bytes, tensor.dtype())
                        .unwrap_or_default()
                        .into_iter()
                        .map(|scalar| match scalar {
                            Scalar::Bool(flag) => Self::Bool(flag),
                            Scalar::Int(n) => Self::Int(n),
                            Scalar::Float(x) => Self::Float(x),
                        })
                        .collect()
                };
                nested(elements, tensor.shape())
            }
            Self::Array { shape, items } => {
                nested(items.iter().map(Self::lowered).collect(), shape)
            }
            Self::List(items) => Self::List(items.iter().map(Self::lowered).collect()),
            Self::Map(map) => Self::Map(
                map.iter()
                    .map(|(key, value)| (key.clone(), value.lowered()))
                    .collect(),
            ),
            other => other.clone(),
        }
    }

    /// Whether a flag or a number is true, on its own or as the one element of an array or a
    /// list. `None` for several elements, for none and for any other kind.
    pub fn truth(&self) -> Option<bool> {
        match self {
            Self::Bool(value) => Some(*value),
            Self::Int(value) => Some(*value != 0),
            Self::Float(value) => Some(*value != 0.0),
            Self::List(items) | Self::Array { items, .. } => match items.as_slice() {
                [only] => only.truth(),
                _ => None,
            },
            Self::Tensor(tensor) if tensor.shape().iter().all(|len| *len == 1) => {
                self.lowered().truth()
            }
            _ => None,
        }
    }
}

fn nested(elements: Vec<MetaValue>, shape: &[i64]) -> MetaValue {
    fn nest(elements: &mut impl Iterator<Item = MetaValue>, shape: &[i64]) -> MetaValue {
        let (&len, rest) = shape.split_first().unwrap_or((&0, &[]));
        MetaValue::List(
            (0..len.max(0))
                .map(|_| {
                    if rest.is_empty() {
                        elements.next().unwrap_or(MetaValue::Null)
                    } else {
                        nest(elements, rest)
                    }
                })
                .collect(),
        )
    }
    let mut elements = elements.into_iter();
    if shape.is_empty() {
        return elements.next().unwrap_or(MetaValue::Null);
    }
    nest(&mut elements, shape)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arrays_lower_to_nested_lists_and_a_scalar_to_its_element() {
        let bytes: Vec<u8> = [1_i16, 2, 3, 4, 5, 6]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let grid = Tensor::from_vec(bytes, vec![2, 3], DType::Int16).unwrap();
        let int = MetaValue::Int;
        assert_eq!(
            MetaValue::Tensor(grid).lowered(),
            MetaValue::List(vec![
                MetaValue::List(vec![int(1), int(2), int(3)]),
                MetaValue::List(vec![int(4), int(5), int(6)]),
            ])
        );
        let scalar = Tensor::from_vec(0.5_f32.to_le_bytes().to_vec(), vec![], DType::Float32);
        assert_eq!(
            MetaValue::Tensor(scalar.unwrap()).lowered(),
            MetaValue::Float(0.5)
        );
        let objects = MetaValue::Array {
            shape: vec![2],
            items: vec![MetaValue::String("a".into()), MetaValue::Null],
        };
        assert_eq!(
            objects.lowered(),
            MetaValue::List(vec![MetaValue::String("a".into()), MetaValue::Null])
        );
    }

    #[test]
    fn one_element_has_a_truth_and_several_or_none_have_not() {
        use MetaValue::{Bool, Float, Int, List};
        let array = |bytes: &[u8], shape: &[i64], dtype| {
            MetaValue::Tensor(Tensor::from_vec(bytes.into(), shape.into(), dtype).unwrap())
        };
        let object = |items: Vec<MetaValue>| MetaValue::Array {
            shape: vec![items.len() as i64],
            items,
        };
        for (value, truth) in [
            (array(&[0], &[], DType::Bool), Some(false)),
            (array(&[1], &[], DType::Bool), Some(true)),
            (array(&[0], &[1], DType::Bool), Some(false)),
            (array(&[1], &[1, 1], DType::Bool), Some(true)),
            (array(&[0; 8], &[], DType::Int64), Some(false)),
            (array(&[255; 8], &[], DType::Uint64), Some(true)),
            (
                array(&(-0.0_f32).to_le_bytes(), &[], DType::Float32),
                Some(false),
            ),
            (
                array(&f64::NAN.to_le_bytes(), &[1], DType::Float64),
                Some(true),
            ),
            (array(&[1, 1], &[2], DType::Bool), None),
            (array(&[], &[0], DType::Bool), None),
            (List(vec![Bool(false)]), Some(false)),
            (List(vec![List(vec![Int(2)])]), Some(true)),
            (List(vec![Float(1.0), Float(1.0)]), None),
            (List(vec![]), None),
            (object(vec![Bool(false)]), Some(false)),
            (object(vec![Bool(true), Bool(true)]), None),
            (MetaValue::String("False".into()), None),
            (MetaValue::Null, None),
        ] {
            assert_eq!(value.truth(), truth, "{value:?}");
        }
    }
}
