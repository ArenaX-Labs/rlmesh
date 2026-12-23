#![allow(unsafe_code)]
use super::{handle::*, tensor::*};
use crate::abi::status::{RLMeshStatus as S, rlmesh_last_error_status};
use crate::border::tests::{lend, out_to};
use crate::space_handle::RLMeshStr;
use rlmesh::{DType, Value};
use std::ptr::{null, null_mut};

fn text(s: &str) -> RLMeshStr {
    RLMeshStr::borrowed(s)
}
fn int(n: i64) -> *mut RLMeshValue {
    let mut out = null_mut();
    assert_eq!(rlmesh_value_int(n, out_to(&mut out)), S::Ok);
    out
}

#[test]
fn the_header_and_the_library_agree_on_kinds() {
    let header = include_str!("../../include/rlmesh.h");
    assert!(header.contains("#define RLMESH_ABI_VERSION 7\n"));
    assert_eq!(crate::abi::rlmesh_abi_version(), 7);
    for (name, value) in [
        ("NONE", 1),
        ("BOOL", 2),
        ("INT", 3),
        ("FLOAT", 4),
        ("TEXT", 5),
        ("BYTES", 6),
        ("TENSOR", 7),
        ("LIST", 8),
        ("TUPLE", 9),
        ("DICT", 10),
    ] {
        assert!(header.contains(&format!("RLMESH_VALUE_{name} = {value}")));
    }
    assert_eq!(rlmesh_value_kind(lend(null())), RLMeshValueKind::Invalid);
    for (value, kind) in [
        (Value::None, RLMeshValueKind::None),
        (Value::Bool(true), RLMeshValueKind::Bool),
        (Value::Int(1), RLMeshValueKind::Int),
        (Value::Float(1.0), RLMeshValueKind::Float),
        (Value::Text(String::new()), RLMeshValueKind::Text),
        (Value::Bytes(vec![]), RLMeshValueKind::Bytes),
        (Value::List(vec![]), RLMeshValueKind::List),
        (Value::Tuple(vec![]), RLMeshValueKind::Tuple),
        (Value::Dict(Default::default()), RLMeshValueKind::Dict),
        (
            Value::Tensor(rlmesh::Tensor::new(&[0], &[1], DType::Uint8).unwrap()),
            RLMeshValueKind::Tensor,
        ),
    ] {
        let v = into_handle(value);
        assert_eq!(rlmesh_value_kind(lend(v)), kind);
        unsafe {
            rlmesh_value_free(v);
        }
    }
}

#[test]
fn scalar_reads_are_strict_and_preserve_outputs_on_failure() {
    let mut b = null_mut();
    let mut f = null_mut();
    let mut n = null_mut();
    assert_eq!(rlmesh_value_bool(true, out_to(&mut b)), S::Ok);
    assert_eq!(rlmesh_value_float(f64::NAN, out_to(&mut f)), S::Ok);
    assert_eq!(rlmesh_value_none(out_to(&mut n)), S::Ok);
    let i = int(1);
    let mut v = 91;
    assert_eq!(rlmesh_value_as_int(lend(b), out_to(&mut v)), S::Type);
    assert_eq!(v, 91);
    let mut f_out = 1.0;
    assert_eq!(rlmesh_value_as_float(lend(i), out_to(&mut f_out)), S::Type);
    let mut b_out = false;
    assert_eq!(rlmesh_value_as_bool(lend(b), out_to(&mut b_out)), S::Ok);
    assert!(b_out);
    assert!(!rlmesh_value_equals(lend(b), lend(i)));
    assert!(!rlmesh_value_equals(lend(f), lend(f)));
    assert_eq!(
        rlmesh_value_as_int(lend(null()), out_to(&mut v)),
        S::InvalidArgument
    );
    assert_eq!(rlmesh_value_int(1, out_to(null_mut())), S::InvalidArgument);
    unsafe {
        for v in [b, f, n, i] {
            rlmesh_value_free(v);
        }
    }
}

#[test]
fn text_bytes_and_keys_preserve_nuls_and_empty_presence() {
    let mut v = null_mut();
    let mut bytes = null_mut();
    assert_eq!(
        unsafe { rlmesh_value_text(text("a\0b"), out_to(&mut v)) },
        S::Ok
    );
    let copy = rlmesh_value_clone(lend(v));
    let mut view = text("");
    let mut other = text("");
    assert_eq!(rlmesh_value_as_text(lend(v), out_to(&mut view)), S::Ok);
    assert_eq!(rlmesh_value_as_text(lend(copy), out_to(&mut other)), S::Ok);
    assert_eq!(view.data, other.data);
    assert_eq!(view.len, 3);
    assert_eq!(
        unsafe { rlmesh_value_bytes(b"a\0b".as_ptr(), 3, out_to(&mut bytes)) },
        S::Ok
    );
    let mut data = null();
    let mut len = 0;
    assert_eq!(
        rlmesh_value_as_bytes(lend(bytes), out_to(&mut data), out_to(&mut len)),
        S::Ok
    );
    assert_eq!(unsafe { std::slice::from_raw_parts(data, len) }, b"a\0b");
    let keys = [text(""), text("a\0b")];
    let values = [v.cast_const(), bytes.cast_const()];
    let mut dict = null_mut();
    assert_eq!(
        unsafe { rlmesh_value_dict(keys.as_ptr(), values.as_ptr().cast(), 2, out_to(&mut dict)) },
        S::Ok
    );
    assert_eq!(
        rlmesh_value_dict_key_at(lend(dict), 0, out_to(&mut view)),
        S::Ok
    );
    assert!(!view.data.is_null());
    assert_eq!(view.len, 0);
    assert_eq!(
        rlmesh_value_dict_key_at(lend(dict), 2, out_to(&mut view)),
        S::Ok
    );
    assert!(view.data.is_null());
    let mut child = null();
    assert_eq!(
        unsafe { rlmesh_value_dict_get(lend(dict), text("a\0b"), out_to(&mut child)) },
        S::Ok
    );
    assert_eq!(rlmesh_value_kind(lend(child)), RLMeshValueKind::Bytes);
    let invalid = RLMeshStr {
        data: b"\xff".as_ptr().cast(),
        len: 1,
    };
    let mut out = null_mut();
    assert_eq!(
        unsafe { rlmesh_value_text(invalid, out_to(&mut out)) },
        S::InvalidArgument
    );
    unsafe {
        for v in [v, copy, bytes, dict] {
            rlmesh_value_free(v);
        }
    }
}

#[test]
fn composites_share_children_and_duplicate_dict_keys_replace_in_place() {
    let a = int(1);
    let b = int(2);
    let values = [a.cast_const(), b.cast_const(), b.cast_const()];
    let keys = [text("z"), text("a"), text("z")];
    let mut dict = null_mut();
    assert_eq!(
        unsafe { rlmesh_value_dict(keys.as_ptr(), values.as_ptr().cast(), 3, out_to(&mut dict)) },
        S::Ok
    );
    let mut len = 0;
    assert_eq!(rlmesh_value_len(lend(dict), out_to(&mut len)), S::Ok);
    assert_eq!(len, 2);
    let mut key = text("");
    assert_eq!(
        rlmesh_value_dict_key_at(lend(dict), 0, out_to(&mut key)),
        S::Ok
    );
    assert_eq!(
        unsafe { std::slice::from_raw_parts(key.data.cast::<u8>(), key.len) },
        b"z"
    );
    let mut child = null();
    assert_eq!(
        rlmesh_value_dict_value_at(lend(dict), 0, out_to(&mut child)),
        S::Ok
    );
    let mut n = 0;
    assert_eq!(rlmesh_value_as_int(lend(child), out_to(&mut n)), S::Ok);
    assert_eq!(n, 2);
    let mut tuple = null_mut();
    let mut list = null_mut();
    assert_eq!(
        unsafe { rlmesh_value_tuple(values.as_ptr().cast(), 3, out_to(&mut tuple)) },
        S::Ok
    );
    assert_eq!(
        unsafe { rlmesh_value_list(values.as_ptr().cast(), 3, out_to(&mut list)) },
        S::Ok
    );
    assert!(!rlmesh_value_equals(lend(tuple), lend(list)));
    unsafe {
        rlmesh_value_free(a);
        rlmesh_value_free(b);
    }
    assert_eq!(rlmesh_value_get(lend(tuple), 2, out_to(&mut child)), S::Ok);
    assert_eq!(rlmesh_value_as_int(lend(child), out_to(&mut n)), S::Ok);
    assert_eq!(rlmesh_value_get(lend(tuple), 3, out_to(&mut child)), S::Ok);
    assert!(child.is_null());
    assert_eq!(rlmesh_value_get(lend(dict), 0, out_to(&mut child)), S::Type);
    let retained = rlmesh_value_clone(lend(tuple));
    unsafe {
        rlmesh_value_free(tuple);
    }
    assert_eq!(
        rlmesh_value_get(lend(retained), 0, out_to(&mut child)),
        S::Ok
    );
    assert_eq!(rlmesh_value_as_int(lend(child), out_to(&mut n)), S::Ok);
    assert_eq!(n, 1);
    unsafe {
        for v in [dict, list, retained] {
            rlmesh_value_free(v);
        }
    }
}

#[test]
fn failed_composites_keep_every_input_owned_and_outputs_untouched() {
    let value = int(4);
    let values = [value.cast_const(), null()];
    let mut out = value;
    assert_eq!(
        unsafe { rlmesh_value_tuple(values.as_ptr().cast(), 2, out_to(&mut out)) },
        S::InvalidArgument
    );
    assert_eq!(out, value);
    assert_eq!(
        unsafe {
            rlmesh_value_dict(
                [text("x"), text("y")].as_ptr(),
                values.as_ptr().cast(),
                2,
                out_to(&mut out),
            )
        },
        S::InvalidArgument
    );
    assert_eq!(rlmesh_last_error_status(), S::InvalidArgument);
    let mut n = 0;
    assert_eq!(rlmesh_value_as_int(lend(value), out_to(&mut n)), S::Ok);
    assert_eq!(n, 4);
    unsafe {
        rlmesh_value_free(value);
    }
}

#[test]
fn tensor_uses_facade_validation_and_shares_only_when_requested() {
    let mut t = null_mut();
    let shape = [2, 3];
    let bytes = [0u8; 24];
    assert_eq!(
        unsafe {
            rlmesh_tensor_new(
                bytes.as_ptr().cast(),
                24,
                shape.as_ptr(),
                2,
                11,
                out_to(&mut t),
            )
        },
        S::Ok
    );
    let mut len = 0;
    assert_eq!(
        rlmesh_tensor_shape(lend(t), out_to(null_mut()), 0, out_to(&mut len)),
        S::Ok
    );
    assert_eq!(len, 2);
    let mut dims = [99; 2];
    assert_eq!(
        rlmesh_tensor_shape(lend(t), out_to(dims.as_mut_ptr()), 1, out_to(&mut len)),
        S::InvalidArgument
    );
    assert_eq!(dims, [99, 99]);
    assert_eq!(len, 2);
    assert_eq!(
        rlmesh_tensor_strides(lend(t), out_to(dims.as_mut_ptr()), 2, out_to(&mut len)),
        S::Ok
    );
    assert_eq!(dims, [12, 4]);
    let mut value = null_mut();
    assert_eq!(rlmesh_value_tensor(lend(t), out_to(&mut value)), S::Ok);
    let clone = rlmesh_tensor_clone(lend(t));
    let mut copy = null_mut();
    let mut flat = null_mut();
    assert_eq!(rlmesh_tensor_copy(lend(t), out_to(&mut copy)), S::Ok);
    assert_eq!(
        unsafe { rlmesh_tensor_reshape(lend(t), [-1i64].as_ptr(), 1, out_to(&mut flat)) },
        S::Ok
    );
    let (mut data, mut clone_data, mut copy_data) = (null(), null(), null());
    assert_eq!(
        rlmesh_tensor_buffer(lend(t), out_to(&mut data), out_to(&mut len)),
        S::Ok
    );
    assert_eq!(len, 24);
    assert_eq!(
        rlmesh_tensor_buffer(lend(clone), out_to(&mut clone_data), out_to(&mut len)),
        S::Ok
    );
    assert_eq!(
        rlmesh_tensor_buffer(lend(copy), out_to(&mut copy_data), out_to(&mut len)),
        S::Ok
    );
    assert_eq!(data, clone_data);
    assert_ne!(data, copy_data);
    assert_eq!(rlmesh_tensor_size(lend(t), out_to(&mut len)), S::Ok);
    assert_eq!(len, 6);
    assert_eq!(rlmesh_tensor_dtype(lend(t)), 11);
    assert_eq!(rlmesh_tensor_device(lend(t)), 1);
    assert!(rlmesh_tensor_is_contiguous(lend(t)));
    unsafe {
        for t in [t, clone, copy, flat] {
            rlmesh_tensor_free(t);
        }
    }
    let mut from_value = null_mut();
    assert_eq!(
        rlmesh_value_as_tensor(lend(value), out_to(&mut from_value)),
        S::Ok
    );
    unsafe {
        rlmesh_value_free(value);
    }
    assert_eq!(
        rlmesh_tensor_nbytes(lend(from_value), out_to(&mut len)),
        S::Ok
    );
    assert_eq!(len, 24);
    unsafe {
        rlmesh_tensor_free(from_value);
    }
    for dtype in [0, 1000, 999] {
        assert_eq!(
            unsafe {
                rlmesh_tensor_new(
                    bytes.as_ptr().cast(),
                    24,
                    shape.as_ptr(),
                    2,
                    dtype,
                    out_to(&mut t),
                )
            },
            S::InvalidArgument
        );
    }
    assert_eq!(
        unsafe {
            rlmesh_tensor_new(
                bytes.as_ptr().cast(),
                23,
                shape.as_ptr(),
                2,
                11,
                out_to(&mut t),
            )
        },
        S::InvalidArgument
    );
    assert_eq!(
        unsafe { rlmesh_tensor_new(null(), 0, [0usize].as_ptr(), 1, 11, out_to(&mut t)) },
        S::Ok
    );
    unsafe {
        rlmesh_tensor_free(t);
    }
}
