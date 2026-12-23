use super::super::ValueBackend;
use super::{Place, decode_array_like_value_with_backend, encode_array_like_value_with_backend};
use crate::spaces::tensor::wrap_native_tensor;
use pyo3::Python;
use pyo3::types::PyAnyMethods;
use rlmesh_spaces::Tensor;
use rlmesh_spaces::spaces::BoxSpaceBuilder;

fn numpy(py: Python<'_>) -> pyo3::Bound<'_, pyo3::types::PyModule> {
    py.import("numpy").expect(
        "numpy is a dev dependency: run under `mise run test:rust` or put the venv on PYTHONPATH",
    )
}

fn box_spec(shape: Vec<i64>) -> rlmesh_spaces::spaces::SpaceSpec {
    use rlmesh_spaces::spaces::{SpaceKind, SpaceSpec};
    use rlmesh_spaces::{BoxBounds, BoxSpec, DType, UniformBounds};
    SpaceSpec {
        shape,
        dtype: DType::Float32,
        spec: Some(SpaceKind::Box(BoxSpec {
            bounds: Some(BoxBounds::Uniform(UniformBounds {
                low: -1.0,
                high: 1.0,
            })),
        })),
    }
}

#[test]
fn f16_pack_single_rounds_not_double_rounds() {
    crate::gate::attach(|py| {
        let dr = 1.0_f64 + 1.0 / 2048.0 + 1.0 / 33_554_432.0;
        let value = pyo3::types::PyFloat::new(py, dr);
        let mut out = Vec::new();
        super::pack_scalar_bytes(
            value.as_any(),
            rlmesh_spaces::DType::Float16,
            &Place::root(None),
            &mut out,
        )
        .unwrap();
        assert_eq!(
            out,
            vec![0x01, 0x3C],
            "f16 must single-round, got {out:02x?}"
        );
    });
}

#[test]
fn encode_without_numpy_rejects_dtype_mismatched_tensor() {
    crate::gate::attach(|py| {
        let space = BoxSpaceBuilder::scalar(-10.0, 10.0, vec![3])
            .dtype(rlmesh_spaces::DType::Int32)
            .build()
            .unwrap();

        let tensor = Tensor::from_slice(
            &1.0f32.to_le_bytes().repeat(3),
            &[3],
            rlmesh_spaces::DType::Float32,
        )
        .unwrap();
        let value = wrap_native_tensor(py, tensor).unwrap();

        let err = encode_array_like_value_with_backend(
            py,
            &value,
            &space,
            ValueBackend::Native,
            &Place::root(None),
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("does not match space dtype"),
            "unexpected error: {err}"
        );
    });
}

#[test]
fn encode_rejects_dtype_mismatched_tensor_on_numpy_backend() {
    crate::gate::attach(|py| {
        numpy(py);
        let space = BoxSpaceBuilder::scalar(-10.0, 10.0, vec![3])
            .dtype(rlmesh_spaces::DType::Int32)
            .build()
            .unwrap();
        let tensor = Tensor::from_slice(
            &1.0f32.to_le_bytes().repeat(3),
            &[3],
            rlmesh_spaces::DType::Float32,
        )
        .unwrap();
        let value = wrap_native_tensor(py, tensor).unwrap();

        let err = encode_array_like_value_with_backend(
            py,
            &value,
            &space,
            ValueBackend::Auto,
            &Place::root(None),
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("does not match space dtype"),
            "unexpected error: {err}"
        );
    });
}

#[test]
fn encode_rejects_non_integral_float_for_integer_dtype() {
    crate::gate::attach(|py| {
        let numpy = numpy(py);
        let space = BoxSpaceBuilder::scalar(-10.0, 10.0, vec![2])
            .dtype(rlmesh_spaces::DType::Int32)
            .build()
            .unwrap();

        let integral = numpy
            .getattr("asarray")
            .unwrap()
            .call1((vec![1.0f64, 2.0],))
            .unwrap();
        assert!(
            encode_array_like_value_with_backend(
                py,
                &integral,
                &space,
                ValueBackend::Auto,
                &Place::root(None)
            )
            .is_ok()
        );

        let fractional = numpy
            .getattr("asarray")
            .unwrap()
            .call1((vec![1.5f64, 2.0],))
            .unwrap();
        let err = encode_array_like_value_with_backend(
            py,
            &fractional,
            &space,
            ValueBackend::Auto,
            &Place::root(None),
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("not integral"),
            "unexpected error: {err}"
        );

        let out_of_range = numpy
            .getattr("asarray")
            .unwrap()
            .call1((vec![3e9f64, 2.0],))
            .unwrap();
        let err = encode_array_like_value_with_backend(
            py,
            &out_of_range,
            &space,
            ValueBackend::Auto,
            &Place::root(None),
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("does not fit the space's"),
            "unexpected error: {err}"
        );
    });
}

#[test]
fn encode_rejects_out_of_range_integer_array() {
    crate::gate::attach(|py| {
        let numpy = numpy(py);
        let space = BoxSpaceBuilder::scalar(0.0, 255.0, vec![2])
            .dtype(rlmesh_spaces::DType::Uint8)
            .build()
            .unwrap();

        let over = numpy
            .getattr("asarray")
            .unwrap()
            .call1((vec![300i64, 0],))
            .unwrap();
        let err = encode_array_like_value_with_backend(
            py,
            &over,
            &space,
            ValueBackend::Auto,
            &Place::root(None),
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("does not fit the space's"),
            "unexpected error: {err}"
        );

        let within = numpy
            .getattr("asarray")
            .unwrap()
            .call1((vec![255i64, 0],))
            .unwrap();
        assert!(
            encode_array_like_value_with_backend(
                py,
                &within,
                &space,
                ValueBackend::Auto,
                &Place::root(None)
            )
            .is_ok()
        );
    });
}

#[test]
fn encode_rejects_float_at_int64_max_boundary() {
    crate::gate::attach(|py| {
        let numpy = numpy(py);
        let space = BoxSpaceBuilder::scalar(-1e19, 1e19, vec![1])
            .dtype(rlmesh_spaces::DType::Int64)
            .build()
            .unwrap();

        let over = numpy
            .getattr("asarray")
            .unwrap()
            .call1((vec![9223372036854775808.0f64],))
            .unwrap();
        let err = encode_array_like_value_with_backend(
            py,
            &over,
            &space,
            ValueBackend::Auto,
            &Place::root(None),
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("does not fit the space's"),
            "unexpected error: {err}"
        );

        let within = numpy
            .getattr("asarray")
            .unwrap()
            .call1((vec![9223372036854774784.0f64],))
            .unwrap();
        assert!(
            encode_array_like_value_with_backend(
                py,
                &within,
                &space,
                ValueBackend::Auto,
                &Place::root(None)
            )
            .is_ok()
        );
    });
}

#[test]
fn encode_without_numpy_accepts_matching_tensor() {
    crate::gate::attach(|py| {
        let space = BoxSpaceBuilder::scalar(-10.0, 10.0, vec![3])
            .dtype(rlmesh_spaces::DType::Int32)
            .build()
            .unwrap();
        let tensor = Tensor::from_slice(
            &1i32.to_le_bytes().repeat(3),
            &[3],
            rlmesh_spaces::DType::Int32,
        )
        .unwrap();
        let value = wrap_native_tensor(py, tensor).unwrap();

        let bytes = encode_array_like_value_with_backend(
            py,
            &value,
            &space,
            ValueBackend::Native,
            &Place::root(None),
        )
        .unwrap();
        assert_eq!(bytes.len(), 3 * 4);
    });
}

#[test]
fn decode_with_numpy_keeps_the_shape_and_dtype_of_a_box_of_shape_unit() {
    crate::gate::attach(|py| {
        numpy(py);
        let space = box_spec(Vec::<i64>::new());
        let bytes = 0.5f32.to_le_bytes();

        let decoded =
            decode_array_like_value_with_backend(py, &bytes, &space, ValueBackend::Auto).unwrap();
        let shape: Vec<i64> = decoded.getattr("shape").unwrap().extract().unwrap();
        assert!(shape.is_empty());
        assert_eq!(decoded.getattr("dtype").unwrap().str().unwrap(), "float32");
        assert!((decoded.extract::<f64>().unwrap() - 0.5).abs() < 1e-6);
    });
}

#[test]
fn decode_with_numpy_zero_size_box_keeps_rank_one() {
    crate::gate::attach(|py| {
        numpy(py);
        let space = box_spec(vec![0]);

        let decoded =
            decode_array_like_value_with_backend(py, &[], &space, ValueBackend::Auto).unwrap();
        let shape: Vec<i64> = decoded.getattr("shape").unwrap().extract().unwrap();
        assert_eq!(shape, vec![0]);
    });
}

use super::super::{
    batched_space_values_to_py_with_backend, meta_map_to_pydict,
    py_any_to_batched_space_values_with_backend, py_any_to_meta_map,
};
use super::{py_any_to_space_value_with_backend, space_value_to_py_with_backend};
use pyo3::types::PyDictMethods;
use rlmesh_spaces::spaces::{DictSpaceBuilder, DiscreteBuilder, TextBuilder};
use rlmesh_spaces::{DType, MetaValue};

#[test]
fn missing_dict_keys_use_conformance_errors_on_encode_and_protocol_errors_on_decode() {
    use super::super::batch::{
        batched_space_values_to_py_neutral, batched_space_values_to_py_with_backend,
        py_any_to_batched_space_values_with_backend,
    };
    use rlmesh_spaces::{Conformance, SpaceValue, conform};
    use std::collections::BTreeMap;

    crate::gate::attach(|py| {
        let child = DictSpaceBuilder::new()
            .insert("choice", DiscreteBuilder::new(3).build().unwrap())
            .build()
            .unwrap();
        let nested = DictSpaceBuilder::new()
            .insert("nested", child.clone())
            .build()
            .unwrap();
        for (space, expression, encoded) in [
            (
                child,
                pyo3::ffi::c_str!("{}"),
                SpaceValue::Dict(BTreeMap::new()),
            ),
            (
                nested,
                pyo3::ffi::c_str!("{'nested': {}}"),
                SpaceValue::Dict(BTreeMap::from([(
                    "nested".into(),
                    SpaceValue::Dict(BTreeMap::new()),
                )])),
            ),
        ] {
            let Conformance::Structural(expected) = conform(&space, &encoded) else {
                panic!("missing key must be structural");
            };
            let value = py.eval(expression, None, None).unwrap();
            for backend in [ValueBackend::Native, ValueBackend::Auto] {
                let err =
                    py_any_to_space_value_with_backend(py, &value, &space, backend).unwrap_err();
                assert!(err.is_instance_of::<pyo3::exceptions::PyValueError>(py));
                assert_eq!(err.value(py).to_string(), expected.to_string());
                let err =
                    py_any_to_batched_space_values_with_backend(py, &value, &space, 2, backend)
                        .unwrap_err();
                assert!(err.is_instance_of::<pyo3::exceptions::PyValueError>(py));
                assert_eq!(err.value(py).to_string(), expected.to_string());
                let err =
                    space_value_to_py_with_backend(py, &encoded, &space, backend).unwrap_err();
                assert!(err.is_instance_of::<crate::types::ProtocolException>(py));
                assert_eq!(err.value(py).to_string(), expected.to_string());
                let err = batched_space_values_to_py_with_backend(
                    py,
                    std::slice::from_ref(&encoded),
                    &space,
                    backend,
                )
                .unwrap_err();
                assert!(err.is_instance_of::<crate::types::ProtocolException>(py));
                assert_eq!(err.value(py).to_string(), expected.to_string());
            }
            let err = super::space_value_to_py_neutral(py, &encoded, &space).unwrap_err();
            assert!(err.is_instance_of::<crate::types::ProtocolException>(py));
            assert_eq!(err.value(py).to_string(), expected.to_string());
            let err = batched_space_values_to_py_neutral(py, &[encoded], &space).unwrap_err();
            assert!(err.is_instance_of::<crate::types::ProtocolException>(py));
            assert_eq!(err.value(py).to_string(), expected.to_string());
        }
    });
}

#[test]
fn received_structural_deviations_use_root_conformance_text() {
    use super::super::batch::{
        batched_space_values_to_py_neutral, batched_space_values_to_py_with_backend,
    };
    use rlmesh_spaces::{Conformance, SpaceValue, conform};
    use std::collections::BTreeMap;

    crate::gate::attach(|py| {
        let child = DictSpaceBuilder::new()
            .insert("choice", DiscreteBuilder::new(3).build().unwrap())
            .build()
            .unwrap();
        let space = DictSpaceBuilder::new()
            .insert("nested", child)
            .build()
            .unwrap();
        for fields in [
            BTreeMap::from([
                ("choice".into(), SpaceValue::Discrete(1)),
                ("extra".into(), SpaceValue::Discrete(0)),
            ]),
            BTreeMap::from([("choice".into(), SpaceValue::Text("wrong kind".into()))]),
            BTreeMap::from([("choice".into(), SpaceValue::Discrete(3))]),
        ] {
            let value = SpaceValue::Dict(BTreeMap::from([(
                "nested".into(),
                SpaceValue::Dict(fields),
            )]));
            let Conformance::Structural(expected) = conform(&space, &value) else {
                panic!("expected structural deviation");
            };
            for backend in [ValueBackend::Native, ValueBackend::Auto] {
                for result in [
                    space_value_to_py_with_backend(py, &value, &space, backend),
                    batched_space_values_to_py_with_backend(
                        py,
                        std::slice::from_ref(&value),
                        &space,
                        backend,
                    ),
                ] {
                    let err = result.unwrap_err();
                    assert!(err.is_instance_of::<crate::types::ProtocolException>(py));
                    assert_eq!(err.value(py).to_string(), expected.to_string());
                }
            }
            for result in [
                super::space_value_to_py_neutral(py, &value, &space),
                batched_space_values_to_py_neutral(py, &[value], &space),
            ] {
                let err = result.unwrap_err();
                assert!(err.is_instance_of::<crate::types::ProtocolException>(py));
                assert_eq!(err.value(py).to_string(), expected.to_string());
            }
        }
        let space = TextBuilder::new(1).charset("a").build().unwrap();
        let value = SpaceValue::Text("bbb".into());
        assert!(matches!(conform(&space, &value), Conformance::Range(_)));
        assert!(space_value_to_py_with_backend(py, &value, &space, ValueBackend::Native).is_ok());
    });
}

#[test]
fn metadata_roundtrips_without_protobuf() {
    crate::gate::attach(|py| {
        let metadata = py
            .eval(
                pyo3::ffi::c_str!("{'seed': 7, 'nested': {'ok': True}, 'values': [1, 2, 3]}"),
                None,
                None,
            )
            .unwrap();
        let native = py_any_to_meta_map(&metadata).unwrap();
        let roundtrip = meta_map_to_pydict(py, &native).unwrap();
        assert_eq!(
            roundtrip
                .get_item("seed")
                .unwrap()
                .unwrap()
                .extract::<i64>()
                .unwrap(),
            7
        );
        let nested = roundtrip.get_item("nested").unwrap().unwrap();
        assert!(nested.get_item("ok").unwrap().extract::<bool>().unwrap());
    });
}

#[test]
fn metadata_accepts_enum_like_values() {
    crate::gate::attach(|py| {
        let locals = pyo3::types::PyDict::new(py);
        py.run(
            pyo3::ffi::c_str!(
                r#"
class AutoresetMode:
    value = "next_step"
    name = "NEXT_STEP"
"#
            ),
            None,
            Some(&locals),
        )
        .unwrap();
        let metadata = py
            .eval(
                pyo3::ffi::c_str!(r#"{"autoreset_mode": AutoresetMode()}"#),
                None,
                Some(&locals),
            )
            .unwrap();

        let native = py_any_to_meta_map(&metadata).unwrap();
        assert_eq!(
            native.get("autoreset_mode"),
            Some(&MetaValue::String("next_step".to_string()))
        );
    });
}

#[test]
fn discrete_rejects_non_integer_float() {
    crate::gate::attach(|py| {
        let space = DiscreteBuilder::new(3).build().unwrap();
        let value = py.eval(pyo3::ffi::c_str!("1.9"), None, None).unwrap();

        let err = py_any_to_space_value_with_backend(py, &value, &space, ValueBackend::Native)
            .unwrap_err();
        assert!(
            err.to_string().contains("must be an integer"),
            "unexpected error: {err}"
        );
    });
}

#[test]
fn discrete_accepts_a_rank_zero_native_tensor() {
    crate::gate::attach(|py| {
        let space = DiscreteBuilder::new(3).build().unwrap();
        let tensor = Tensor::from_slice(&2i64.to_le_bytes(), &[], DType::Int64).unwrap();
        let value = wrap_native_tensor(py, tensor).unwrap();

        let encoded =
            py_any_to_space_value_with_backend(py, &value, &space, ValueBackend::Native).unwrap();
        assert_eq!(encoded, rlmesh_spaces::SpaceValue::Discrete(2));
    });
}

#[test]
fn discrete_accepts_integer_valued_float() {
    crate::gate::attach(|py| {
        let space = DiscreteBuilder::new(3).build().unwrap();
        let value = py.eval(pyo3::ffi::c_str!("1.0"), None, None).unwrap();

        let encoded =
            py_any_to_space_value_with_backend(py, &value, &space, ValueBackend::Native).unwrap();
        assert_eq!(encoded, rlmesh_spaces::SpaceValue::Discrete(1));
    });
}

#[test]
fn dict_space_roundtrips_without_protobuf() {
    crate::gate::attach(|py| {
        let space = DictSpaceBuilder::new()
            .insert("choice", DiscreteBuilder::new(3).build().unwrap())
            .build()
            .unwrap();
        let value = py
            .eval(pyo3::ffi::c_str!("{'choice': 2}"), None, None)
            .unwrap();

        let native =
            py_any_to_space_value_with_backend(py, &value, &space, ValueBackend::Native).unwrap();
        let roundtrip =
            space_value_to_py_with_backend(py, &native, &space, ValueBackend::Native).unwrap();

        assert_eq!(
            roundtrip
                .get_item("choice")
                .unwrap()
                .extract::<i64>()
                .unwrap(),
            2
        );
    });
}

#[test]
fn nested_space_validation_reports_full_path() {
    crate::gate::attach(|py| {
        let space = DictSpaceBuilder::new()
            .insert(
                "instruction",
                TextBuilder::new(16).charset("abc").build().unwrap(),
            )
            .build()
            .unwrap();
        let value = py
            .eval(pyo3::ffi::c_str!("{'instruction': 'a b'}"), None, None)
            .unwrap();

        let encoded =
            py_any_to_space_value_with_backend(py, &value, &space, ValueBackend::Native).unwrap();
        let rlmesh_spaces::Conformance::Range(err) = rlmesh_spaces::conform(&space, &encoded)
        else {
            panic!("expected a range deviation for the charset mismatch");
        };

        assert!(err.to_string().contains("$.instruction"));
        assert!(err.to_string().contains("character ' ' not in charset"));
    });
}

#[test]
fn batched_dict_space_roundtrips_without_protobuf() {
    crate::gate::attach(|py| {
        let space = DictSpaceBuilder::new()
            .insert("choice", DiscreteBuilder::new(3).build().unwrap())
            .build()
            .unwrap();
        let value = py
            .eval(pyo3::ffi::c_str!("{'choice': [0, 2]}"), None, None)
            .unwrap();

        let native = py_any_to_batched_space_values_with_backend(
            py,
            &value,
            &space,
            2,
            ValueBackend::Native,
        )
        .unwrap();
        let roundtrip =
            batched_space_values_to_py_with_backend(py, &native, &space, ValueBackend::Native)
                .unwrap();

        let choices = roundtrip.get_item("choice").unwrap();
        assert_eq!(choices.get_item(0).unwrap().extract::<i64>().unwrap(), 0);
        assert_eq!(choices.get_item(1).unwrap().extract::<i64>().unwrap(), 2);
    });
}
