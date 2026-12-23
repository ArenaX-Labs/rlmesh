use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use rlmesh_session::spec::apply::Tensor;
use rlmesh_session::wire::{DType, PartSpec, ParticipantId};

use super::{Refused, buffer_dtype, cast, same_kind, sample_from_py, with_array};
use crate::spaces::wrap_native_tensor;

const NUMERIC: [DType; 12] = [
    DType::Bool,
    DType::U8,
    DType::U16,
    DType::U32,
    DType::U64,
    DType::I8,
    DType::I16,
    DType::I32,
    DType::I64,
    DType::F16,
    DType::F32,
    DType::F64,
];

fn eval<'py>(py: Python<'py>, code: &str) -> Bound<'py, PyAny> {
    let code = std::ffi::CString::new(code).unwrap();
    py.eval(&code, None, None).unwrap()
}

fn numpy(py: Python<'_>) -> Bound<'_, PyModule> {
    py.import("numpy").expect(
        "numpy is a dev dependency: run under `mise run test:rust` or put the venv on PYTHONPATH",
    )
}

fn read(value: &Bound<'_, PyAny>) -> Result<Tensor, Refused> {
    with_array("arm", value, |array| {
        Ok(Tensor {
            dtype: array.dtype,
            shape: array.shape,
            data: array.data.into_owned(),
        })
    })
}

fn tensor(value: &Bound<'_, PyAny>) -> Tensor {
    read(value).unwrap_or_else(|_| panic!("{value} is an array"))
}

fn refusal(value: &Bound<'_, PyAny>) -> (String, String) {
    match read(value) {
        Err(Refused::Error(err)) => error(err, value.py()),
        Err(Refused::NotNumeric(dtype)) => ("not numeric".into(), dtype),
        Ok(_) => panic!("{value} was read"),
    }
}

fn error(err: PyErr, py: Python<'_>) -> (String, String) {
    (
        err.get_type(py).name().unwrap().to_string(),
        err.value(py).to_string(),
    )
}

fn parts() -> Vec<PartSpec> {
    let robot = ParticipantId::new("bot").unwrap();
    let map = r#"{
        "arm": {"kind": "joints", "names": ["a", "b"], "fields": ["pos", "vel"], "hz": 10},
        "grip": {"kind": "x/grip", "hz": 10, "fields": {"width": ["float32", [2]]}},
        "task": {"kind": "text"},
        "count": {"kind": "x/count", "hz": 1, "fields": {"n": ["int32", []]}}
    }"#;
    rlmesh_session::spec::normalise(&robot, rlmesh_session::wire::version::SPEC_VERSION, map)
        .unwrap()
}

fn part(path: &str) -> PartSpec {
    parts()
        .into_iter()
        .find(|p| p.path.as_str() == path)
        .unwrap()
}

#[test]
fn same_kind_follows_numpy_kind_order() {
    for from in NUMERIC {
        for to in NUMERIC {
            let rank = |d: DType| match d {
                DType::Bool => 0,
                DType::U8 | DType::U16 | DType::U32 | DType::U64 => 1,
                DType::I8 | DType::I16 | DType::I32 | DType::I64 => 2,
                _ => 3,
            };
            assert_eq!(
                same_kind(from, to),
                rank(from) <= rank(to),
                "{from} -> {to}"
            );
        }
        assert!(!same_kind(from, DType::Utf8) && !same_kind(DType::Utf8, from));
    }
    assert!(same_kind(DType::U64, DType::I8));
    assert!(same_kind(DType::F64, DType::F16));
    assert!(!same_kind(DType::I8, DType::U64));
    assert!(!same_kind(DType::F16, DType::I64));
    assert!(!same_kind(DType::U8, DType::Bool));
}

fn le<T: Copy, const N: usize>(values: &[T], bytes: fn(T) -> [u8; N]) -> Vec<u8> {
    values.iter().flat_map(|&v| bytes(v)).collect()
}

#[test]
fn integer_casts_wrap() {
    let data = le(&[200u8, 255], u8::to_le_bytes);
    assert_eq!(
        cast(&data, DType::U8, DType::I8),
        le(&[-56i8, -1], i8::to_le_bytes)
    );
    let data = le(&[70_000i64, -1], i64::to_le_bytes);
    assert_eq!(
        cast(&data, DType::I64, DType::I16),
        le(&[4464i16, -1], i16::to_le_bytes)
    );
    assert_eq!(
        cast(&data, DType::I64, DType::I32),
        le(&[70_000i32, -1], i32::to_le_bytes)
    );
    let data = le(&[-2i8, 3], i8::to_le_bytes);
    assert_eq!(
        cast(&data, DType::I8, DType::I64),
        le(&[-2i64, 3], i64::to_le_bytes)
    );
    let data = le(&[-2i16, 3], i16::to_le_bytes);
    assert_eq!(
        cast(&data, DType::I16, DType::I8),
        le(&[-2i8, 3], i8::to_le_bytes)
    );
    let data = le(&[-2i32, 300], i32::to_le_bytes);
    assert_eq!(
        cast(&data, DType::I32, DType::I16),
        le(&[-2i16, 300], i16::to_le_bytes)
    );
    let data = le(&[u64::MAX, 1 << 40], u64::to_le_bytes);
    assert_eq!(
        cast(&data, DType::U64, DType::U32),
        le(&[u32::MAX, 0], u32::to_le_bytes)
    );
    assert_eq!(
        cast(&data, DType::U64, DType::I64),
        le(&[-1i64, 1 << 40], i64::to_le_bytes)
    );
    let data = le(&[65_535u16, 7], u16::to_le_bytes);
    assert_eq!(
        cast(&data, DType::U16, DType::U64),
        le(&[65_535u64, 7], u64::to_le_bytes)
    );
    let data = le(&[u32::MAX, 7], u32::to_le_bytes);
    assert_eq!(
        cast(&data, DType::U32, DType::U16),
        le(&[u16::MAX, 7], u16::to_le_bytes)
    );
}

#[test]
fn bool_casts_to_zero_and_one() {
    let data = [0u8, 1, 2];
    assert_eq!(cast(&data, DType::Bool, DType::Bool), vec![0, 1, 1]);
    assert_eq!(cast(&data, DType::Bool, DType::U8), vec![0, 1, 1]);
    assert_eq!(
        cast(&data, DType::Bool, DType::F32),
        le(&[0f32, 1.0, 1.0], f32::to_le_bytes)
    );
    let data = le(&[0u16, 9], u16::to_le_bytes);
    assert_eq!(cast(&data, DType::U16, DType::Bool), vec![0, 1]);
}

#[test]
fn float_casts_round_to_nearest() {
    let data = le(&[0.1f64, 1e300, -2.5], f64::to_le_bytes);
    assert_eq!(
        cast(&data, DType::F64, DType::F32),
        le(&[0.1f32, f32::INFINITY, -2.5], f32::to_le_bytes)
    );
    let twice = 1.0f64 + 1.0 / 2048.0 + 1.0 / 33_554_432.0;
    assert_eq!(
        cast(&twice.to_le_bytes(), DType::F64, DType::F16),
        vec![0x01, 0x3C],
        "one rounding, not two through f32"
    );
    let data = le(&[0.5f32, 65_520.0], f32::to_le_bytes);
    assert_eq!(
        cast(&data, DType::F32, DType::F16),
        vec![0x00, 0x38, 0x00, 0x7C]
    );
    assert_eq!(
        cast(&data, DType::F32, DType::F64),
        le(&[0.5f64, 65_520.0], f64::to_le_bytes)
    );
    let half = [0x00, 0x38, 0x00, 0xBC];
    assert_eq!(
        cast(&half, DType::F16, DType::F32),
        le(&[0.5f32, -1.0], f32::to_le_bytes)
    );
    assert_eq!(
        cast(&half, DType::F16, DType::F64),
        le(&[0.5f64, -1.0], f64::to_le_bytes)
    );
    let nan = cast(&f64::NAN.to_le_bytes(), DType::F64, DType::F32);
    assert!(f32::from_le_bytes(nan.try_into().unwrap()).is_nan());
}

#[test]
fn integer_to_float_rounds_to_nearest() {
    let data = le(&[u64::MAX, 3], u64::to_le_bytes);
    assert_eq!(
        cast(&data, DType::U64, DType::F32),
        le(&[18_446_744_073_709_551_616f32, 3.0], f32::to_le_bytes)
    );
    assert_eq!(cast(&data, DType::U64, DType::F16)[2..], [0x00, 0x42]);
    let data = le(&[16_777_217i32, -7], i32::to_le_bytes);
    assert_eq!(
        cast(&data, DType::I32, DType::F32),
        le(&[16_777_216f32, -7.0], f32::to_le_bytes)
    );
    assert_eq!(
        cast(&data, DType::I32, DType::F64),
        le(&[16_777_217f64, -7.0], f64::to_le_bytes)
    );
}

#[test]
fn reads_a_native_tensor_with_its_dtype() {
    Python::attach(|py| {
        let native = rlmesh_spaces::Tensor::from_slice(
            &le(&[1i32, 2, 3, 4], i32::to_le_bytes),
            &[2, 2],
            rlmesh_spaces::DType::Int32,
        )
        .unwrap();
        let value = wrap_native_tensor(py, native).unwrap();
        let read = tensor(&value);
        assert_eq!((read.dtype, read.shape), (DType::I32, vec![2, 2]));
        assert_eq!(read.data, le(&[1i32, 2, 3, 4], i32::to_le_bytes));
    });
}

#[test]
fn reads_buffers_by_their_format() {
    Python::attach(|py| {
        let bytes = PyBytes::new(py, &[1, 2, 3]);
        let read = tensor(bytes.as_any());
        assert_eq!(
            (read.dtype, read.shape, read.data),
            (DType::U8, vec![3], vec![1, 2, 3])
        );
        let floats = eval(py, "__import__('array').array('f', [1.5, 2.5])");
        let read = tensor(&floats);
        assert_eq!((read.dtype, read.shape), (DType::F32, vec![2]));
        let strided = eval(py, "memoryview(bytes(range(6)))[::2]");
        let read = tensor(&strided);
        assert_eq!(
            (read.dtype, read.shape, read.data),
            (DType::U8, vec![3], vec![0, 2, 4])
        );
        let np = numpy(py);
        for (name, dtype) in [
            ("bool", DType::Bool),
            ("uint16", DType::U16),
            ("uint32", DType::U32),
            ("uint64", DType::U64),
            ("int8", DType::I8),
            ("int16", DType::I16),
            ("int32", DType::I32),
            ("int64", DType::I64),
            ("float16", DType::F16),
            ("float64", DType::F64),
        ] {
            let array = np.call_method1("zeros", ((2, 3), name)).unwrap();
            let read = tensor(&array);
            assert_eq!((read.dtype, read.shape), (dtype, vec![2, 3]), "{name}");
        }
        let transposed = eval(
            py,
            "__import__('numpy').arange(6, dtype='int16').reshape(2, 3).T",
        );
        let read = tensor(&transposed);
        assert_eq!(read.shape, vec![3, 2]);
        assert_eq!(read.data, le(&[0i16, 3, 1, 4, 2, 5], i16::to_le_bytes));
        let scalar = np.call_method1("float32", (2.5,)).unwrap();
        let read = tensor(&scalar);
        assert_eq!((read.dtype, read.shape), (DType::F32, vec![]));
        assert_eq!(read.data, 2.5f32.to_le_bytes());
        let zero_d = eval(py, "__import__('numpy').array(7, dtype='uint16')");
        let read = tensor(&zero_d);
        assert_eq!((read.dtype, read.shape), (DType::U16, vec![]));
    });
}

#[test]
fn refuses_buffers_of_other_than_native_numbers() {
    Python::attach(|py| {
        let np = numpy(py);
        let text = np.call_method1("array", (vec!["abc"],)).unwrap();
        assert_eq!(refusal(&text), ("not numeric".into(), "<U3".into()));
        let swapped = np.call_method1("zeros", (2, ">f4")).unwrap();
        assert_eq!(refusal(&swapped), ("not numeric".into(), ">f4".into()));
        let complex = np.call_method1("zeros", (2, "complex64")).unwrap();
        assert_eq!(
            refusal(&complex),
            ("not numeric".into(), "complex64".into())
        );
        let pointers = eval(py, "memoryview(bytes(16)).cast('P')");
        assert!(matches!(
            with_array("arm", &pointers, |_| Ok(())),
            Err(Refused::NotNumeric(format)) if format == "P"
        ));
    });
}

#[test]
fn reads_a_format_of_native_numbers_only() {
    Python::attach(|py| {
        let value = PyBytes::new(py, b"").into_any();
        for (format, size) in [(c"?", 2), (c"B", 2), (c"i", 8), (c"d", 4), (c"e", 4)] {
            assert!(
                matches!(
                    buffer_dtype(&value, format, size),
                    Err(Refused::NotNumeric(_))
                ),
                "{format:?} of {size} bytes"
            );
        }
        assert!(matches!(buffer_dtype(&value, c"d", 8), Ok(DType::F64)));
        let (native, foreign) = if cfg!(target_endian = "little") {
            (c"<d", c">d")
        } else {
            (c">d", c"<d")
        };
        assert!(matches!(buffer_dtype(&value, native, 8), Ok(DType::F64)));
        for format in [foreign, c"!d"] {
            assert!(matches!(
                buffer_dtype(&value, format, 8),
                Err(Refused::NotNumeric(_))
            ));
        }
    });
}

#[test]
fn reads_a_dlpack_exporter() {
    Python::attach(|py| {
        let exporter = eval(
            py,
            "type('Exporter', (), {'a': __import__('numpy').zeros(2, 'float32'), \
             '__dlpack__': lambda self, **kw: self.a.__dlpack__(**kw)})()",
        );
        let read = tensor(&exporter);
        assert_eq!(
            (read.dtype, read.shape, read.data),
            (DType::F32, vec![2], vec![0; 8])
        );
        let broken = eval(
            py,
            "type('Broken', (), {'__dlpack__': lambda self, **kw: 1})()",
        );
        let (kind, message) = refusal(&broken);
        assert_eq!(kind, "TypeError");
        assert_eq!(message, "arm: __dlpack__ did not return a DLPack capsule");
    });
}

#[test]
fn reads_numbers_and_rectangular_nests() {
    Python::attach(|py| {
        let read = tensor(&eval(py, "[True, False]"));
        assert_eq!(
            (read.dtype, read.shape, read.data),
            (DType::Bool, vec![2], vec![1, 0])
        );
        let read = tensor(&eval(py, "((1, True), (3, -4))"));
        assert_eq!((read.dtype, read.shape), (DType::I64, vec![2, 2]));
        assert_eq!(read.data, le(&[1i64, 1, 3, -4], i64::to_le_bytes));
        let read = tensor(&eval(py, "[[1, 2.5], [False, 4]]"));
        assert_eq!((read.dtype, read.shape), (DType::F64, vec![2, 2]));
        assert_eq!(read.data, le(&[1.0f64, 2.5, 0.0, 4.0], f64::to_le_bytes));
        let read = tensor(&eval(py, "2.5"));
        assert_eq!((read.dtype, read.shape), (DType::F64, vec![]));
        let read = tensor(&eval(py, "7"));
        assert_eq!(
            (read.dtype, read.data),
            (DType::I64, 7i64.to_le_bytes().to_vec())
        );
        let read = tensor(&eval(py, "True"));
        assert_eq!((read.dtype, read.data), (DType::Bool, vec![1]));
        let read = tensor(PyList::empty(py).as_any());
        assert_eq!((read.dtype, read.shape), (DType::F64, vec![0]));
        let read = tensor(&eval(py, "[[], []]"));
        assert_eq!(read.shape, vec![2, 0]);
        let deepest = eval(
            py,
            "__import__('functools').reduce(lambda a, _: [a], range(64), 0)",
        );
        assert_eq!(tensor(&deepest).shape, vec![1; 64]);
        let np = numpy(py);
        let mixed = PyList::new(
            py,
            [
                np.call_method1("float32", (0.5,)).unwrap(),
                np.call_method1("int16", (3,)).unwrap(),
            ],
        )
        .unwrap();
        let read = tensor(mixed.as_any());
        assert_eq!(
            (read.dtype, read.data),
            (DType::F64, le(&[0.5f64, 3.0], f64::to_le_bytes))
        );
        let flags = PyList::new(py, [np.call_method1("bool_", (true,)).unwrap()]).unwrap();
        assert_eq!(tensor(flags.as_any()).dtype, DType::Bool);
        let ints = PyList::new(py, [np.call_method1("uint8", (9,)).unwrap()]).unwrap();
        assert_eq!(tensor(ints.as_any()).dtype, DType::I64);
    });
}

#[test]
fn refuses_what_is_not_an_array() {
    Python::attach(|py| {
        for (code, kind, message) in [
            (
                "[1, [2]]",
                "ValueError",
                "arm: a ragged nested sequence is not an array",
            ),
            (
                "[[1, 2], [3]]",
                "ValueError",
                "arm: a ragged nested sequence is not an array",
            ),
            ("'abc'", "TypeError", "arm: expected an array, got str"),
            (
                "[1, None]",
                "TypeError",
                "arm: expected an array, got NoneType",
            ),
            ("{'a': 1}", "TypeError", "arm: expected an array, got dict"),
            (
                "2 ** 70",
                "ValueError",
                "arm: 1180591620717411303424 does not fit int64",
            ),
            (
                "__import__('functools').reduce(lambda a, _: [a], range(65), 0)",
                "ValueError",
                "arm: a nested sequence of more than 64 dimensions is not an array",
            ),
        ] {
            let got = refusal(&eval(py, code));
            assert_eq!(got, (kind.to_string(), message.to_string()), "{code}");
        }
    });
}

#[test]
fn a_sample_casts_each_field_to_its_dtype() {
    Python::attach(|py| {
        let arm = part("arm");
        let values = [eval(py, "[0.5, 1]"), eval(py, "(2, 3)")];
        let sample = sample_from_py("arm", &arm, &values).unwrap();
        assert_eq!(sample[0], le(&[0.5f32, 1.0], f32::to_le_bytes));
        assert_eq!(sample[1], le(&[2.0f32, 3.0], f32::to_le_bytes));
        let grip = part("grip");
        let same = PyBytes::new(py, &le(&[1.5f32, 2.5], f32::to_le_bytes));
        let typed = eval(py, "__import__('array').array('f', [1.5, 2.5])");
        assert_eq!(
            sample_from_py("grip", &grip, &[typed]).unwrap(),
            vec![same.as_bytes().to_vec()]
        );
        let task = part("task");
        let sample = sample_from_py("task", &task, &[eval(py, "'pick'")]).unwrap();
        assert_eq!(sample, vec![b"pick".to_vec()]);
    });
}

#[test]
fn a_sample_refuses_with_the_field_named() {
    Python::attach(|py| {
        let arm = part("arm");
        let refused = |path: &str, part: &PartSpec, values: &[Bound<'_, PyAny>]| {
            error(sample_from_py(path, part, values).unwrap_err(), py)
        };
        let float = eval(py, "[0.5, 1.0]");
        assert_eq!(
            refused("arm", &arm, &[float.clone(), eval(py, "[1.0, 2.0, 3.0]")]),
            (
                "ValueError".into(),
                "arm.vel: (3,) has 3 elements, the part declares [2]".into()
            )
        );
        assert_eq!(
            refused("arm", &arm, &[float.clone(), eval(py, "[[1.0, 2.0, 3.0]]")]).1,
            "arm.vel: (1, 3) has 3 elements, the part declares [2]"
        );
        assert_eq!(
            refused("arm", &arm, &[float.clone(), eval(py, "1.0")]).1,
            "arm.vel: () has 1 elements, the part declares [2]"
        );
        assert_eq!(
            refused("arm", &arm, std::slice::from_ref(&float)),
            ("ValueError".into(), "arm: 1 values for 2 fields".into())
        );
        let grip = part("grip");
        let np = numpy(py);
        let doubles = np.call_method1("zeros", (2, "float64")).unwrap();
        assert!(sample_from_py("grip", &grip, &[doubles]).is_ok());
        assert_eq!(
            refused(
                "grip",
                &grip,
                &[np.call_method1("array", (vec!["ab", "cd"],)).unwrap()]
            ),
            (
                "TypeError".into(),
                "grip.width: cannot publish <U2 as float32".into()
            )
        );
        assert_eq!(
            refused("count", &part("count"), &[eval(py, "[1.5]")]),
            (
                "TypeError".into(),
                "count.n: cannot publish float64 as int32".into()
            )
        );
        assert_eq!(
            refused("task", &part("task"), &[eval(py, "3")]),
            ("TypeError".into(), "task is text: publish a str".into())
        );
        let dict = PyDict::new(py);
        assert_eq!(
            refused("grip", &grip, &[dict.into_any()]).1,
            "grip.width: expected an array, got dict"
        );
    });
}
