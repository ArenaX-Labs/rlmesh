use super::{make_box, parse_box};
use crate::spaces::utils::import_gym;
use pyo3::types::{PyAnyMethods, PyDict, PyDictMethods};
use rlmesh_spaces::spaces::{SpaceKind, SpaceSpec};
use rlmesh_spaces::{BoxBounds, BoxSpec, DType};

fn gym_box<'py>(
    py: pyo3::Python<'py>,
    expr: &std::ffi::CStr,
) -> pyo3::Bound<'py, pyo3::types::PyAny> {
    let spaces = import_gym(py).unwrap().getattr("spaces").unwrap();
    let np = py.import("numpy").unwrap();
    let globals = PyDict::new(py);
    globals.set_item("spaces", spaces).unwrap();
    globals.set_item("np", np).unwrap();
    py.eval(expr, Some(&globals), None).unwrap()
}

fn floats(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

#[test]
fn parse_box_preserves_rank2_elementwise_bounds() {
    crate::gate::attach(|py| {
        let space = gym_box(
            py,
            pyo3::ffi::c_str!(
                "spaces.Box(low=np.array([[0.,0.],[5.,5.]]), high=np.array([[1.,1.],[10.,10.]]))"
            ),
        );

        let parsed = parse_box(&space).unwrap();
        let Some(SpaceKind::Box(spec)) = parsed.spec else {
            panic!("expected Box space");
        };
        let Some(BoxBounds::Elementwise { low, high }) = spec.bounds else {
            panic!("expected per-element bounds, got {:?}", spec.bounds);
        };
        assert_eq!(*low, floats(&[0.0, 0.0, 5.0, 5.0]));
        assert_eq!(*high, floats(&[1.0, 1.0, 10.0, 10.0]));
    });
}

#[test]
fn make_box_keeps_unbounded_float32_bounds_at_float32() {
    crate::gate::attach(|py| {
        let spaces = import_gym(py).unwrap();
        let spaces = spaces.getattr("spaces").unwrap();
        let spec = SpaceSpec {
            shape: vec![3],
            dtype: DType::Float32,
            spec: Some(SpaceKind::Box(BoxSpec {
                bounds: Some(BoxBounds::Unbounded),
            })),
        };

        let box_space = make_box(py, &spaces, &spec).unwrap();
        let low_dtype = box_space
            .getattr("low")
            .unwrap()
            .getattr("dtype")
            .unwrap()
            .getattr("name")
            .unwrap()
            .extract::<String>()
            .unwrap();
        let high_dtype = box_space
            .getattr("high")
            .unwrap()
            .getattr("dtype")
            .unwrap()
            .getattr("name")
            .unwrap()
            .extract::<String>()
            .unwrap();

        assert_eq!(low_dtype, "float32");
        assert_eq!(high_dtype, "float32");
    });
}

#[test]
fn parse_box_int64_high_roundtrips_max_exactly() {
    crate::gate::attach(|py| {
        let space = gym_box(
            py,
            pyo3::ffi::c_str!(
                "spaces.Box(low=np.int64(0), high=np.int64(9223372036854775807), shape=(2,), dtype=np.int64)"
            ),
        );
        let parsed = parse_box(&space).unwrap();
        assert_eq!(parsed.dtype, DType::Int64);
        let Some(SpaceKind::Box(spec)) = parsed.spec else {
            panic!("expected Box space");
        };
        let Some(BoxBounds::Uniform { low, high }) = spec.bounds else {
            panic!("expected uniform bounds, got {:?}", spec.bounds);
        };
        assert_eq!(low, 0i64.to_le_bytes());
        assert_eq!(high, i64::MAX.to_le_bytes());
    });
}

#[test]
fn parse_box_int64_elementwise_roundtrips_exactly() {
    crate::gate::attach(|py| {
        let space = gym_box(
            py,
            pyo3::ffi::c_str!(
                "spaces.Box(low=np.array([0, 100], dtype=np.int64), \
                 high=np.array([10, 9223372036854775807], dtype=np.int64), dtype=np.int64)"
            ),
        );
        let parsed = parse_box(&space).unwrap();
        let Some(SpaceKind::Box(spec)) = parsed.spec else {
            panic!("expected Box space");
        };
        let Some(BoxBounds::Elementwise { high, .. }) = spec.bounds else {
            panic!("expected elementwise bounds, got {:?}", spec.bounds);
        };
        let expected_high: Vec<u8> = [10i64, i64::MAX]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(high, expected_high);
    });
}

#[test]
fn parse_box_shape_2_1_is_elementwise_not_misclassified() {
    crate::gate::attach(|py| {
        let space = gym_box(
            py,
            pyo3::ffi::c_str!("spaces.Box(low=np.array([[0.],[1.]]), high=np.array([[1.],[2.]]))"),
        );
        let parsed = parse_box(&space).unwrap();
        let Some(SpaceKind::Box(spec)) = &parsed.spec else {
            panic!("expected Box space");
        };
        let Some(BoxBounds::Elementwise { low, high }) = &spec.bounds else {
            panic!("expected elementwise bounds, got {:?}", spec.bounds);
        };
        assert_eq!(*low, floats(&[0.0, 1.0]));
        assert_eq!(*high, floats(&[1.0, 2.0]));

        let spaces = import_gym(py).unwrap().getattr("spaces").unwrap();
        make_box(py, &spaces, &parsed).unwrap();
    });
}

#[test]
fn parse_box_per_axis_input_broadcasts_like_gymnasium() {
    crate::gate::attach(|py| {
        let space = gym_box(
            py,
            pyo3::ffi::c_str!(
                "spaces.Box(low=0.0, high=np.array([[1.,2.,3.],[4.,5.,6.]]), shape=(2,3))"
            ),
        );
        let parsed = parse_box(&space).unwrap();
        let Some(SpaceKind::Box(spec)) = parsed.spec else {
            panic!("expected Box space");
        };
        let Some(BoxBounds::Elementwise { low, high }) = spec.bounds else {
            panic!("expected elementwise bounds, got {:?}", spec.bounds);
        };
        assert_eq!(*low, floats(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]));
        assert_eq!(*high, floats(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
    });
}

#[test]
fn make_box_keeps_int64_bounds() {
    crate::gate::attach(|py| {
        let spaces = import_gym(py).unwrap().getattr("spaces").unwrap();
        let spec = SpaceSpec {
            shape: vec![2],
            dtype: DType::Int64,
            spec: Some(SpaceKind::Box(BoxSpec {
                bounds: Some(BoxBounds::Uniform {
                    low: 0i64.to_le_bytes().to_vec(),
                    high: i64::MAX.to_le_bytes().to_vec(),
                }),
            })),
        };
        let box_space = make_box(py, &spaces, &spec).unwrap();
        let high_max = box_space
            .getattr("high")
            .unwrap()
            .call_method0("max")
            .unwrap()
            .call_method0("item")
            .unwrap()
            .extract::<i64>()
            .unwrap();
        assert_eq!(high_max, i64::MAX);
    });
}
