use super::*;
use rlmesh_spaces::spaces::{DictSpaceBuilder, DiscreteBuilder, TupleSpaceBuilder};

fn discrete_space() -> SpaceSpec {
    DiscreteBuilder::new(8).build().unwrap()
}

fn tuple_two_space() -> SpaceSpec {
    TupleSpaceBuilder::new()
        .with(DiscreteBuilder::new(8).build().unwrap())
        .with(DiscreteBuilder::new(8).build().unwrap())
        .build()
        .unwrap()
}

#[test]
fn legacy_reset_obs_only_gets_empty_info() {
    crate::gate::attach(|py| {
        let result = 7i64.into_pyobject(py).unwrap().into_any();
        let (obs, info) = normalize_reset_result(py, result, &discrete_space()).unwrap();

        assert_eq!(obs.extract::<i64>().unwrap(), 7);
        assert!(info.cast::<PyDict>().unwrap().is_empty());
    });
}

#[test]
fn modern_reset_tuple_preserves_info() {
    crate::gate::attach(|py| {
        let info = PyDict::new(py);
        info.set_item("seed", 123).unwrap();
        let result = (7i64, info).into_pyobject(py).unwrap().into_any();
        let (obs, info) = normalize_reset_result(py, result, &discrete_space()).unwrap();

        assert_eq!(obs.extract::<i64>().unwrap(), 7);
        assert_eq!(
            info.cast::<PyDict>()
                .unwrap()
                .get_item("seed")
                .unwrap()
                .unwrap()
                .extract::<i64>()
                .unwrap(),
            123
        );
    });
}

#[test]
fn modern_reset_splits_two_tuple_observation_space() {
    crate::gate::attach(|py| {
        let info = PyDict::new(py);
        info.set_item("seed", 123).unwrap();
        let result = ((7i64, 3i64), info).into_pyobject(py).unwrap().into_any();
        let (obs, info) = normalize_reset_result(py, result, &tuple_two_space()).unwrap();

        let obs_tuple = obs.cast::<PyTuple>().unwrap();
        assert_eq!(obs_tuple.len(), 2);
        assert_eq!(obs_tuple.get_item(0).unwrap().extract::<i64>().unwrap(), 7);
        assert_eq!(obs_tuple.get_item(1).unwrap().extract::<i64>().unwrap(), 3);
        assert_eq!(
            info.cast::<PyDict>()
                .unwrap()
                .get_item("seed")
                .unwrap()
                .unwrap()
                .extract::<i64>()
                .unwrap(),
            123
        );
    });
}

#[test]
fn an_observation_that_does_not_fit_its_tuple_space_keeps_its_info() {
    crate::gate::attach(|py| {
        let result = ((7i64, "x"), PyDict::new(py))
            .into_pyobject(py)
            .unwrap()
            .into_any();
        let (obs, _) = normalize_reset_result(py, result, &tuple_two_space()).unwrap();

        assert_eq!(obs.get_item(0).unwrap().extract::<i64>().unwrap(), 7);
    });
}

#[test]
fn legacy_obs_only_two_tuple_is_not_split_for_tuple_space() {
    crate::gate::attach(|py| {
        let second = PyDict::new(py);
        second.set_item("pos", 1).unwrap();
        let result = (7i64, second).into_pyobject(py).unwrap().into_any();
        let (obs, info) = normalize_reset_result(py, result, &tuple_two_space()).unwrap();

        let obs_tuple = obs.cast::<PyTuple>().unwrap();
        assert_eq!(obs_tuple.len(), 2);
        assert_eq!(obs_tuple.get_item(0).unwrap().extract::<i64>().unwrap(), 7);
        assert!(info.cast::<PyDict>().unwrap().is_empty());
    });
}

#[test]
fn legacy_single_step_done_can_map_to_truncated() {
    crate::gate::attach(|py| {
        let info = PyDict::new(py);
        info.set_item("TimeLimit.truncated", true).unwrap();
        let result = (1i64, 1.0f64, true, info)
            .into_pyobject(py)
            .unwrap()
            .into_any();
        let (obs, reward, terminated, truncated, _info) =
            normalize_single_step_result(result).unwrap();

        assert_eq!(obs.extract::<i64>().unwrap(), 1);
        assert_eq!(reward, 1.0);
        assert!(!terminated);
        assert!(truncated);
    });
}

#[test]
fn legacy_vector_step_done_maps_each_time_limit_flag() {
    crate::gate::attach(|py| {
        let info = PyDict::new(py);
        info.set_item("TimeLimit.truncated", vec![true, false])
            .unwrap();
        let result = (vec![1i64, 1], vec![1.0f64, 2.0], vec![true, true], info)
            .into_pyobject(py)
            .unwrap()
            .into_any();
        let (_obs, rewards, terminated, truncated, _info) =
            normalize_vector_step_result(result, 2).unwrap();

        assert_eq!(rewards, vec![1.0, 2.0]);
        assert_eq!(terminated, vec![false, true]);
        assert_eq!(truncated, vec![true, false]);
    });
}

fn env_with_mode<'py>(py: Python<'py>, value: Option<Bound<'py, PyAny>>) -> Bound<'py, PyAny> {
    let metadata = PyDict::new(py);
    if let Some(v) = value {
        metadata.set_item("autoreset_mode", v).unwrap();
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("metadata", metadata).unwrap();
    py.import("types")
        .unwrap()
        .getattr("SimpleNamespace")
        .unwrap()
        .call((), Some(&kwargs))
        .unwrap()
}

fn enum_like<'py>(py: Python<'py>, value: Bound<'py, PyAny>) -> Bound<'py, PyAny> {
    let kwargs = PyDict::new(py);
    kwargs.set_item("value", value).unwrap();
    py.import("types")
        .unwrap()
        .getattr("SimpleNamespace")
        .unwrap()
        .call((), Some(&kwargs))
        .unwrap()
}

fn pystr<'py>(py: Python<'py>, s: &str) -> Bound<'py, PyAny> {
    s.into_pyobject(py).unwrap().into_any()
}

#[test]
fn derive_autoreset_mode_table() {
    crate::gate::attach(|py| {
        let cases: Vec<(Bound<'_, PyAny>, Option<AutoresetMode>)> = vec![
            (
                env_with_mode(py, Some(enum_like(py, pystr(py, "NextStep")))),
                Some(AutoresetMode::NextStep),
            ),
            (
                env_with_mode(py, Some(pystr(py, "Disabled"))),
                Some(AutoresetMode::Disabled),
            ),
            (env_with_mode(py, None), Some(AutoresetMode::Disabled)),
            (
                7i64.into_pyobject(py).unwrap().into_any(),
                Some(AutoresetMode::Disabled),
            ),
            (env_with_mode(py, Some(py.None().into_bound(py))), None),
            (
                env_with_mode(py, Some(1i64.into_pyobject(py).unwrap().into_any())),
                None,
            ),
            (
                env_with_mode(
                    py,
                    Some(enum_like(py, 1i64.into_pyobject(py).unwrap().into_any())),
                ),
                None,
            ),
            (env_with_mode(py, Some(pystr(py, "Bogus"))), None),
            (
                env_with_mode(py, Some(pystr(py, "SameStep"))),
                Some(AutoresetMode::SameStep),
            ),
        ];

        for (env, expected) in cases {
            let actual = derive_autoreset_mode(&env);
            match expected {
                Some(mode) => assert_eq!(actual.unwrap(), mode),
                None => assert!(
                    actual.is_err(),
                    "expected an error, got {actual:?} for {env:?}"
                ),
            }
        }
    });
}

#[test]
fn an_observation_that_is_a_pair_and_ends_in_a_dict_is_not_split() {
    crate::gate::attach(|py| {
        let eight = || DiscreteBuilder::new(8).build().unwrap();
        let last = DictSpaceBuilder::new().insert("pos".to_owned(), eight());
        let space = TupleSpaceBuilder::new()
            .with(tuple_two_space())
            .with(last.build().unwrap())
            .build()
            .unwrap();
        let second = PyDict::new(py);
        second.set_item("pos", 1).unwrap();
        let pair = ((7i64, 3i64), second).into_pyobject(py).unwrap().into_any();

        let (obs, info) = normalize_reset_result(py, pair.clone(), &space).unwrap();
        assert!(obs.is(&pair) && info.cast::<PyDict>().unwrap().is_empty());

        let with_info = (&pair, PyDict::new(py)).into_pyobject(py).unwrap();
        let (obs, _) = normalize_reset_result(py, with_info.into_any(), &space).unwrap();
        assert!(obs.is(&pair));
    });
}
