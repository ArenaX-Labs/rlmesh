use crate::spaces::composite::*;
use crate::spaces::fundamental::*;
use crate::spaces::spec_view::extract_space_spec;
use crate::spaces::utils::*;
use pyo3::prelude::*;
use pyo3::types::PyAny;
use rlmesh_spaces::spaces::*;

pub fn parse_space<'py>(space: &Bound<'py, PyAny>) -> PyResult<SpaceSpec> {
    if let Some(spec) = extract_space_spec(space)? {
        return Ok(spec);
    }

    let spaces = import_gym(space.py())?.getattr("spaces")?;

    if is_gym_instance(space, &spaces, "Box")? {
        parse_box(space)
    } else if is_gym_instance(space, &spaces, "Discrete")? {
        parse_discrete(space)
    } else if is_gym_instance(space, &spaces, "MultiBinary")? {
        parse_multibinary(space)
    } else if is_gym_instance(space, &spaces, "MultiDiscrete")? {
        parse_multidiscrete(space)
    } else if is_gym_instance(space, &spaces, "Text")? {
        parse_text(space)
    } else if is_gym_instance(space, &spaces, "Dict")? {
        parse_dict(space)
    } else if is_gym_instance(space, &spaces, "Tuple")? {
        parse_tuple(space)
    } else {
        let type_name = space.get_type().name()?.to_string();
        Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "Unsupported space type: {type_name}"
        )))
    }
}

fn is_gym_instance(
    space: &Bound<'_, PyAny>,
    spaces: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<bool> {
    match spaces.getattr(name) {
        Ok(class) => space.is_instance(&class),
        Err(_) => Ok(false),
    }
}

pub fn make_space<'py>(py: Python<'py>, space: &SpaceSpec) -> PyResult<Bound<'py, PyAny>> {
    let spaces = import_gym(py)?.getattr("spaces")?;
    match space
        .spec
        .as_ref()
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("spec missing"))?
    {
        SpaceKind::Box(_) => make_box(py, &spaces, space),
        SpaceKind::Discrete(_) => make_discrete(py, &spaces, space),
        SpaceKind::MultiBinary(_) => make_multibinary(py, &spaces, space),
        SpaceKind::MultiDiscrete(_) => make_multidiscrete(py, &spaces, space),
        SpaceKind::Text(_) => make_text(py, &spaces, space),

        SpaceKind::Dict(_) => make_dict(py, &spaces, space),
        SpaceKind::Tuple(_) => make_tuple(py, &spaces, space),
    }
}

#[cfg(test)]
mod tests {
    use super::{make_space, parse_space};
    use crate::spaces::register_classes;
    use crate::spaces::utils::import_gym;
    use pyo3::Bound;
    use pyo3::Python;
    use pyo3::types::{PyAny, PyAnyMethods, PyDict, PyDictMethods, PyModule};
    use rlmesh_spaces::spaces::{SpaceKind, TextBuilder};

    fn discrete_space<'py>(py: Python<'py>, n: i64) -> Bound<'py, PyAny> {
        import_gym(py)
            .unwrap()
            .getattr("spaces")
            .unwrap()
            .getattr("Discrete")
            .unwrap()
            .call1((n,))
            .unwrap()
    }

    #[test]
    fn parse_space_accepts_spec_carrying_objects() {
        crate::gate::attach(|py| {
            let module = PyModule::new(py, "_rlmesh_space_test").unwrap();
            register_classes(&module).unwrap();
            let spec_of = |n: i64| {
                module
                    .getattr("space_spec_from_gym_space")
                    .unwrap()
                    .call1((discrete_space(py, n),))
                    .unwrap()
            };
            let namespace_with_spec = {
                let kwargs = PyDict::new(py);
                kwargs.set_item("spec", spec_of(4)).unwrap();
                py.import("types")
                    .unwrap()
                    .getattr("SimpleNamespace")
                    .unwrap()
                    .call((), Some(&kwargs))
                    .unwrap()
            };
            for (case, object) in [
                ("native SpaceSpec", spec_of(3)),
                ("object exposing .spec", namespace_with_spec),
                (
                    "native space wrapper",
                    spec_of(5).call_method0("to_space").unwrap(),
                ),
            ] {
                let parsed = parse_space(&object).unwrap();
                assert!(
                    matches!(parsed.spec, Some(SpaceKind::Discrete(_))),
                    "{case}"
                );
            }
        });
    }

    #[test]
    fn parse_space_still_accepts_gym_spaces() {
        crate::gate::attach(|py| {
            let discrete = discrete_space(py, 6);

            let parsed = parse_space(&discrete).unwrap();
            assert!(matches!(parsed.spec, Some(SpaceKind::Discrete(_))));
        });
    }

    #[test]
    fn parse_space_accepts_gym_space_subclasses() {
        crate::gate::attach(|py| {
            let spaces = import_gym(py).unwrap().getattr("spaces").unwrap();
            let globals = PyDict::new(py);
            globals.set_item("spaces", &spaces).unwrap();
            py.run(
                pyo3::ffi::c_str!("class MyBox(spaces.Box):\n    pass\n"),
                Some(&globals),
                None,
            )
            .unwrap();
            let my_box = py
                .eval(
                    pyo3::ffi::c_str!("MyBox(low=-1.0, high=1.0, shape=(2,))"),
                    Some(&globals),
                    None,
                )
                .unwrap();

            let parsed = parse_space(&my_box).unwrap();
            assert!(matches!(parsed.spec, Some(SpaceKind::Box(_))));
        });
    }

    #[test]
    fn parse_space_treats_default_gym_text_charset_as_unrestricted() {
        crate::gate::attach(|py| {
            let spaces = import_gym(py).unwrap().getattr("spaces").unwrap();
            let text = spaces.getattr("Text").unwrap().call1((32,)).unwrap();

            assert!(
                !text
                    .call_method1("contains", ("pick up the object!",))
                    .unwrap()
                    .extract::<bool>()
                    .unwrap()
            );

            let parsed = parse_space(&text).unwrap();
            let Some(SpaceKind::Text(spec)) = parsed.spec else {
                panic!("expected Text space");
            };

            assert_eq!(spec.max_length, 32);
            assert_eq!(spec.charset, "");
        });
    }

    #[test]
    fn parse_space_preserves_gym_text_charset() {
        crate::gate::attach(|py| {
            let spaces = import_gym(py).unwrap().getattr("spaces").unwrap();
            let kwargs = PyDict::new(py);
            kwargs.set_item("charset", "ab ").unwrap();
            let text = spaces
                .getattr("Text")
                .unwrap()
                .call((12,), Some(&kwargs))
                .unwrap();

            let parsed = parse_space(&text).unwrap();
            let Some(SpaceKind::Text(spec)) = parsed.spec else {
                panic!("expected Text space");
            };

            assert_eq!(spec.max_length, 12);
            assert_eq!(spec.charset, " ab");
        });
    }

    #[test]
    fn make_space_unrestricted_text_uses_printable_gym_charset() {
        crate::gate::attach(|py| {
            let spec = TextBuilder::new(32).build().unwrap();
            let text = make_space(py, &spec).unwrap();

            assert!(
                text.call_method1("contains", ("pick up the object!",))
                    .unwrap()
                    .extract::<bool>()
                    .unwrap()
            );
        });
    }
}
