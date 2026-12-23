use super::*;
use crate::{Error, ErrorClass, Metadata, Value};
use std::collections::BTreeMap;

fn action() -> Action {
    Action::new([Actuator {
        role: Some(ACTION_GRIPPER.into()),
        dim: 1,
        ..Default::default()
    }])
}
fn state(part: ConcatPart) -> State {
    State::new([part])
}
fn dict<const N: usize>(pairs: [(&str, InputNode); N]) -> InputNode {
    InputNode::Dict(BTreeMap::from(pairs.map(|(k, v)| (k.to_owned(), v))))
}
fn trusted() -> ResolveOptions {
    ResolveOptions::default().trust_entrypoints(true)
}
fn register(name: &str, f: impl Fn(&Value) -> crate::Result<Value> + Send + Sync + 'static) {
    crate::ext::register_entrypoint(name, ObsTransform::from(f)).unwrap();
}
#[test]
fn a_spec_built_in_code_round_trips_through_json_and_metadata() {
    let encoding: AcceptSet<RotationEncoding> =
        serde_json::from_str(r#"["future", "axis_angle"]"#).unwrap();
    for (row, spec) in [
        (
            "a dict of text and image",
            ModelSpec::new(
                dict([
                    ("z", Text::new(INSTRUCTION).into()),
                    ("a", Image::new(IMAGE_PRIMARY).into()),
                ]),
                action(),
            ),
        ),
        (
            "a state encoding and axis values",
            ModelSpec::new(
                state(ConcatPart {
                    dim: Some(3),
                    axis_scale: Some(vec![1.0, 2.0, 3.0]),
                    encoding: Some(StateEncoding::Native(encoding)),
                    ..ConcatPart::new(EEF_ROT)
                }),
                action(),
            ),
        ),
        (
            "a previous-action source",
            ModelSpec::new(
                state(ConcatPart {
                    source: PartSource::Action,
                    fill: 2.0,
                    ..ConcatPart::new(ACTION_GRIPPER)
                }),
                action(),
            ),
        ),
    ] {
        assert_eq!(
            ModelSpec::from_json(&spec.to_json().unwrap()).unwrap(),
            spec,
            "{row}"
        );
        assert_eq!(
            ModelSpec::from_dict(&spec.to_dict().unwrap()).unwrap(),
            spec,
            "{row}"
        );
        assert_eq!(
            ModelSpec::from_metadata(&spec.to_metadata().unwrap()).unwrap(),
            Some(spec),
            "{row}"
        );
    }
}
#[test]
fn parse_checks_run_on_a_spec_built_in_code_when_it_is_serialized() {
    let stacked = ModelSpec::new(
        Image {
            stack: 65,
            ..Image::new(IMAGE_PRIMARY)
        },
        action(),
    );
    assert_eq!(
        stacked.to_dict().unwrap_err().class(),
        ErrorClass::ValueError
    );
    let sliced = ModelSpec::new(
        state(ConcatPart {
            dim: Some(2),
            index: Some(0),
            ..ConcatPart::new(JOINT_POS)
        }),
        action(),
    );
    assert!(sliced.to_dict().is_err());
    assert_eq!(
        resolve(
            &flat_tags(),
            &box_spec(1),
            &box_spec(1),
            &sliced,
            Default::default()
        )
        .err()
        .unwrap()
        .class(),
        ErrorClass::AdapterResolutionError
    );
}
#[test]
fn tags_round_trip_and_a_role_declared_twice_fails_to_resolve() {
    let tags = EnvTags {
        observation: ObsNode::Dict(BTreeMap::from([
            ("z".to_owned(), ImageTag::new(IMAGE_SECONDARY).into()),
            ("a".to_owned(), ImageTag::new(IMAGE_PRIMARY).into()),
        ])),
        action: action(),
    };
    assert_eq!(EnvTags::from_json(&tags.to_json().unwrap()).unwrap(), tags);
    let twice = EnvTags {
        observation: ObsNode::Dict(BTreeMap::from([
            ("a".to_owned(), StateTag::new(JOINT_POS).into()),
            ("b".to_owned(), StateTag::new(JOINT_POS).into()),
        ])),
        action: action(),
    };
    let spec = ModelSpec::new(state(ConcatPart::new(JOINT_POS)), action());
    let observation = crate::spaces::Dict::new([("a", box_spec(1)), ("b", box_spec(1))]).unwrap();
    let err = resolve(
        &twice,
        observation.spec(),
        &box_spec(1),
        &spec,
        Default::default(),
    )
    .err()
    .unwrap();
    assert_eq!(err.class(), ErrorClass::AdapterResolutionError);
    assert!(err.to_string().contains("duplicate"), "{err}");
}
#[test]
fn a_spec_with_a_custom_input_is_not_published() {
    let spec = ModelSpec::new(Custom::new("parity:test:unpublished"), action());
    assert!(spec.to_dict().is_err());
}
#[test]
fn metadata_type_errors_are_resolution_errors_and_absence_is_none() {
    let mut m = Metadata::new();
    m.insert(ENV_METADATA_KEY, 4_i64);
    assert_eq!(
        EnvTags::from_metadata(&m).unwrap_err().class(),
        ErrorClass::AdapterResolutionError
    );
    assert_eq!(EnvTags::from_metadata(&Metadata::new()).unwrap(), None);
    assert_eq!(
        Error::adapter_resolution("authored").class(),
        ErrorClass::AdapterResolutionError
    );
}

fn box_spec(width: usize) -> crate::spaces::SpaceSpec {
    crate::spaces::Box::new(-100.0, 100.0, vec![width as i64], Default::default())
        .unwrap()
        .spec()
        .clone()
}
fn floats(v: &[f32]) -> Value {
    Value::Tensor(
        crate::Tensor::new(
            &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
            &[v.len()],
            crate::DType::Float32,
        )
        .unwrap(),
    )
}
fn flat_tags() -> EnvTags {
    EnvTags {
        observation: StateTag::new(GRIPPER_POS).into(),
        action: action(),
    }
}
fn rotation_tags() -> EnvTags {
    EnvTags {
        observation: StateTag {
            encoding: Some(AcceptSet::single(RotationEncoding::QuatXyzw)),
            ..StateTag::new(EEF_ROT)
        }
        .into(),
        action: action(),
    }
}
fn custom_rotation(from_base: Option<&str>, to_base: Option<&str>) -> ConcatPart {
    ConcatPart {
        encoding: Some(StateEncoding::Custom(CustomEncoding {
            base: RotationEncoding::QuatXyzw,
            name: "custom".into(),
            from_base: from_base.map(str::to_owned),
            to_base: to_base.map(str::to_owned),
        })),
        ..ConcatPart::new(EEF_ROT)
    }
}
#[test]
fn adapter_previous_action_and_clone_state_are_shared_and_reset() {
    let spec = ModelSpec::new(
        State::new([
            ConcatPart::new(GRIPPER_POS),
            ConcatPart {
                source: PartSource::Action,
                ..ConcatPart::new(ACTION_GRIPPER)
            },
        ]),
        action(),
    );
    let mut a = resolve(
        &flat_tags(),
        &box_spec(1),
        &box_spec(1),
        &spec,
        Default::default(),
    )
    .unwrap();
    assert_eq!(a.transform_obs(floats(&[2.])).unwrap(), floats(&[2., 0.]));
    a.transform_action(floats(&[7.])).unwrap();
    let mut shared = a.clone();
    assert_eq!(
        shared.transform_obs(floats(&[3.])).unwrap(),
        floats(&[3., 7.])
    );
    shared.reset().unwrap();
    assert_eq!(a.transform_obs(floats(&[4.])).unwrap(), floats(&[4., 0.]));
}
#[test]
fn custom_input_gets_full_envelope_and_preserves_authored_errors() {
    register("parity:test:envelope", |v: &Value| {
        assert!(v.as_dict()?.contains_key("<obs>"));
        Err(Error::Runtime("authored callback".into()))
    });
    let spec = ModelSpec::new(Custom::new("parity:test:envelope"), action());
    let mut a = resolve(&flat_tags(), &box_spec(1), &box_spec(1), &spec, trusted()).unwrap();
    assert_eq!(
        a.transform_obs(floats(&[1.])).unwrap_err(),
        Error::Runtime("authored callback".into())
    );
}
#[test]
fn registry_resolves_once_and_replacement_affects_only_later_adapters() {
    register("parity:test:input", |_: &Value| Ok(Value::Int(1)));
    let spec = ModelSpec::new(Custom::new("parity:test:input"), action());
    let mut a = resolve(&flat_tags(), &box_spec(1), &box_spec(1), &spec, trusted()).unwrap();
    register("parity:test:input", |_: &Value| Ok(Value::Int(2)));
    assert_eq!(a.transform_obs(floats(&[1.])).unwrap(), Value::Int(1));
    let mut b = resolve(&flat_tags(), &box_spec(1), &box_spec(1), &spec, trusted()).unwrap();
    assert_eq!(b.transform_obs(floats(&[1.])).unwrap(), Value::Int(2));
}
#[test]
fn inverse_checks_are_value_distinct_and_fail_with_resolution_class() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    let calls = Arc::new(AtomicUsize::new(0));
    let count = calls.clone();
    register("parity:test:counted", move |v: &Value| {
        count.fetch_add(1, Ordering::SeqCst);
        Ok(v.clone())
    });
    let part = custom_rotation(Some("parity:test:counted"), Some("parity:test:counted"));
    let spec = ModelSpec::new(
        InputNode::Tuple(vec![state(part.clone()).into(), state(part).into()]),
        action(),
    );
    let mut adapter = resolve(
        &rotation_tags(),
        &box_spec(4),
        &box_spec(1),
        &spec,
        Default::default(),
    )
    .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    let value = adapter.transform_obs(floats(&[0., 0., 0., 1.])).unwrap();
    assert!(matches!(value, Value::Tuple(_)));

    register("parity:test:not-inverse", |_: &Value| {
        Ok(floats(&[1., 0., 0., 0.]))
    });
    let part = custom_rotation(Some("parity:test:counted"), Some("parity:test:not-inverse"));
    let err = resolve(
        &rotation_tags(),
        &box_spec(4),
        &box_spec(1),
        &ModelSpec::new(state(part), action()),
        Default::default(),
    )
    .err()
    .unwrap();
    assert_eq!(err.class(), ErrorClass::AdapterResolutionError);
    assert!(
        err.to_string().contains("failed its inverse self-check"),
        "{err}"
    );
}
#[test]
fn an_unregistered_entrypoint_is_a_resolution_error() {
    for (row, tags, width, spec, options, text) in [
        (
            "an encoding arm",
            rotation_tags(),
            4,
            ModelSpec::new(
                state(custom_rotation(Some("parity:test:no-such-arm"), None)),
                action(),
            ),
            ResolveOptions::default(),
            "unregistered custom encoding entrypoint",
        ),
        (
            "a trusted custom input",
            flat_tags(),
            1,
            ModelSpec::new(Custom::new("parity:unregistered:input"), action()),
            trusted(),
            "unregistered custom input entrypoint",
        ),
    ] {
        let err = resolve(&tags, &box_spec(width), &box_spec(1), &spec, options)
            .err()
            .unwrap();
        assert_eq!(err.class(), ErrorClass::AdapterResolutionError, "{row}");
        assert!(err.to_string().contains(text), "{row}: {err}");
    }
}

#[test]
fn custom_values_preserve_scalar_kinds_none_and_tuples() {
    let expected = Value::Tuple(vec![Value::Int(i64::MAX), Value::Bool(true), Value::None]);
    let output = expected.clone();
    register("parity:test:scalars", move |raw: &Value| {
        assert_eq!(raw.as_dict()?.get("<obs>"), Some(&Value::Int(4)));
        Ok(output.clone())
    });
    let spec = ModelSpec::new(Custom::new("parity:test:scalars"), action());
    let mut adapter = resolve(&flat_tags(), &box_spec(1), &box_spec(1), &spec, trusted()).unwrap();
    assert_eq!(adapter.transform_obs(Value::Int(4)).unwrap(), expected);
}
#[test]
fn a_nonfinite_number_in_a_spec_built_in_code_is_refused() {
    let spec = ModelSpec::new(
        state(ConcatPart {
            scale: Some(f64::NAN),
            ..ConcatPart::new(GRIPPER_POS)
        }),
        action(),
    );
    assert!(spec.to_json().is_err());
    assert!(
        resolve(
            &flat_tags(),
            &box_spec(1),
            &box_spec(1),
            &spec,
            Default::default()
        )
        .is_err()
    );
}

#[test]
fn inverse_check_preserves_intermediate_shape_and_per_step_checks_the_arm() {
    register("parity:test:square", |v: &Value| {
        v.as_tensor()?.reshape(&[2, 2]).map(Value::Tensor)
    });
    register("parity:test:flat", |v: &Value| {
        v.as_tensor()?.reshape(&[4]).map(Value::Tensor)
    });
    let spec = ModelSpec::new(
        state(custom_rotation(
            Some("parity:test:square"),
            Some("parity:test:flat"),
        )),
        action(),
    );
    let mut adapter = resolve(
        &rotation_tags(),
        &box_spec(4),
        &box_spec(1),
        &spec,
        Default::default(),
    )
    .unwrap();
    assert_eq!(
        adapter
            .transform_obs(floats(&[0., 0., 0., 1.]))
            .unwrap_err()
            .class(),
        ErrorClass::ValueError
    );
}

#[test]
fn typed_metadata_refuses_nonfinite_numbers_instead_of_converting_them_to_null() {
    let mut data = ModelSpec::new(
        state(ConcatPart {
            dim: Some(1),
            ..ConcatPart::new(GRIPPER_POS)
        }),
        action(),
    )
    .to_dict()
    .unwrap();
    let Value::Dict(input) = data.get_mut("input").unwrap() else {
        panic!()
    };
    let Value::List(parts) = input.get_mut("components").unwrap() else {
        panic!()
    };
    let Value::Dict(part) = &mut parts[0] else {
        panic!()
    };
    part.insert("scale", f64::NAN);
    assert_eq!(
        ModelSpec::from_dict(&data).unwrap_err().class(),
        ErrorClass::ValueError
    );
}

#[test]
fn custom_encoding_numeric_tensors_do_not_pass_through_json() {
    register("parity:test:nan", |_: &Value| {
        Ok(Value::Tensor(crate::Tensor::new(
            &[f64::NAN, 0.0, 0.0, 1.0]
                .into_iter()
                .flat_map(f64::to_le_bytes)
                .collect::<Vec<_>>(),
            &[4],
            crate::DType::Float64,
        )?))
    });
    let spec = ModelSpec::new(
        State {
            dtype: "float64".into(),
            ..state(custom_rotation(Some("parity:test:nan"), None))
        },
        action(),
    );
    let mut adapter = resolve(
        &rotation_tags(),
        &box_spec(4),
        &box_spec(1),
        &spec,
        Default::default(),
    )
    .unwrap();
    let output = adapter.transform_obs(floats(&[0., 0., 0., 1.])).unwrap();
    let tensor = output.as_tensor().unwrap();
    assert!(f64::from_le_bytes(tensor.tobytes()[0..8].try_into().unwrap()).is_nan());
}

#[test]
fn a_registered_custom_input_runs_untrusted_and_an_unregistered_one_is_refused() {
    register("parity:test:own-process", |_: &Value| Ok(Value::Int(7)));
    let spec = ModelSpec::new(Custom::new("parity:test:own-process"), action());
    let mut adapter = resolve(
        &flat_tags(),
        &box_spec(1),
        &box_spec(1),
        &spec,
        ResolveOptions::default().trust_entrypoints(false),
    )
    .unwrap();
    assert_eq!(adapter.transform_obs(floats(&[1.])).unwrap(), Value::Int(7));

    let spec = ModelSpec::new(Custom::new("parity:test:not-registered"), action());
    let err = resolve(
        &flat_tags(),
        &box_spec(1),
        &box_spec(1),
        &spec,
        ResolveOptions::default().trust_entrypoints(false),
    )
    .err()
    .unwrap();
    assert_eq!(err.class(), ErrorClass::AdapterResolutionError);
    assert_eq!(
        err.to_string(),
        "custom input entrypoint requires trust_entrypoints=True"
    );
}

#[test]
fn unregister_compares_identity_and_keeps_resolved_routes_alive() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    struct Freed(Arc<AtomicUsize>);
    impl Drop for Freed {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }
    let name = "parity:unregister:routes";
    let frees = Arc::new(AtomicUsize::new(0));
    let owner = Freed(frees.clone());
    let a = ObsTransform::from(|_: &Value| Ok(Value::Int(1)));
    let b = ObsTransform::from(move |_: &Value| {
        let _keep = &owner;
        Ok(Value::Int(2))
    });
    crate::ext::register_entrypoint(name, a.clone()).unwrap();
    crate::ext::register_entrypoint(name, b.clone()).unwrap();
    assert!(!crate::ext::unregister_entrypoint(name, Some(&a)).unwrap());
    let spec = ModelSpec::new(Custom::new(name), action());
    let mut route = resolve(
        &flat_tags(),
        &box_spec(1),
        &box_spec(1),
        &spec,
        ResolveOptions::default().trust_entrypoints(true),
    )
    .unwrap();
    assert!(crate::ext::unregister_entrypoint(name, Some(&b.clone())).unwrap());
    drop(b);
    assert_eq!(frees.load(Ordering::SeqCst), 0);
    assert_eq!(route.transform_obs(floats(&[1.])).unwrap(), Value::Int(2));
    assert_eq!(
        resolve(
            &flat_tags(),
            &box_spec(1),
            &box_spec(1),
            &spec,
            ResolveOptions::default().trust_entrypoints(true)
        )
        .err()
        .unwrap()
        .class(),
        ErrorClass::AdapterResolutionError
    );
    assert!(!crate::ext::unregister_entrypoint(name, None).unwrap());
    drop(route);
    assert_eq!(frees.load(Ordering::SeqCst), 1);
    assert_eq!(
        crate::ext::unregister_entrypoint("", None)
            .unwrap_err()
            .class(),
        ErrorClass::ValueError
    );
}

#[test]
fn registry_replace_resolve_and_unregister_complete_safely_under_contention() {
    use std::sync::{Arc, Barrier};
    let name = "parity:unregister:concurrent";
    let a = ObsTransform::from(|_: &Value| Ok(Value::Int(1)));
    let b = ObsTransform::from(|_: &Value| Ok(Value::Int(2)));
    let barrier = Arc::new(Barrier::new(3));
    std::thread::scope(|scope| {
        let writer_start = barrier.clone();
        let (writer_a, writer_b) = (a.clone(), b.clone());
        scope.spawn(move || {
            writer_start.wait();
            for i in 0..200 {
                crate::ext::register_entrypoint(
                    name,
                    if i % 2 == 0 {
                        writer_a.clone()
                    } else {
                        writer_b.clone()
                    },
                )
                .unwrap();
            }
        });
        let remover_start = Arc::clone(&barrier);
        let expected = a.clone();
        scope.spawn(move || {
            remover_start.wait();
            for i in 0..200 {
                crate::ext::unregister_entrypoint(name, (i % 2 == 0).then_some(&expected)).unwrap();
            }
        });
        barrier.wait();
        let spec = ModelSpec::new(Custom::new(name), action());
        for _ in 0..200 {
            match resolve(
                &flat_tags(),
                &box_spec(1),
                &box_spec(1),
                &spec,
                ResolveOptions::default().trust_entrypoints(true),
            ) {
                Ok(mut route) => assert!(matches!(
                    route.transform_obs(floats(&[1.])).unwrap(),
                    Value::Int(1 | 2)
                )),
                Err(error) => assert_eq!(error.class(), ErrorClass::AdapterResolutionError),
            }
        }
    });
    crate::ext::unregister_entrypoint(name, None).unwrap();
}

#[test]
fn registry_drops_removed_and_replaced_transforms_outside_its_lock() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    struct Reenter(Arc<AtomicUsize>);
    impl Drop for Reenter {
        fn drop(&mut self) {
            let nested = "parity:unregister:reentrant:nested";
            crate::ext::register_entrypoint(nested, ObsTransform::from(|v: &Value| Ok(v.clone())))
                .unwrap();
            assert!(crate::ext::unregister_entrypoint(nested, None).unwrap());
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }
    let name = "parity:unregister:reentrant";
    let frees = Arc::new(AtomicUsize::new(0));
    for replace in [false, true] {
        let owner = Reenter(frees.clone());
        let transform = ObsTransform::from(move |v: &Value| {
            let _keep = &owner;
            Ok(v.clone())
        });
        crate::ext::register_entrypoint(name, transform).unwrap();
        if replace {
            crate::ext::register_entrypoint(name, ObsTransform::from(|v: &Value| Ok(v.clone())))
                .unwrap();
        } else {
            assert!(crate::ext::unregister_entrypoint(name, None).unwrap());
        }
    }
    assert_eq!(frees.load(Ordering::SeqCst), 2);
    crate::ext::unregister_entrypoint(name, None).unwrap();
}
#[test]
fn an_author_is_warned_of_an_unknown_word_and_a_reader_is_not() {
    let _lock = crate::warnings::tests::HANDLER_LOCK.lock().unwrap();
    let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = std::sync::Arc::clone(&seen);
    crate::set_warning_handler(Some(Box::new(move |warning| {
        sink.lock().unwrap().push(warning.message.clone());
        Ok(())
    })));
    let tags = EnvTags::from_json(
        r#"{"observation":{"p":{"type":"state","role":"proprio/eef_pos","frame":"base"}},"action":{"components":[]}}"#,
    )
    .unwrap();
    assert_eq!(*seen.lock().unwrap(), [""; 0]);
    let mut metadata = Metadata::new();
    stamp(&tags, &mut metadata).unwrap();
    stamp(&tags, &mut metadata).unwrap();
    assert_eq!(EnvTags::from_metadata(&metadata).unwrap(), Some(tags));
    let spec = ModelSpec::new(
        state(ConcatPart {
            encoding: Some(StateEncoding::Native(
                serde_json::from_str("\"quat\"").unwrap(),
            )),
            ..ConcatPart::new(EEF_ROT)
        }),
        action(),
    );
    crate::Model::new(
        Ok,
        crate::ModelOptions {
            spec: Some(spec.into()),
            ..Default::default()
        },
    )
    .unwrap();
    crate::set_warning_handler(None);
    assert_eq!(
        *seen.lock().unwrap(),
        [
            "unknown frame \"base\"; this build knows world, robot_base, tool",
            "unknown encoding \"quat\"; this build knows quat_xyzw, quat_wxyz, axis_angle, rot6d, \
             rot6d_rowmajor, euler_xyz, gravity_xyz",
        ]
    );
}
#[test]
fn a_run_finds_the_image_roles_of_a_later_envs_tags() {
    let tags = r#"{"later":1,"observation":{"cam":{"type":"image","role":"image/primary","lens":"wide"},
        "depth":{"type":"depth","role":"depth/primary"}},"action":{"components":[],"rate":20}}"#;
    let mut metadata = Metadata::new();
    metadata.insert(
        EnvTags::KEY,
        crate::specs::json_to_value(serde_json::from_str(tags).unwrap()),
    );
    let space: crate::spaces::Space = crate::spaces::Discrete::new(2, Default::default())
        .unwrap()
        .into();
    let contract = crate::specs::EnvContract::new(
        "Later-v0".into(),
        space.spec().clone(),
        space.spec().clone(),
        None,
        1,
        Some(metadata),
        rlmesh_spaces::AutoresetMode::Disabled,
    );
    let roles = crate::run::read::image_roles(Some(&contract)).unwrap();
    assert_eq!(roles, ["image/primary"]);
}
