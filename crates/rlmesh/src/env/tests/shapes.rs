use super::serving::{floats, three_floats};
use super::*;
use crate::adapters::{Action, Actuator, EnvTags, IMAGE_PRIMARY, ImageLayout, ImageTag, tag};
use crate::spaces::{Box, BoxOptions};
use crate::{DType, Tensor};

struct Camera {
    declared: [usize; 3],
    sent: [usize; 3],
}

impl Camera {
    fn frame(&self) -> Value {
        let bytes: Vec<u8> = (0..18).collect();
        Value::Tensor(Tensor::new(&bytes, &self.sent, DType::Uint8).unwrap())
    }
}

impl Env for Camera {
    fn observation_space(&self) -> Space {
        let shape = self.declared.map(|dim| dim as i64);
        let dtype = DType::Uint8;
        let options = BoxOptions { dtype };
        Box::new(0, 255, shape, options).unwrap().into()
    }
    fn action_space(&self) -> Space {
        Box::new(-1, 1, [1], BoxOptions::default()).unwrap().into()
    }
    fn reset(&mut self, _: Option<i64>, _: Option<&InfoDict>) -> Result<(Value, InfoDict)> {
        Ok((self.frame(), InfoDict::new()))
    }
    fn step(&mut self, _: Option<Value>) -> Result<(Value, f64, bool, bool, InfoDict)> {
        Ok((self.frame(), 0.0, true, false, InfoDict::new()))
    }
}

fn tagged(
    declared: [usize; 3],
    layout: ImageLayout,
    sent: [usize; 3],
) -> std::result::Result<crate::adapters::Tagged<Camera>, crate::adapters::TagError<Camera>> {
    let tags = EnvTags {
        observation: ImageTag {
            layout,
            ..ImageTag::new(IMAGE_PRIMARY)
        }
        .into(),
        action: Action::new([Actuator {
            role: Some("x/action".into()),
            dim: 1,
            ..Default::default()
        }]),
    };
    tag(Camera { declared, sent }, &tags, Default::default())
}

fn warnings() -> Arc<std::sync::Mutex<Vec<String>>> {
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = Arc::clone(&seen);
    crate::set_warning_handler(Some(std::boxed::Box::new(move |warning| {
        sink.lock().unwrap().push(warning.message.clone());
        Ok(())
    })));
    seen
}

#[test]
fn a_tagged_image_in_the_other_layout_reaches_the_client_in_its_spaces_and_is_told_once() {
    let _lock = crate::warnings::tests::HANDLER_LOCK.lock().unwrap();
    let seen = warnings();
    let hwc: Vec<u8> = (0..6).flat_map(|p| [p, p + 6, p + 12]).collect();
    let chw: Vec<u8> = (0..3)
        .flat_map(|c| (0..6).map(move |p| p * 3 + c))
        .collect();
    for (declared, layout, sent, expected, told) in [
        ([2, 3, 3], ImageLayout::Hwc, [3, 2, 3], &hwc, 1),
        ([3, 2, 3], ImageLayout::Chw, [2, 3, 3], &chw, 1),
        (
            [2, 3, 3],
            ImageLayout::Hwc,
            [2, 3, 3],
            &(0..18).collect(),
            0,
        ),
    ] {
        seen.lock().unwrap().clear();
        let env = tagged(declared, layout, sent).unwrap();
        let server = EnvServer::new(env, quick()).unwrap();
        server.start().unwrap();
        let mut remote = dial(server.address()).unwrap();
        let (first, _) = remote.reset(None, None).unwrap();
        let (second, ..) = remote.step(Value::List(vec![Value::Float(0.0)])).unwrap();
        for image in [first, second] {
            let Value::Tensor(image) = image else {
                panic!("not a tensor")
            };
            assert_eq!(&image.tobytes(), expected);
            assert_eq!(image.shape(), declared);
        }
        drop(remote);
        server.shutdown().unwrap();
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), told, "{seen:?}");
        assert!(
            seen.iter()
                .all(|text| text.contains("the image $ arrives as"))
        );
    }
    crate::set_warning_handler(None);
}

#[test]
fn a_value_of_another_shape_is_refused_by_the_env_and_by_the_client() {
    let env = tagged([2, 3, 3], ImageLayout::Hwc, [3, 3, 2]).unwrap();
    let server = EnvServer::new(env, quick()).unwrap();
    server.start().unwrap();
    let mut remote = dial(server.address()).unwrap();
    let err = remote.reset(None, None).unwrap_err().to_string();
    assert!(
        err.contains("$: the value's shape is (3, 3, 2), and the space's is (2, 3, 3)"),
        "{err}"
    );
    let action = Tensor::new(&[0; 8], &[2], DType::Float32).unwrap();
    let err = remote.step(Value::Tensor(action)).unwrap_err().to_string();
    assert!(
        err.contains("$: the value's shape is (2,), and the space's is (1,)"),
        "{err}"
    );
    drop(remote);
    server.shutdown().unwrap();
}

#[test]
fn a_tag_that_contradicts_its_space_is_refused_when_the_env_is_tagged() {
    let err = tagged([8, 6, 3], ImageLayout::Chw, [8, 6, 3])
        .err()
        .unwrap();
    let text = err.to_string();
    assert!(text.contains("the space looks like \"hwc\""), "{text}");
}

fn pair(extra: Option<&str>) -> Value {
    let mut fields = Metadata::new();
    for key in ["a", "b"].into_iter().chain(extra) {
        fields.insert(key, Value::Int(0));
    }
    Value::Dict(fields)
}

struct Spare;

impl Env for Spare {
    fn observation_space(&self) -> Space {
        let choice = || Discrete::new(2, DiscreteOptions::default()).unwrap();
        crate::spaces::Dict::new([("a", choice()), ("b", choice())])
            .unwrap()
            .into()
    }
    fn action_space(&self) -> Space {
        self.observation_space()
    }
    fn reset(&mut self, _: Option<i64>, _: Option<&InfoDict>) -> Result<(Value, InfoDict)> {
        Ok((pair(Some("late")), InfoDict::new()))
    }
    fn step(&mut self, action: Option<Value>) -> Result<(Value, f64, bool, bool, InfoDict)> {
        assert_eq!(action, Some(pair(None)));
        Ok((pair(Some("early")), 0.0, false, true, InfoDict::new()))
    }
}

#[test]
fn an_undeclared_key_is_dropped_and_named_once_from_an_env_and_from_a_model() {
    let _lock = crate::warnings::tests::HANDLER_LOCK.lock().unwrap();
    let seen = warnings();
    let model = crate::Model::new(
        |observation: Value| {
            assert_eq!(observation, pair(None));
            Ok(pair(Some("grip")))
        },
        crate::ModelOptions::default(),
    )
    .unwrap();
    let options = crate::RunOptions {
        episodes: Some(3),
        ..Default::default()
    };
    model.run(&mut Spare, options).unwrap();
    crate::set_warning_handler(None);
    let seen: Vec<String> = seen.lock().unwrap().clone();
    let ends = |end: &str| seen.iter().filter(|text| text.ends_with(end)).count();
    for (end, times) in [
        ("$.late is not in the observation space, and is dropped", 1),
        ("$.early is not in the observation space, and is dropped", 1),
        (
            "the model: $.grip is not in the action space, and is dropped",
            1,
        ),
        ("is dropped", 3),
    ] {
        assert_eq!(ends(end), times, "{end}: {seen:?}");
    }
}

struct SameStep(Vec<i64>);

impl VectorEnv for SameStep {
    fn num_envs(&self) -> u64 {
        2
    }
    fn single_observation_space(&self) -> Space {
        three_floats()
    }
    fn single_action_space(&self) -> Space {
        Discrete::new(2, DiscreteOptions::default()).unwrap().into()
    }
    fn metadata(&self) -> Option<Metadata> {
        Some(Metadata::from_iter([("autoreset_mode", "SameStep")]))
    }
    fn reset(&mut self, _: Option<VectorSeed>, _: Option<&InfoDict>) -> Result<(Value, InfoDict)> {
        Ok((floats(&[2, 3]), InfoDict::new()))
    }
    fn step(&mut self, _: Value) -> Result<(Value, Vec<f64>, Vec<bool>, Vec<bool>, InfoDict)> {
        let finals = Value::List(vec![floats(&self.0), Value::None]);
        let info = InfoDict::from_iter([("final_obs", finals)]);
        let (ended, cut) = (vec![true, false], vec![false; 2]);
        Ok((floats(&[2, 3]), vec![0.0; 2], ended, cut, info))
    }
}

#[test]
fn the_final_obs_of_a_lane_reset_in_the_same_step_has_its_spaces_shape_or_is_refused() {
    for (sent, fits) in [(vec![1, 3], true), (vec![2], false)] {
        let server = EnvServer::vector(SameStep(sent), quick()).unwrap();
        server.start().unwrap();
        let mut remote =
            RemoteVectorEnv::new(RemoteEnvOptions::default().address(server.address())).unwrap();
        remote.reset(None, None).unwrap();
        let stepped = remote.step(Value::List(vec![Value::Int(0), Value::Int(0)]));
        if fits {
            let (.., info) = stepped.unwrap();
            let finals = Value::List(vec![floats(&[3]), Value::None]);
            assert_eq!(info.get("final_obs"), Some(&finals));
        } else {
            let err = stepped.unwrap_err().to_string();
            assert!(err.contains("$: the value's shape is (2,)"), "{err}");
        }
        drop(remote);
        server.shutdown().unwrap();
    }
}
