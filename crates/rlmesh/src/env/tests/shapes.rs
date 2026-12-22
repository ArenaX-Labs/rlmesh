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

#[test]
fn a_tagged_image_in_the_other_layout_reaches_the_client_in_its_spaces_and_is_told_once() {
    let _lock = crate::warnings::tests::HANDLER_LOCK.lock().unwrap();
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = Arc::clone(&seen);
    crate::set_warning_handler(Some(std::boxed::Box::new(move |warning| {
        sink.lock().unwrap().push(warning.message.clone());
        Ok(())
    })));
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
