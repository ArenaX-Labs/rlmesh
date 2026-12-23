use super::*;

struct AdapterSteps {
    step: i64,
}
impl Env for AdapterSteps {
    fn observation_space(&self) -> Space {
        crate::spaces::Box::new(-10.0, 10.0, vec![1], Default::default())
            .unwrap()
            .into()
    }
    fn action_space(&self) -> Space {
        crate::spaces::Box::new(-10.0, 10.0, vec![1], Default::default())
            .unwrap()
            .into()
    }
    fn reset(
        &mut self,
        _seed: Option<i64>,
        _options: Option<&InfoDict>,
    ) -> Result<(Value, InfoDict)> {
        self.step = 0;
        Ok((Value::List(vec![Value::Float(2.)]), InfoDict::new()))
    }
    fn step(&mut self, _action: Option<Value>) -> Result<(Value, f64, bool, bool, InfoDict)> {
        self.step += 1;
        Ok((
            Value::List(vec![Value::Float(3.)]),
            1.,
            true,
            false,
            InfoDict::new(),
        ))
    }
    fn render_mode(&self) -> Option<String> {
        Some("rgb_array".into())
    }
    fn render(&mut self) -> Result<Option<Value>> {
        Ok(Some(Value::Int(self.step)))
    }
}
fn adapter_action() -> crate::adapters::Action {
    use crate::adapters::*;
    Action::new([Actuator {
        role: Some(ACTION_GRIPPER.into()),
        dim: 1,
        ..Default::default()
    }])
}
fn adapter_steps() -> crate::adapters::Tagged<AdapterSteps> {
    use crate::adapters::*;
    tag(
        AdapterSteps { step: 0 },
        &EnvTags {
            observation: StateTag::new(GRIPPER_POS).into(),
            action: adapter_action(),
        },
        Default::default(),
    )
    .unwrap()
}
struct TextPolicy;
impl crate::Policy for TextPolicy {
    fn predict(&mut self, observation: Value) -> Result<Value> {
        let input = observation.as_dict()?;
        assert_eq!(
            input.get("instruction"),
            Some(&Value::List(vec![Value::Text("override".into())]))
        );
        assert!(input.contains_key("state"));
        Ok(Value::List(vec![Value::Float(0.)]))
    }
}
fn text_model() -> Model {
    use crate::adapters::*;
    Model::new(
        TextPolicy,
        ModelOptions {
            spec: Some(
                ModelSpec::new(
                    InputNode::Dict(std::collections::BTreeMap::from([
                        (
                            "state".to_owned(),
                            State::new([ConcatPart::new(GRIPPER_POS)]).into(),
                        ),
                        (
                            "missing_camera".to_owned(),
                            Image {
                                optional: true,
                                height: Some(1),
                                width: Some(1),
                                channels: Some(3),
                                ..Image::new(IMAGE_PRIMARY)
                            }
                            .into(),
                        ),
                        (
                            "instruction".to_owned(),
                            Text {
                                container: TextContainer::List,
                                fill: Some("fallback".into()),
                                ..Text::new(INSTRUCTION)
                            }
                            .into(),
                        ),
                    ])),
                    adapter_action(),
                )
                .into(),
            ),
            ..Default::default()
        },
    )
    .unwrap()
}
struct Paced {
    seen: Arc<Mutex<Vec<u32>>>,
    loaded: Option<u32>,
}
impl crate::Policy for Paced {
    const CORNERS: crate::Corners = crate::Corners::PREDICT.union(crate::Corners::PREDICT_CHUNK);
    fn execution_horizon(&self) -> Option<u32> {
        self.loaded
    }
    fn predict(&mut self, _observation: Value) -> Result<Value> {
        self.seen.lock().unwrap().push(1);
        Ok(Value::List(vec![Value::Float(0.)]))
    }
    fn predict_chunk(&mut self, _observation: Value, execution_horizon: u32) -> Result<Value> {
        self.seen.lock().unwrap().push(execution_horizon);
        Ok(Value::List(vec![
            Value::List(vec![Value::Float(0.)]);
            execution_horizon as usize
        ]))
    }
}
fn paced(loaded: Option<u32>, timing: Option<u32>) -> (Model, Arc<Mutex<Vec<u32>>>) {
    use crate::adapters::*;
    let seen = Arc::default();
    let spec = ModelSpec {
        timing: Timing {
            execution: timing,
            ..Default::default()
        },
        ..ModelSpec::new(State::new([ConcatPart::new(GRIPPER_POS)]), adapter_action())
    };
    let model = Model::new(
        Paced {
            seen: Arc::clone(&seen),
            loaded,
        },
        ModelOptions {
            spec: Some(spec.into()),
            ..Default::default()
        },
    )
    .unwrap();
    (model, seen)
}

struct Served {
    remote: crate::RemoteModel,
    stop: tokio_util::sync::CancellationToken,
    served: tokio::task::JoinHandle<std::result::Result<(), crate::lockstep::GymError>>,
}

impl Served {
    fn new(model: &Model) -> Served {
        use crate::lockstep::{ModelBinding, ModelService};
        let runtime = drive::runtime();
        let binding = runtime.block_on(ModelBinding::bind(":0/paced")).unwrap();
        let address = binding.address();
        let handler = crate::model::bridge::engine_handler(Arc::clone(model.shared()));
        let describe = crate::describe_json(model, Default::default()).unwrap();
        let service = Arc::new(ModelService::new(handler, describe));
        let stop = tokio_util::sync::CancellationToken::new();
        let served = runtime.spawn(binding.serve(service, Duration::from_secs(5), stop.clone()));
        let remote =
            crate::RemoteModel::new(crate::RemoteModelOptions::default().address(address)).unwrap();
        Served {
            remote,
            stop,
            served,
        }
    }

    fn stop(self) {
        self.stop.cancel();
        drive::runtime().block_on(self.served).unwrap().unwrap();
    }
}

#[test]
fn a_run_naming_no_horizon_executes_at_the_loaded_one_then_the_spec_timing_then_one() {
    for (loaded, timing, explicit, expected) in [
        (Some(3), Some(2), None, 3),
        (None, Some(2), None, 2),
        (None, None, None, 1),
        (Some(3), Some(2), Some(1), 1),
    ] {
        for remote in [false, true] {
            let (model, seen) = paced(loaded, timing);
            let served = remote.then(|| Served::new(&model));
            let target = || match &served {
                Some(served) => ModelTarget::from(&served.remote),
                None => ModelTarget::from(&model),
            };
            let mut env = adapter_steps();
            crate::run(
                target(),
                &mut env,
                RunOptions {
                    clock: explicit.map(|every| Clock::stepped().replan_every(every).into()),
                    ..Default::default()
                },
            )
            .unwrap();
            let mut binding = crate::bind(
                target(),
                &mut env,
                BindOptions {
                    replan_every: explicit,
                    ..Default::default()
                },
            )
            .unwrap();
            binding.reset(None, None).unwrap();
            binding.step(None).unwrap();
            drop(binding);
            assert_eq!(
                *seen.lock().unwrap(),
                vec![expected; 2],
                "{loaded:?} {timing:?} {explicit:?} remote={remote}"
            );
            if let Some(served) = served {
                served.stop();
            }
        }
    }
    let (model, _) = paced(Some(3), None);
    let envelope = crate::describe_json(&model, Default::default()).unwrap();
    assert!(envelope.contains(r#""execution_horizon":3"#), "{envelope}");
}

#[test]
fn the_horizon_is_the_explicit_then_loaded_then_timing_one_within_the_native_chunk() {
    type Row = (
        &'static str,
        [Option<i128>; 3],
        Option<u32>,
        std::result::Result<u32, &'static str>,
    );
    let rows: [Row; 10] = [
        ("explicit wins", [Some(1), Some(4), Some(2)], Some(3), Ok(1)),
        (
            "explicit over the chunk",
            [Some(4), None, None],
            Some(3),
            Err("replan_every=4 exceeds the model's declared native_chunk=3"),
        ),
        (
            "timing over the chunk",
            [None, None, Some(4)],
            Some(3),
            Err("timing.execution=4 exceeds the model's declared native_chunk=3"),
        ),
        (
            "loaded over the chunk",
            [None, Some(4), Some(2)],
            Some(3),
            Err("execution_horizon=4 exceeds the model's declared native_chunk=3"),
        ),
        ("timing", [None, None, Some(2)], Some(3), Ok(2)),
        ("nothing named", [None, None, None], None, Ok(1)),
        (
            "negative",
            [None, Some(-1), None],
            None,
            Err("execution_horizon must be >= 1, got -1"),
        ),
        (
            "zero",
            [None, Some(0), None],
            None,
            Err("execution_horizon must be >= 1, got 0"),
        ),
        (
            "above the cap",
            [None, Some(1025), None],
            None,
            Err("execution_horizon must be <= 1024, got 1025"),
        ),
        (
            "past u64",
            [None, Some(1 << 64), None],
            None,
            Err("execution_horizon must be <= 1024, got 18446744073709551616"),
        ),
    ];
    for (row, [explicit, loaded, timing], native_chunk, expected) in rows {
        let got = resolve_execution_horizon(explicit, loaded, timing, native_chunk);
        match (got, expected) {
            (Ok(horizon), Ok(want)) => assert_eq!(horizon, want, "{row}"),
            (Err(error), Err(text)) => {
                assert_eq!(error.class(), ErrorClass::ValueError, "{row}");
                assert!(error.to_string().starts_with(text), "{row}: {error}");
            }
            (got, _) => panic!("{row}: {got:?}"),
        }
    }
}

struct Camera(u8);

impl Env for Camera {
    fn observation_space(&self) -> Space {
        let options = crate::spaces::BoxOptions {
            dtype: crate::DType::Uint8,
        };
        crate::spaces::Box::new(0.0, 255.0, vec![2, 2, 3], options)
            .unwrap()
            .into()
    }
    fn action_space(&self) -> Space {
        crate::spaces::Box::new(-1.0, 1.0, vec![2], Default::default())
            .unwrap()
            .into()
    }
    fn reset(&mut self, _: Option<i64>, _: Option<&InfoDict>) -> Result<(Value, InfoDict)> {
        self.0 = 0;
        Ok((self.frame(), InfoDict::new()))
    }
    fn step(&mut self, _: Option<Value>) -> Result<(Value, f64, bool, bool, InfoDict)> {
        self.0 += 1;
        Ok((self.frame(), 1.0, self.0 >= 7, false, InfoDict::new()))
    }
}

impl Camera {
    fn frame(&self) -> Value {
        Value::Tensor(crate::Tensor::new(&[self.0; 12], &[2, 2, 3], crate::DType::Uint8).unwrap())
    }
}

struct Stacked(Arc<Mutex<Vec<Vec<u8>>>>);

impl crate::Policy for Stacked {
    const CORNERS: crate::Corners = crate::Corners::PREDICT.union(crate::Corners::PREDICT_CHUNK);
    const NATIVE_CHUNK: Option<u32> = Some(3);
    fn predict_chunk(&mut self, observation: Value, _horizon: u32) -> Result<Value> {
        let Value::Tensor(frames) = observation else {
            return Err(Error::invalid_argument("not a stacked tensor"));
        };
        let firsts = frames.tobytes().chunks(12).map(|frame| frame[0]).collect();
        self.0.lock().unwrap().push(firsts);
        Ok(Value::List(vec![Value::List(vec![Value::Float(0.); 2]); 3]))
    }
}

#[test]
fn a_binding_delivers_the_stacked_history_a_native_run_delivers() {
    use crate::adapters::*;
    let out = Action::new([Actuator {
        role: Some("x/action".into()),
        dim: 2,
        ..Default::default()
    }]);
    let tags = EnvTags {
        observation: ImageTag::new(IMAGE_PRIMARY).into(),
        action: out.clone(),
    };
    let windows = |bind: bool| {
        let windows: Arc<Mutex<Vec<Vec<u8>>>> = Arc::default();
        let spec = ModelSpec::new(
            Image {
                stack: 3,
                ..Image::new(IMAGE_PRIMARY)
            },
            out.clone(),
        );
        let model = Model::new(
            Stacked(Arc::clone(&windows)),
            ModelOptions {
                spec: Some(spec.into()),
                ..Default::default()
            },
        )
        .unwrap();
        let mut env = tag(Camera(0), &tags, Default::default()).unwrap();
        if bind {
            let options = BindOptions {
                replan_every: Some(3),
                ..Default::default()
            };
            let mut binding = model.bind(&mut env, options).unwrap();
            binding.reset(None, None).unwrap();
            while !binding.done() {
                binding.step(None).unwrap();
            }
        } else {
            let options = RunOptions {
                clock: Clock::stepped().replan_every(3).into(),
                ..Default::default()
            };
            model.run(&mut env, options).unwrap();
        }
        windows.lock().unwrap().clone()
    };
    let native = windows(false);
    assert_eq!(native, [[0, 0, 0], [1, 2, 3], [4, 5, 6]]);
    assert_eq!(windows(true), native);
}

#[test]
fn a_spec_timing_outside_one_to_1024_is_refused() {
    use crate::adapters::*;
    let spec = ModelSpec::new(State::new([ConcatPart::new(GRIPPER_POS)]), adapter_action());
    let timed = |execution: u32| ModelSpec {
        timing: Timing {
            execution: Some(execution),
            ..Default::default()
        },
        ..spec.clone()
    };
    for bad in [0, 1025] {
        let error = timed(bad).to_json().unwrap_err();
        assert_eq!(error.class(), ErrorClass::ValueError);
    }
    let timed = timed(8);
    let back = ModelSpec::from_json(&timed.to_json().unwrap()).unwrap();
    assert_eq!(back.timing, timed.timing);
    assert_eq!(back.to_json().unwrap(), timed.to_json().unwrap());
}

#[derive(Default)]
struct ReadHooks {
    context: Option<Arc<dyn RunContext>>,
    reads: usize,
}
impl RunHooks for ReadHooks {
    fn on_run_start(&mut self, context: Arc<dyn RunContext>) -> Result<()> {
        self.context = Some(context);
        Ok(())
    }
    fn on_step(&mut self, event: &StepEvent) -> Result<crate::Flow> {
        let value = event.read(crate::adapters::GRIPPER_POS)?;
        assert!(matches!(value, Value::Tensor(_)));
        let context = self.context.as_ref().unwrap();
        let mut sources = context.frame_sources()?;
        assert_eq!(sources.render_label.as_deref(), Some("render"));
        assert!(sources.render.as_mut().is_some());
        assert_eq!(sources.render.as_mut().unwrap().call()?, Value::Int(1));
        self.reads += 1;
        Ok(crate::Flow::Continue)
    }
    fn on_run_end(&mut self, _result: &RunResult) -> Result<()> {
        let mut sources = self.context.as_ref().unwrap().frame_sources()?;
        assert!(sources.render.as_mut().is_some());
        assert_eq!(sources.render.as_mut().unwrap().call()?, Value::Int(1));
        Ok(())
    }
}

#[test]
fn native_adapter_instruction_and_kept_context_read() {
    let model = text_model();
    let mut env = adapter_steps();
    let mut hooks = ReadHooks::default();
    let result = model
        .run(
            &mut env,
            RunOptions {
                instruction: Some("override".into()),
                hooks: Some(&mut hooks),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(hooks.reads, 1);
    assert!(!result.advisories.is_empty());
    let context = hooks.context.unwrap();
    assert!(context.contract().unwrap().is_some());
    assert!(context.frame_sources().unwrap().render.is_none());
    assert!(
        context
            .read(
                &Value::List(vec![Value::Float(5.)]),
                &crate::adapters::GRIPPER_POS.into()
            )
            .is_ok()
    );
}
