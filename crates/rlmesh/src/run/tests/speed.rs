use std::collections::BTreeMap;
use std::sync::atomic::AtomicU64;

use super::*;
use crate::binding::routes::{Route, merge_results, run_routes};
use crate::lockstep::{ModelBinding, ModelService};
use crate::serve_options::BatchOptions;

const ROUTES: usize = 4;
const EPISODES: u64 = 3;

type Actions = Arc<Mutex<BTreeMap<i64, Vec<u64>>>>;

struct Walk {
    position: f64,
    steps: i64,
    limit: i64,
    seed: i64,
    actions: Actions,
}

impl Env for Walk {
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
    fn reset(&mut self, seed: Option<i64>, _: Option<&InfoDict>) -> Result<(Value, InfoDict)> {
        self.seed = seed.expect("a seeded run");
        self.position = self.seed.rem_euclid(13) as f64 * 0.1;
        self.steps = 0;
        self.limit = 3 + self.seed.rem_euclid(4);
        self.actions.lock().unwrap().insert(self.seed, Vec::new());
        Ok((
            Value::List(vec![Value::Float(self.position)]),
            InfoDict::new(),
        ))
    }
    fn step(&mut self, action: Option<Value>) -> Result<(Value, f64, bool, bool, InfoDict)> {
        let action = number(&action.expect("an action"));
        self.actions
            .lock()
            .unwrap()
            .entry(self.seed)
            .or_default()
            .push(action.to_bits());
        self.position += action - 0.25 * self.position;
        self.steps += 1;
        Ok((
            Value::List(vec![Value::Float(self.position)]),
            -(self.position - 1.0).abs(),
            self.steps >= self.limit,
            false,
            InfoDict::new(),
        ))
    }
}

fn number(value: &Value) -> f64 {
    match value {
        Value::Float(x) => *x,
        Value::Int(x) => *x as f64,
        Value::List(items) => items.first().map_or(0.0, number),
        Value::Dict(map) => map.values().next().map_or(0.0, number),
        Value::Tensor(tensor) => match tensor.dtype() {
            crate::DType::Float64 => f64::from_le_bytes(tensor.tobytes()[..8].try_into().unwrap()),
            crate::DType::Float32 => f64::from(f32::from_le_bytes(
                tensor.tobytes()[..4].try_into().unwrap(),
            )),
            other => panic!("not a float tensor: {other:?}"),
        },
        other => panic!("not a number: {other:?}"),
    }
}

fn jitter(calls: &AtomicU64) {
    let call = calls.fetch_add(1, Ordering::Relaxed);
    std::thread::sleep(Duration::from_micros(
        call.wrapping_mul(2_654_435_761) % 3_000,
    ));
}

#[derive(Clone, Default)]
struct Knobs {
    preprocess: bool,
    delay: bool,
    calls: Arc<AtomicU64>,
    widest: Arc<AtomicUsize>,
    preprocessed: Arc<AtomicUsize>,
}

struct Marked(Knobs);

impl crate::Preprocess for Marked {
    fn preprocess(&self, observation: Value) -> Result<Value> {
        if self.0.delay {
            jitter(&self.0.calls);
        }
        self.0.preprocessed.fetch_add(1, Ordering::Relaxed);
        Ok(Value::List(vec![
            Value::Text("preprocessed".into()),
            observation,
        ]))
    }
}

struct Steer(Knobs);

impl Steer {
    fn act(&self, observation: Value) -> Value {
        let observation = if self.0.preprocess {
            match observation {
                Value::List(mut items)
                    if items.first() == Some(&Value::Text("preprocessed".into())) =>
                {
                    items.pop().unwrap()
                }
                other => panic!("the forward received unpreprocessed input: {other:?}"),
            }
        } else {
            observation
        };
        Value::List(vec![Value::Float(0.5 * (1.0 - number(&observation)))])
    }
}

impl crate::Policy for Steer {
    const CORNERS: crate::Corners = crate::Corners::PREDICT.union(crate::Corners::PREDICT_BATCH);

    fn predict(&mut self, observation: Value) -> Result<Value> {
        Ok(self.act(observation))
    }

    fn predict_batch(&mut self, observations: Vec<Value>) -> Result<Vec<Value>> {
        if self.0.delay {
            jitter(&self.0.calls);
        }
        self.0
            .widest
            .fetch_max(observations.len(), Ordering::Relaxed);
        Ok(observations.into_iter().map(|o| self.act(o)).collect())
    }

    fn preprocessor(&self) -> Option<Arc<dyn crate::Preprocess>> {
        self.0
            .preprocess
            .then(|| Arc::new(Marked(self.0.clone())) as _)
    }
}

fn steer(knobs: &Knobs) -> Model {
    use crate::adapters::*;
    let action = Action::new([Actuator {
        role: Some(ACTION_GRIPPER.into()),
        dim: 1,
        ..Default::default()
    }]);
    Model::new(
        Steer(knobs.clone()),
        ModelOptions {
            spec: Some(ModelSpec::new(State::new([ConcatPart::new(GRIPPER_POS)]), action).into()),
            ..Default::default()
        },
    )
    .unwrap()
}

fn walk(actions: &Actions) -> crate::adapters::Tagged<Walk> {
    use crate::adapters::*;
    tag(
        Walk {
            position: 0.0,
            steps: 0,
            limit: 0,
            seed: 0,
            actions: Arc::clone(actions),
        },
        &EnvTags {
            observation: StateTag::new(GRIPPER_POS).into(),
            action: Action::new([Actuator {
                role: Some(ACTION_GRIPPER.into()),
                dim: 1,
                ..Default::default()
            }]),
        },
        Default::default(),
    )
    .unwrap()
}

type Episode = (Option<i64>, Option<i64>, i64, u64, bool);

struct Outcome {
    telemetry: std::collections::BTreeSet<(String, String)>,
    episodes: Vec<Episode>,
    actions: BTreeMap<i64, Vec<u64>>,
    widest: usize,
    preprocessed: usize,
}

/// Runs four routes against one model: in this process, or served with predicts coalesced
/// into batches of up to `served` routes.
fn evaluate(served: Option<usize>, knobs: Knobs) -> Outcome {
    let actions = Actions::default();
    let servers: Vec<EnvServer> = (0..ROUTES)
        .map(|_| {
            let server = EnvServer::new(walk(&actions), quick()).unwrap();
            server.start().unwrap();
            server
        })
        .collect();
    let routes: Vec<Route<'_>> = servers
        .iter()
        .enumerate()
        .map(|(route, server)| Route {
            base_seed: Some(11),
            ..Route::new(
                server,
                RunOptions {
                    episodes: Some(EPISODES),
                    trial_index_base: EPISODES * route as u64,
                    ..Default::default()
                },
            )
        })
        .collect();
    let model = steer(&knobs);
    let results = match served {
        None => routes
            .into_iter()
            .flat_map(|route| run_routes(&model, vec![route]).unwrap())
            .collect(),
        Some(max_batch_size) => {
            let runtime = drive::runtime();
            let binding = runtime.block_on(ModelBinding::bind(":0/steer")).unwrap();
            let address = binding.address();
            let handler = crate::model::bridge::engine_handler(Arc::clone(model.shared()));
            let service = ModelService::new(handler, String::new())
                .batching(BatchOptions {
                    max_batch_size,
                    ..BatchOptions::default()
                })
                .unwrap();
            let stop = tokio_util::sync::CancellationToken::new();
            let serving = runtime.spawn(binding.serve(
                Arc::new(service),
                Duration::from_secs(5),
                stop.clone(),
            ));
            let remote =
                crate::RemoteModel::new(crate::RemoteModelOptions::default().address(address))
                    .unwrap();
            let results = run_routes(&remote, routes).unwrap();
            stop.cancel();
            runtime.block_on(serving).unwrap().unwrap();
            results
        }
    };
    let telemetry = results
        .iter()
        .flat_map(|r| &r.as_ref().unwrap().telemetry)
        .map(|row| (row.op.clone(), row.metric.clone()))
        .collect();
    let merged = merge_results(results.iter().map(|r| r.as_ref().unwrap()));
    let mut episodes: Vec<Episode> = merged
        .episodes
        .iter()
        .map(|e| (e.trial, e.seed, e.steps, e.reward.to_bits(), e.terminated))
        .collect();
    episodes.sort();
    let actions = actions.lock().unwrap().clone();
    Outcome {
        telemetry,
        episodes,
        actions,
        widest: knobs.widest.load(Ordering::Relaxed),
        preprocessed: knobs.preprocessed.load(Ordering::Relaxed),
    }
}

#[test]
fn a_stepped_runs_results_do_not_depend_on_batching_the_preprocess_stage_or_delays() {
    let reference = evaluate(None, Knobs::default());
    assert_eq!(reference.episodes.len(), ROUTES * EPISODES as usize);
    assert_eq!(reference.actions.len(), ROUTES * EPISODES as usize);
    assert_eq!(reference.widest, 1);

    let variants = [
        ("local, preprocess", None, true, false),
        ("local, preprocess, delays", None, true, true),
        ("served, batch 1", Some(1), false, false),
        ("served, full batch", Some(ROUTES), false, false),
        ("served, full batch, preprocess", Some(ROUTES), true, false),
        ("served, batch 1, preprocess, delays", Some(1), true, true),
        ("served, full batch, delays", Some(ROUTES), false, true),
        (
            "served, full batch, preprocess, delays",
            Some(ROUTES),
            true,
            true,
        ),
    ];
    let mut widest_full_batch = 0;
    for (name, served, preprocess, delay) in variants {
        let outcome = evaluate(
            served,
            Knobs {
                preprocess,
                delay,
                ..Knobs::default()
            },
        );
        assert_eq!(outcome.episodes, reference.episodes, "{name}: episodes");
        assert_eq!(outcome.actions, reference.actions, "{name}: actions");
        assert_eq!(
            preprocess,
            outcome.preprocessed > 0,
            "{name}: preprocess ran"
        );
        let has = |op: &str, metric: &str| {
            outcome
                .telemetry
                .contains(&(op.to_string(), metric.to_string()))
        };
        for metric in ["predict.forward", "predict.lock_wait", "predict.rows"] {
            assert!(has("model.predict", metric), "{name}: {metric}");
        }
        assert_eq!(
            has("model.predict", "predict.preprocess"),
            preprocess,
            "{name}"
        );
        for op in ["model.predict", "env.step", "env.reset"] {
            for metric in ["request.bytes", "response.bytes"] {
                assert!(has(op, metric), "{name}: {op} {metric}");
            }
        }
        match served {
            Some(1) | None => assert_eq!(outcome.widest, 1, "{name}: rows per forward"),
            Some(_) => widest_full_batch = widest_full_batch.max(outcome.widest),
        }
    }
    assert!(
        widest_full_batch > 1,
        "no served variant fused routes into one forward"
    );
}

/// One action per lane from a batched `Box` action: the first value of row `lane`.
fn lane_number(actions: &Value, lane: usize) -> f64 {
    match actions {
        Value::Tensor(tensor) => {
            let bytes = tensor.tobytes();
            match tensor.dtype() {
                crate::DType::Float32 => f64::from(f32::from_le_bytes(
                    bytes[lane * 4..lane * 4 + 4].try_into().unwrap(),
                )),
                crate::DType::Float64 => {
                    f64::from_le_bytes(bytes[lane * 8..lane * 8 + 8].try_into().unwrap())
                }
                other => panic!("not a float tensor: {other:?}"),
            }
        }
        Value::List(rows) => number(&rows[lane]),
        other => panic!("not a batch: {other:?}"),
    }
}

const LANES: usize = 3;

/// `LANES` walks in one vector env that resets each lane itself (NEXT_STEP), each episode's
/// start and length a function of the lane and how many episodes it ran.
struct Walks {
    position: Vec<f64>,
    steps: Vec<i64>,
    limit: Vec<i64>,
    episodes: Vec<i64>,
    rolling: Vec<bool>,
    actions: Actions,
    delay: Option<Arc<AtomicU64>>,
    route: i64,
}

impl Walks {
    fn new(actions: &Actions, delay: Option<Arc<AtomicU64>>, route: usize) -> Self {
        Self {
            position: vec![0.0; LANES],
            steps: vec![0; LANES],
            limit: vec![0; LANES],
            episodes: vec![0; LANES],
            rolling: vec![false; LANES],
            actions: Arc::clone(actions),
            delay,
            route: route as i64,
        }
    }

    fn start(&mut self, lane: usize) {
        let key = self.key_of(lane, self.episodes[lane]);
        self.episodes[lane] += 1;
        self.position[lane] = key.rem_euclid(13) as f64 * 0.1;
        self.steps[lane] = 0;
        self.limit[lane] = 3 + (key * 7 + self.route).rem_euclid(5);
        self.rolling[lane] = false;
        self.actions.lock().unwrap().insert(key, Vec::new());
    }

    fn key_of(&self, lane: usize, episode: i64) -> i64 {
        100_000 * self.route + 1000 * lane as i64 + episode
    }

    fn key(&self, lane: usize) -> i64 {
        self.key_of(lane, self.episodes[lane] - 1)
    }

    fn observations(&self) -> Value {
        Value::List(
            self.position
                .iter()
                .map(|p| Value::List(vec![Value::Float(*p)]))
                .collect(),
        )
    }
}

impl crate::VectorEnv for Walks {
    fn num_envs(&self) -> u64 {
        LANES as u64
    }
    fn single_observation_space(&self) -> Space {
        crate::spaces::Box::new(-10.0, 10.0, vec![1], Default::default())
            .unwrap()
            .into()
    }
    fn single_action_space(&self) -> Space {
        crate::spaces::Box::new(-10.0, 10.0, vec![1], Default::default())
            .unwrap()
            .into()
    }
    fn reset(
        &mut self,
        _seed: Option<crate::VectorSeed>,
        _: Option<&InfoDict>,
    ) -> Result<(Value, InfoDict)> {
        for lane in 0..LANES {
            self.start(lane);
        }
        Ok((self.observations(), InfoDict::new()))
    }
    #[allow(clippy::type_complexity)]
    fn step(
        &mut self,
        actions: Value,
    ) -> Result<(Value, Vec<f64>, Vec<bool>, Vec<bool>, InfoDict)> {
        if let Some(calls) = &self.delay {
            jitter(calls);
        }
        let (mut rewards, mut terminated) = (vec![0.0; LANES], vec![false; LANES]);
        for lane in 0..LANES {
            if self.rolling[lane] {
                self.start(lane);
                continue;
            }
            let action = lane_number(&actions, lane);
            let key = self.key(lane);
            self.actions
                .lock()
                .unwrap()
                .entry(key)
                .or_default()
                .push(action.to_bits());
            self.position[lane] += action - 0.25 * self.position[lane];
            self.steps[lane] += 1;
            rewards[lane] = -(self.position[lane] - 1.0).abs();
            terminated[lane] = self.steps[lane] >= self.limit[lane];
            self.rolling[lane] = terminated[lane];
        }
        Ok((
            self.observations(),
            rewards,
            terminated,
            vec![false; LANES],
            InfoDict::new(),
        ))
    }
    fn metadata(&self) -> Option<crate::Metadata> {
        let mut metadata = crate::Metadata::new();
        metadata.insert("autoreset_mode", "NextStep");
        Some(metadata)
    }
}

/// [`Steer`] with a chunked predict: frame `k` of a chunk steers a little less than the one
/// before, so which frames run and when shows in the actions.
struct SteerChunks(Knobs);

impl SteerChunks {
    fn chunk(&self, observation: Value, horizon: u32) -> Value {
        let first = number(&Steer(self.0.clone()).act(observation));
        Value::List(
            (0..horizon)
                .map(|k| Value::List(vec![Value::Float(first * (1.0 - 0.05 * f64::from(k)))]))
                .collect(),
        )
    }
}

impl crate::Policy for SteerChunks {
    const CORNERS: crate::Corners = crate::Corners::PREDICT
        .union(crate::Corners::PREDICT_BATCH)
        .union(crate::Corners::PREDICT_CHUNK)
        .union(crate::Corners::PREDICT_CHUNK_BATCH);

    fn predict(&mut self, observation: Value) -> Result<Value> {
        Ok(Steer(self.0.clone()).act(observation))
    }

    fn predict_batch(&mut self, observations: Vec<Value>) -> Result<Vec<Value>> {
        Steer(self.0.clone()).predict_batch(observations)
    }

    fn predict_chunk(&mut self, observation: Value, horizon: u32) -> Result<Value> {
        Ok(self.chunk(observation, horizon))
    }

    fn predict_chunk_batch(
        &mut self,
        observations: Vec<Value>,
        horizon: u32,
    ) -> Result<Vec<Value>> {
        if self.0.delay {
            jitter(&self.0.calls);
        }
        self.0
            .widest
            .fetch_max(observations.len(), Ordering::Relaxed);
        Ok(observations
            .into_iter()
            .map(|o| self.chunk(o, horizon))
            .collect())
    }

    fn preprocessor(&self) -> Option<Arc<dyn crate::Preprocess>> {
        self.0
            .preprocess
            .then(|| Arc::new(Marked(self.0.clone())) as _)
    }
}

/// A walk that sleeps a little on some steps, as a busy env does.
struct Slow(crate::adapters::Tagged<Walk>, Arc<AtomicU64>);

impl Env for Slow {
    fn observation_space(&self) -> Space {
        self.0.observation_space()
    }
    fn action_space(&self) -> Space {
        self.0.action_space()
    }
    fn reset(
        &mut self,
        seed: Option<i64>,
        options: Option<&InfoDict>,
    ) -> Result<(Value, InfoDict)> {
        self.0.reset(seed, options)
    }
    fn step(&mut self, action: Option<Value>) -> Result<(Value, f64, bool, bool, InfoDict)> {
        jitter(&self.1);
        self.0.step(action)
    }
    fn metadata(&self) -> Option<crate::Metadata> {
        self.0.metadata()
    }
}

#[derive(Clone, Copy, Debug)]
struct Pace {
    vector: bool,
    replan: u32,
    latency: u32,
}

/// [`evaluate`] for a chunked model on `pace`'s clock, plays on or off, and with `served` and
/// `knobs` as there; the env sleeps on some steps when `knobs.delay` is set.
fn evaluate_paced(pace: Pace, plays: bool, served: Option<usize>, knobs: Knobs) -> Outcome {
    use crate::adapters::*;
    crate::run::runtime::override_plays(Some(plays));
    let actions = Actions::default();
    let env_calls = Arc::new(AtomicU64::new(0));
    let servers: Vec<EnvServer> = (0..ROUTES)
        .map(|route| {
            let delay = knobs.delay.then(|| Arc::clone(&env_calls));
            let server = if pace.vector {
                let tags = EnvTags {
                    observation: StateTag::new(GRIPPER_POS).into(),
                    action: Action::new([Actuator {
                        role: Some(ACTION_GRIPPER.into()),
                        dim: 1,
                        ..Default::default()
                    }]),
                };
                EnvServer::vector(
                    tag_vector(
                        Walks::new(&actions, delay, route),
                        &tags,
                        Default::default(),
                    )
                    .unwrap(),
                    quick(),
                )
            } else if let Some(calls) = delay {
                EnvServer::new(Slow(walk(&actions), calls), quick())
            } else {
                EnvServer::new(walk(&actions), quick())
            }
            .unwrap();
            server.start().unwrap();
            server
        })
        .collect();
    let routes: Vec<Route<'_>> = servers
        .iter()
        .enumerate()
        .map(|(route, server)| Route {
            base_seed: Some(11),
            ..Route::new(
                server,
                RunOptions {
                    episodes: Some(EPISODES * if pace.vector { LANES as u64 } else { 1 }),
                    trial_index_base: if pace.vector {
                        0
                    } else {
                        EPISODES * route as u64
                    },
                    clock: crate::Clock::stepped()
                        .replan_every(pace.replan)
                        .latency(pace.latency)
                        .into(),
                    ..Default::default()
                },
            )
        })
        .collect();
    let action = Action::new([Actuator {
        role: Some(ACTION_GRIPPER.into()),
        dim: 1,
        ..Default::default()
    }]);
    let model = Model::new(
        SteerChunks(knobs.clone()),
        ModelOptions {
            spec: Some(ModelSpec::new(State::new([ConcatPart::new(GRIPPER_POS)]), action).into()),
            ..Default::default()
        },
    )
    .unwrap();
    let results = match served {
        None => routes
            .into_iter()
            .flat_map(|route| run_routes(&model, vec![route]).unwrap())
            .collect::<Vec<_>>(),
        Some(max_batch_size) => {
            let runtime = drive::runtime();
            let binding = runtime.block_on(ModelBinding::bind(":0/steer")).unwrap();
            let address = binding.address();
            let handler = crate::model::bridge::engine_handler(Arc::clone(model.shared()));
            let service = ModelService::new(handler, String::new())
                .batching(BatchOptions {
                    max_batch_size,
                    ..BatchOptions::default()
                })
                .unwrap();
            let stop = tokio_util::sync::CancellationToken::new();
            let serving = runtime.spawn(binding.serve(
                Arc::new(service),
                Duration::from_secs(5),
                stop.clone(),
            ));
            let remote =
                crate::RemoteModel::new(crate::RemoteModelOptions::default().address(address))
                    .unwrap();
            let results = run_routes(&remote, routes).unwrap();
            stop.cancel();
            runtime.block_on(serving).unwrap().unwrap();
            results
        }
    };
    crate::run::runtime::override_plays(None);
    let telemetry = results
        .iter()
        .flat_map(|r| &r.as_ref().unwrap().telemetry)
        .map(|row| (row.op.clone(), row.metric.clone()))
        .collect();
    let merged = merge_results(results.iter().map(|r| r.as_ref().unwrap()));
    let mut episodes: Vec<Episode> = merged
        .episodes
        .iter()
        .map(|e| (e.trial, e.seed, e.steps, e.reward.to_bits(), e.terminated))
        .collect();
    episodes.sort();
    let actions = actions.lock().unwrap().clone();
    Outcome {
        telemetry,
        episodes,
        actions,
        widest: knobs.widest.load(Ordering::Relaxed),
        preprocessed: knobs.preprocessed.load(Ordering::Relaxed),
    }
}

#[test]
fn a_stepped_runs_results_do_not_depend_on_how_plays_were_packed_or_when_ticks_arrived() {
    let paces = [
        Pace {
            vector: false,
            replan: 4,
            latency: 0,
        },
        Pace {
            vector: false,
            replan: 4,
            latency: 2,
        },
        Pace {
            vector: true,
            replan: 4,
            latency: 0,
        },
        Pace {
            vector: true,
            replan: 4,
            latency: 2,
        },
    ];
    for pace in paces {
        let reference = evaluate_paced(pace, false, None, Knobs::default());
        assert!(!reference.episodes.is_empty(), "{pace:?}");
        assert!(
            !reference
                .telemetry
                .contains(&("env.play".into(), "rpc.total".into())),
            "{pace:?}: the reference takes one request per tick"
        );
        let variants = [
            ("local, plays", true, None, false, false),
            ("local, plays, preprocess, delays", true, None, true, true),
            ("served, batch 1, plays", true, Some(1), false, false),
            (
                "served, full batch, plays",
                true,
                Some(ROUTES),
                false,
                false,
            ),
            (
                "served, full batch, plays, preprocess, delays",
                true,
                Some(ROUTES),
                true,
                true,
            ),
            (
                "served, full batch, no plays, delays",
                false,
                Some(ROUTES),
                false,
                true,
            ),
        ];
        for (name, plays, served, preprocess, delay) in variants {
            let outcome = evaluate_paced(
                pace,
                plays,
                served,
                Knobs {
                    preprocess,
                    delay,
                    ..Knobs::default()
                },
            );
            assert_eq!(
                outcome.episodes, reference.episodes,
                "{pace:?}, {name}: episodes"
            );
            assert_eq!(
                outcome.actions, reference.actions,
                "{pace:?}, {name}: actions"
            );
            assert_eq!(
                outcome
                    .telemetry
                    .contains(&("env.play".into(), "rpc.total".into())),
                plays,
                "{pace:?}, {name}: plays used exactly when on"
            );
        }
    }
}
