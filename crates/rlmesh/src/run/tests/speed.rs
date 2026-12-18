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
