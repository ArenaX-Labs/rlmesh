use std::sync::{Arc, Mutex};
use std::time::Duration;

use rlmesh_session::wire::{
    EndpointTiming, ModelEpisode, ModelGroup, ModelReply, ModelRequest, ModelResolve,
};
use rlmesh_spaces::leaves::{decode_leaf_slab, encode_leaf_slab};
use rlmesh_spaces::{
    AutoresetMode, BoxBounds, BoxSpec, DType, EnvContract, SpaceKind, SpaceSpec, SpaceValue,
    Tensor, UniformBounds,
};
use tokio::time::Instant;

use crate::lockstep::map::contract_to_json;
use crate::lockstep::model::ModelService;
use crate::model::handler::{ModelHandler, PredictFrames};
use crate::model::types::ModelObservation;
use crate::serve_options::BatchOptions;

const MS: u64 = 1_000_000;

fn ms(n: u64) -> Duration {
    Duration::from_millis(n)
}

fn space() -> SpaceSpec {
    SpaceSpec {
        shape: vec![2],
        dtype: DType::Float32,
        spec: Some(SpaceKind::Box(BoxSpec {
            bounds: Some(BoxBounds::Uniform(UniformBounds {
                low: -10.0,
                high: 10.0,
            })),
        })),
    }
}

fn contract() -> EnvContract {
    EnvContract {
        id: "Echo-v0".into(),
        action_space: Some(space()),
        observation_space: Some(space()),
        metadata: None,
        render_mode: String::new(),
        num_envs: 1,
        autoreset_mode: AutoresetMode::Disabled,
    }
}

fn value(v: f32) -> SpaceValue {
    let bytes = [v, -v].iter().flat_map(|x| x.to_le_bytes()).collect();
    SpaceValue::Box(Tensor::from_vec(bytes, vec![2], DType::Float32).unwrap())
}

fn group(route: &str, v: f32) -> ModelGroup {
    ModelGroup {
        route: route.into(),
        episodes: vec![ModelEpisode {
            id: format!("{route}-0"),
            seed: Some(0),
        }],
        observation: encode_leaf_slab(&[value(v)], &space()).unwrap(),
        history: Vec::new(),
        step: Some(0),
        starts: Vec::new(),
    }
}

fn predict(route: &str, v: f32) -> ModelRequest {
    ModelRequest::Predict(vec![group(route, v)])
}

struct Echo;

#[async_trait::async_trait]
impl ModelHandler for Echo {
    async fn predict(&mut self, observation: ModelObservation) -> crate::Result<Vec<SpaceValue>> {
        observation.decoded_lanes()
    }
}

#[derive(Clone, Default)]
struct Fused {
    batches: Arc<Mutex<Vec<Vec<String>>>>,
    forward: Duration,
}

impl Fused {
    fn taking(forward: Duration) -> Self {
        Self {
            forward,
            ..Self::default()
        }
    }

    fn batches(&self) -> Vec<Vec<String>> {
        self.batches.lock().unwrap().clone()
    }
}

#[async_trait::async_trait]
impl ModelHandler for Fused {
    async fn predict(&mut self, observation: ModelObservation) -> crate::Result<Vec<SpaceValue>> {
        observation.decoded_lanes()
    }

    async fn predict_grouped(
        &mut self,
        observations: Vec<ModelObservation>,
    ) -> Vec<crate::Result<PredictFrames>> {
        self.batches.lock().unwrap().push(
            observations
                .iter()
                .map(|o| o.route.env_id.clone())
                .collect(),
        );
        if !self.forward.is_zero() {
            tokio::time::sleep(self.forward).await;
        }
        observations
            .into_iter()
            .map(|observation| {
                let lanes = observation.decoded_lanes()?;
                if lanes.contains(&value(-1.0)) {
                    return Err(crate::Error::model_recoverable("refused -1"));
                }
                Ok(PredictFrames {
                    actions: lanes,
                    replay: Vec::new(),
                })
            })
            .collect()
    }

    fn fuses_groups(&self) -> bool {
        true
    }
}

async fn batched<H: ModelHandler + 'static>(
    handler: H,
    options: BatchOptions,
    routes: &[&str],
) -> Arc<ModelService<H>> {
    let service = Arc::new(
        ModelService::new(handler, String::new())
            .batching(options)
            .unwrap(),
    );
    for route in routes {
        let resolve = ModelRequest::Resolve(ModelResolve {
            route: (*route).into(),
            contract_json: contract_to_json(&contract()).to_string(),
            replan_every: 1,
            delivers_history: false,
            reads_advisories: false,
        });
        assert!(matches!(
            service.answer(resolve).await.0,
            ModelReply::Resolved(_)
        ));
    }
    service
}

fn window(batch_window_ms: u64) -> BatchOptions {
    BatchOptions {
        batch_window_ms,
        ..BatchOptions::default()
    }
}

fn ask<H: ModelHandler + 'static>(
    service: &Arc<ModelService<H>>,
    request: ModelRequest,
) -> tokio::task::JoinHandle<(ModelReply, EndpointTiming, Duration)> {
    let service = Arc::clone(service);
    let asked = Instant::now();
    tokio::spawn(async move {
        let (reply, timing) = service.answer(request).await;
        (reply, timing, asked.elapsed())
    })
}

async fn ask_together<H: ModelHandler + 'static>(
    service: &Arc<ModelService<H>>,
    requests: Vec<ModelRequest>,
) -> Vec<(ModelReply, EndpointTiming, Duration)> {
    let calls: Vec<_> = requests.into_iter().map(|r| ask(service, r)).collect();
    let mut answers = Vec::new();
    for call in calls {
        answers.push(call.await.unwrap());
    }
    answers
}

fn ok(reply: &ModelReply) -> bool {
    matches!(reply, ModelReply::Predicted(o) if o[0].is_ok())
}

fn batches(of: &[&[&str]]) -> Vec<Vec<String>> {
    of.iter()
        .map(|b| b.iter().map(|r| (*r).to_string()).collect())
        .collect()
}

#[tokio::test(start_paused = true)]
async fn max_batch_size_and_the_byte_budget_split_batches() {
    for options in [
        BatchOptions {
            max_batch_size: 2,
            ..window(300)
        },
        BatchOptions {
            batch_byte_budget: 20,
            ..window(300)
        },
    ] {
        let fused = Fused::default();
        let service = batched(fused.clone(), options, &["a", "b", "c"]).await;
        let answers = ask_together(
            &service,
            vec![predict("a", 1.0), predict("b", 2.0), predict("c", 3.0)],
        )
        .await;
        assert!(answers.iter().all(|(reply, ..)| ok(reply)));
        assert_eq!(fused.batches(), batches(&[&["a", "b"], &["c"]]));
        let waited: Vec<_> = answers.iter().map(|(_, t, at)| (t.queue_ns, *at)).collect();
        assert_eq!(
            waited,
            [
                (None, Duration::ZERO),
                (None, Duration::ZERO),
                (Some(300 * MS), ms(300)),
            ]
        );
    }
}

#[tokio::test(start_paused = true)]
async fn a_batch_closes_once_every_route_has_a_request_in_it() {
    let fused = Fused::default();
    let service = batched(fused.clone(), window(5_000), &["a", "b"]).await;
    let answers = ask_together(&service, vec![predict("a", 1.0), predict("b", 2.0)]).await;
    assert!(answers.iter().all(|(reply, ..)| ok(reply)));
    assert!(answers.iter().all(|(_, _, at)| at.is_zero()));
    assert_eq!(fused.batches(), batches(&[&["a", "b"]]));

    let lone = ask(&service, predict("a", 3.0));
    tokio::time::sleep(ms(100)).await;
    service
        .answer(ModelRequest::Release { route: "b".into() })
        .await;
    let (reply, timing, at) = lone.await.unwrap();
    assert!(ok(&reply));
    assert_eq!((timing.queue_ns, at), (Some(100 * MS), ms(100)));
    assert_eq!(fused.batches(), batches(&[&["a", "b"], &["a"]]));
}

#[tokio::test(start_paused = true)]
async fn the_window_bounds_how_long_a_lone_request_waits() {
    let fused = Fused::default();
    let service = batched(fused.clone(), window(200), &["a", "b"]).await;
    let (reply, timing, at) = ask(&service, predict("a", 1.0)).await.unwrap();
    assert!(ok(&reply));
    assert_eq!((timing.queue_ns, at), (Some(200 * MS), ms(200)));
    assert_eq!(fused.batches(), batches(&[&["a"]]));
}

#[tokio::test(start_paused = true)]
async fn a_batchs_inference_time_is_split_across_its_requests() {
    let slow = Fused::taking(ms(200));
    let service = batched(slow.clone(), window(300), &["a", "b"]).await;
    let answers = ask_together(&service, vec![predict("a", 1.0), predict("b", 1.0)]).await;
    for (reply, timing, at) in answers {
        assert!(ok(&reply));
        assert_eq!((timing.user_ns, at), (Some(100 * MS), ms(200)));
    }
    assert_eq!(slow.batches(), batches(&[&["a", "b"]]));
}

#[tokio::test(start_paused = true)]
async fn a_route_answered_by_the_last_forward_joins_the_batch_that_waited_on_it() {
    let slow = Fused::taking(ms(200));
    let service = batched(slow.clone(), window(100), &["a", "b"]).await;
    let started = Instant::now();
    let a = tokio::spawn({
        let service = Arc::clone(&service);
        async move {
            for v in [1.0, 2.0] {
                assert!(ok(&service.answer(predict("a", v)).await.0));
                tokio::time::sleep(ms(20)).await;
            }
        }
    });
    tokio::time::sleep(ms(150)).await;
    let (reply, timing, at) = ask(&service, predict("b", 3.0)).await.unwrap();
    assert!(ok(&reply));
    a.await.unwrap();
    assert_eq!(slow.batches(), batches(&[&["a"], &["b", "a"]]));
    assert_eq!((timing.queue_ns, at), (Some(170 * MS), ms(370)));
    assert_eq!(started.elapsed(), ms(540));
}

#[tokio::test(start_paused = true)]
async fn a_model_that_does_not_fuse_is_not_batched() {
    let service = batched(Echo, window(5_000), &["a", "b"]).await;
    assert!(service.batching.is_none());
    let answers = ask_together(&service, vec![predict("a", 1.0), predict("b", 2.0)]).await;
    for ((reply, _, at), want) in answers.iter().zip([1.0, 2.0]) {
        let ModelReply::Predicted(outcomes) = reply else {
            panic!("a predict reply, not {reply:?}")
        };
        let frames = outcomes[0].as_ref().unwrap();
        assert_eq!(
            decode_leaf_slab(&frames[0], &space(), 1).unwrap(),
            vec![value(want)]
        );
        assert!(at.is_zero());
    }
}

#[tokio::test(start_paused = true)]
async fn one_requests_error_does_not_fail_the_others_in_its_batch() {
    let fused = Fused::default();
    let service = batched(fused.clone(), window(300), &["a", "b"]).await;
    let answers = ask_together(
        &service,
        vec![predict("c", 3.0), predict("a", 1.0), predict("b", -1.0)],
    )
    .await;
    assert_eq!(fused.batches(), batches(&[&["a", "b"]]));
    assert!(answers.iter().all(|(_, _, at)| at.is_zero()));
    let outcome = |i: usize| match &answers[i].0 {
        ModelReply::Predicted(outcomes) => outcomes[0].clone(),
        other => panic!("a predict reply, not {other:?}"),
    };
    assert!(
        outcome(0)
            .unwrap_err()
            .message
            .contains("\"c\" was not resolved")
    );
    assert!(outcome(1).is_ok());
    let refused = outcome(2).unwrap_err();
    assert!(
        refused.recoverable && refused.message.contains("refused -1"),
        "{refused:?}"
    );
}
