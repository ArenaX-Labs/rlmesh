use std::sync::atomic::{AtomicUsize, Ordering};

use rlmesh_adapters::v1::Value;

use super::fused_route::{EchoModel, box_f32, grouped_obs, single_obs_with_episode, spec_handler};
use super::*;
use crate::Error;
use crate::model::predict_fn::{Corner, Prepared};

struct Tagged(Vec<Value>);

struct PreparingEcho {
    inner: Arc<EchoModel>,
    fail: bool,
    prepares: Mutex<Vec<(Corner, usize)>>,
    forwards: AtomicUsize,
}

impl PreparingEcho {
    fn new(inner: Arc<EchoModel>, fail: bool) -> Arc<Self> {
        Arc::new(Self {
            inner,
            fail,
            prepares: Mutex::new(Vec::new()),
            forwards: AtomicUsize::new(0),
        })
    }
}

fn raw() -> Error {
    Error::Internal("the forward received unprepared input".into())
}

impl PredictFn for PreparingEcho {
    fn predict(&self, _: Value, _: Option<&EpisodeInfo>) -> Result<Value> {
        Err(raw())
    }

    fn predict_chunk(&self, _: Value, _: u32, _: Option<&EpisodeInfo>) -> Result<Option<Value>> {
        Err(raw())
    }

    fn has_chunk(&self) -> bool {
        self.inner.has_chunk()
    }

    fn predict_batch(&self, _: Vec<Value>, _: &[EpisodeInfo]) -> Result<Vec<Value>> {
        Err(raw())
    }

    fn has_batch(&self) -> bool {
        self.inner.has_batch()
    }

    fn predict_spec_less(&self, observation: ModelObservation) -> Result<Vec<SpaceValue>> {
        self.inner.predict_spec_less(observation)
    }

    fn allow_fusion(&self) -> bool {
        true
    }

    fn has_prepare(&self) -> bool {
        true
    }

    fn prepares(&self, _corner: Corner) -> bool {
        true
    }

    fn prepare(
        &self,
        corner: Corner,
        inputs: Vec<Value>,
        _episodes: &[EpisodeInfo],
    ) -> Result<Prepared> {
        self.prepares
            .lock()
            .expect("prepares poisoned")
            .push((corner, inputs.len()));
        if self.fail {
            return Err(Error::model_recoverable("prepare refused"));
        }
        Ok(Prepared::new(Tagged(inputs)))
    }

    fn predict_prepared(
        &self,
        corner: Corner,
        prepared: Prepared,
        horizon: u32,
        episodes: &[EpisodeInfo],
    ) -> Result<Vec<Value>> {
        self.forwards.fetch_add(1, Ordering::SeqCst);
        let Ok(Tagged(mut inputs)) = prepared.downcast::<Tagged>() else {
            return Err(Error::Internal("not what prepare returned".into()));
        };
        match corner {
            Corner::Predict => {
                let input = inputs.pop().expect("one lane");
                Ok(vec![self.inner.predict(input, episodes.first())?])
            }
            Corner::PredictChunk => {
                let input = inputs.pop().expect("one lane");
                let chunk = self.inner.predict_chunk(input, horizon, episodes.first())?;
                Ok(vec![chunk.expect("a chunk")])
            }
            Corner::PredictBatch => self.inner.predict_batch(inputs, episodes),
            Corner::PredictChunkBatch => self.inner.predict_chunk_batch(inputs, horizon, episodes),
        }
    }
}

async fn staged_predict(
    handler: &mut AdaptedModelHandler,
    observations: Vec<ModelObservation>,
) -> Vec<Result<PredictFrames>> {
    let stage = handler
        .prepare_stage()
        .expect("a model with prepare has a stage");
    let prepared = stage.prepare(observations).await;
    handler.predict_prepared(prepared).await
}

#[tokio::test]
async fn a_model_without_prepare_has_no_stage() {
    let echo = EchoModel::new(false, false);
    let (handler, _) = spec_handler(echo as Arc<dyn PredictFn>, &[("env-a", 1)], 1).await;
    assert!(handler.prepare_stage().is_none());
}

#[tokio::test]
async fn a_fused_prepared_predict_prepares_once_and_answers_as_the_plain_one() {
    let envs = [("env-a", 2), ("env-b", 3)];
    let plain = EchoModel::new(false, false);
    let (mut plain_handler, contracts) =
        spec_handler(Arc::clone(&plain) as Arc<dyn PredictFn>, &envs, 1).await;
    let observations = || {
        vec![
            grouped_obs("env-a", &[1.0, 2.0], &contracts[0]),
            grouped_obs("env-b", &[3.0, 4.0, 5.0], &contracts[1]),
        ]
    };
    let expected = plain_handler.predict_grouped(observations()).await;

    let preparing = PreparingEcho::new(EchoModel::new(false, false), false);
    let (mut handler, _) =
        spec_handler(Arc::clone(&preparing) as Arc<dyn PredictFn>, &envs, 1).await;
    let results = staged_predict(&mut handler, observations()).await;

    assert_eq!(
        preparing.prepares.lock().unwrap().as_slice(),
        [(Corner::PredictBatch, 5)]
    );
    assert_eq!(preparing.forwards.load(Ordering::SeqCst), 1);
    let actions = |results: &[Result<PredictFrames>]| -> Vec<Vec<SpaceValue>> {
        results
            .iter()
            .map(|r| r.as_ref().expect("served").actions.clone())
            .collect()
    };
    assert_eq!(actions(&results), actions(&expected));
    assert_eq!(
        actions(&results)[1],
        vec![box_f32(3.0), box_f32(4.0), box_f32(5.0)]
    );
}

#[tokio::test]
async fn a_per_lane_model_prepares_each_lane() {
    let preparing = PreparingEcho::new(EchoModel::new_single_lane(), false);
    let (mut handler, contracts) = spec_handler(
        Arc::clone(&preparing) as Arc<dyn PredictFn>,
        &[("env-a", 1), ("env-b", 1)],
        1,
    )
    .await;
    let results = staged_predict(
        &mut handler,
        vec![
            single_obs_with_episode("env-a", 1.0, "ep-a", Some(7), &contracts[0]),
            single_obs_with_episode("env-b", 2.0, "ep-b", None, &contracts[1]),
        ],
    )
    .await;
    assert_eq!(
        preparing.prepares.lock().unwrap().as_slice(),
        [(Corner::Predict, 1), (Corner::Predict, 1)]
    );
    assert_eq!(results[0].as_ref().unwrap().actions, vec![box_f32(1.0)]);
    assert_eq!(results[1].as_ref().unwrap().actions, vec![box_f32(2.0)]);
}

#[tokio::test]
async fn a_chunked_prepared_predict_replays_the_horizon_prefix() {
    let preparing = PreparingEcho::new(EchoModel::new(true, false), false);
    let (mut handler, contracts) = spec_handler(
        Arc::clone(&preparing) as Arc<dyn PredictFn>,
        &[("env-a", 1)],
        3,
    )
    .await;
    let results = staged_predict(
        &mut handler,
        vec![grouped_obs("env-a", &[2.0], &contracts[0])],
    )
    .await;
    let frames = results[0].as_ref().expect("served");
    assert_eq!(frames.actions, vec![box_f32(2.0)]);
    assert_eq!(frames.replay.len(), 2);
    assert_eq!(
        preparing.prepares.lock().unwrap().as_slice(),
        [(Corner::PredictChunk, 1)]
    );
}

#[tokio::test]
async fn a_failed_prepare_reaches_every_group_of_its_call_like_a_failed_forward() {
    let preparing = PreparingEcho::new(EchoModel::new(false, false), true);
    let (mut handler, contracts) = spec_handler(
        Arc::clone(&preparing) as Arc<dyn PredictFn>,
        &[("env-a", 2), ("env-b", 3)],
        1,
    )
    .await;
    let results = staged_predict(
        &mut handler,
        vec![
            grouped_obs("env-a", &[1.0, 2.0], &contracts[0]),
            grouped_obs("env-b", &[3.0, 4.0, 5.0], &contracts[1]),
        ],
    )
    .await;
    assert_eq!(preparing.forwards.load(Ordering::SeqCst), 0);
    for (result, lanes) in results.iter().zip([2usize, 3]) {
        let error = result
            .as_ref()
            .expect_err("the prepare error reaches the group");
        assert!(error.is_recoverable(), "{error}");
        assert!(error.to_string().contains("prepare refused"), "{error}");
        assert!(
            error.to_string().contains(&format!("lanes: {lanes}")),
            "{error}"
        );
    }
}
