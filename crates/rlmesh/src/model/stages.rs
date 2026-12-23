//! A handler's two predict stages: its preprocess stage outside the handler's
//! lock, then its forward under it, timed.
#![allow(missing_docs)]

use std::sync::Arc;

use tokio::sync::{Mutex, MutexGuard};
use tokio::time::Instant;

use super::handler::{ModelHandler, ModelPreprocess, PredictFrames};
use super::types::ModelObservation;
use crate::Result;

/// What one predict call spent in each stage, measured where the model runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StageTimes {
    /// Time in the model's preprocess stage, outside its lock (0 without one).
    pub preprocess_ns: u64,
    /// Time waiting to run: for the preprocess stage to be free, then for the lock.
    pub lock_wait_ns: u64,
    /// Time in the forward, under the lock.
    pub forward_ns: u64,
    /// Rows (lanes) in the call.
    pub rows: u64,
}

impl StageTimes {
    /// Time in the model's own code: both stages.
    pub fn user_ns(&self) -> u64 {
        self.preprocess_ns.saturating_add(self.forward_ns)
    }
}

/// The stages one handler's predicts run through. At most one batch is in the preprocess stage
/// while one is in the forward, and batches reach the forward in the order they entered
/// the preprocess stage.
pub(crate) struct Stages {
    preprocess: Option<(Arc<dyn ModelPreprocess>, Mutex<()>)>,
}

impl Stages {
    pub(crate) fn of<H: ModelHandler + ?Sized>(handler: &H) -> Self {
        Self {
            preprocess: handler
                .preprocess_stage()
                .map(|stage| (stage, Mutex::new(()))),
        }
    }

    /// Answers `observations` with `handler`, returning its guard so the caller reads what
    /// the call measured before another call runs.
    pub(crate) async fn predict<'a, H: ModelHandler>(
        &self,
        handler: &'a Mutex<H>,
        observations: Vec<ModelObservation>,
    ) -> (MutexGuard<'a, H>, Vec<Result<PredictFrames>>, StageTimes) {
        let mut times = StageTimes {
            rows: observations.iter().map(|o| o.num_envs as u64).sum(),
            ..StageTimes::default()
        };
        let waited = Instant::now();
        let mut guard = match &self.preprocess {
            Some((stage, slot)) if !observations.is_empty() => {
                let slot = slot.lock().await;
                let mut waits = elapsed_ns(waited);
                let started = Instant::now();
                let preprocessed = stage.preprocess(observations).await;
                times.preprocess_ns = elapsed_ns(started);
                let locking = Instant::now();
                // Taken before the slot is released: the next batch's preprocess overlaps this
                // forward, and never overtakes it to the lock.
                let mut guard = handler.lock().await;
                waits = waits.saturating_add(elapsed_ns(locking));
                drop(slot);
                times.lock_wait_ns = waits;
                let called = Instant::now();
                let results = guard.predict_preprocessed(preprocessed).await;
                times.forward_ns = elapsed_ns(called);
                return (guard, results, times);
            }
            _ => handler.lock().await,
        };
        times.lock_wait_ns = elapsed_ns(waited);
        let called = Instant::now();
        let results = if observations.is_empty() {
            Vec::new()
        } else {
            guard.predict_grouped(observations).await
        };
        times.forward_ns = elapsed_ns(called);
        (guard, results, times)
    }
}

fn elapsed_ns(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex as StdMutex;
    use std::time::Duration;

    use async_trait::async_trait;

    use super::*;
    use crate::model::handler::PreprocessedBatch;
    use crate::model::types::ModelRouteContext;

    type Log = Arc<StdMutex<Vec<(&'static str, String, Instant)>>>;

    struct Stage(Log);

    #[async_trait]
    impl ModelPreprocess for Stage {
        async fn preprocess(&self, observations: Vec<ModelObservation>) -> PreprocessedBatch {
            let id = observations[0].route.env_id.clone();
            self.0
                .lock()
                .unwrap()
                .push(("preprocess+", id.clone(), Instant::now()));
            tokio::time::sleep(Duration::from_millis(40)).await;
            self.0
                .lock()
                .unwrap()
                .push(("preprocess-", id.clone(), Instant::now()));
            PreprocessedBatch::new(observations.len(), id)
        }
    }

    struct Model(Log);

    #[async_trait]
    impl ModelHandler for Model {
        async fn predict(
            &mut self,
            _: ModelObservation,
        ) -> Result<Vec<crate::binding::spaces::SpaceValue>> {
            Err(crate::Error::Internal("unsplit".into()))
        }

        fn preprocess_stage(&self) -> Option<Arc<dyn ModelPreprocess>> {
            Some(Arc::new(Stage(Arc::clone(&self.0))))
        }

        async fn predict_preprocessed(
            &mut self,
            preprocessed: PreprocessedBatch,
        ) -> Vec<Result<PredictFrames>> {
            let id = preprocessed
                .downcast::<String>()
                .expect("this model's batch");
            self.0
                .lock()
                .unwrap()
                .push(("forward+", id.clone(), Instant::now()));
            tokio::time::sleep(Duration::from_millis(40)).await;
            self.0
                .lock()
                .unwrap()
                .push(("forward-", id, Instant::now()));
            vec![Ok(PredictFrames {
                actions: Vec::new(),
                replay: Vec::new(),
            })]
        }
    }

    fn observation(id: &str) -> ModelObservation {
        ModelObservation {
            observation: None,
            num_envs: 2,
            route: ModelRouteContext {
                env_id: id.to_string(),
                ..Default::default()
            },
            env_contract: None,
            history: Vec::new(),
            step: None,
            starts: Vec::new(),
        }
    }

    #[tokio::test]
    async fn one_batch_preprocesses_while_another_forwards_and_order_holds() {
        let log = Log::default();
        let model = Model(Arc::clone(&log));
        let stages = Arc::new(Stages::of(&model));
        let handler = Arc::new(Mutex::new(model));
        let mut calls = Vec::new();
        for id in ["a", "b", "c", "d"] {
            let (stages, handler) = (Arc::clone(&stages), Arc::clone(&handler));
            calls.push(tokio::spawn(async move {
                let (_, results, times) = stages.predict(&handler, vec![observation(id)]).await;
                (results.len(), times)
            }));
            tokio::task::yield_now().await;
        }
        for call in calls {
            let (results, times) = call.await.unwrap();
            assert_eq!(results, 1);
            assert_eq!(times.rows, 2);
            assert!(times.preprocess_ns >= 40_000_000 && times.forward_ns >= 40_000_000);
        }
        let log = log.lock().unwrap().clone();
        let order = |kind: &str| -> Vec<String> {
            log.iter()
                .filter(|(k, ..)| *k == kind)
                .map(|(_, id, _)| id.clone())
                .collect()
        };
        assert_eq!(order("preprocess+"), order("forward+"));
        let mut preprocessing = 0;
        let mut forwarding = 0;
        for (kind, ..) in &log {
            match *kind {
                "preprocess+" => preprocessing += 1,
                "preprocess-" => preprocessing -= 1,
                "forward+" => forwarding += 1,
                _ => forwarding -= 1,
            }
            assert!(preprocessing <= 1 && forwarding <= 1, "{log:?}");
        }
        let at = |kind: &str, id: &str| {
            log.iter()
                .find(|(k, i, _)| *k == kind && i == id)
                .map(|(.., at)| *at)
                .unwrap()
        };
        let second = &order("forward+")[1];
        let first = &order("forward+")[0];
        assert!(at("preprocess+", second) < at("forward-", first), "{log:?}");
    }
}
