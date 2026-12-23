//! Per-op telemetry: the driver's op sources, recording RPC and peer-reported
//! timings into the aggregator, and the live window ticker.

use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use bytes::Bytes;

use super::PeerReport;
use crate::model::types::ModelObservation;
use crate::run::runtime::hooks::{RuntimeEnvContext, RuntimeHooks, TelemetrySnapshotEvent};
use crate::run::runtime::telemetry::{Aggregator, Horizon, Sample, Source, metrics};

pub(super) const SRC_PREDICT: Source = Source {
    op: "model.predict",
    component: "model",
};
pub(super) const SRC_RESET_ADAPTER: Source = Source {
    op: "model.reset_adapter",
    component: "model",
};
pub(super) const SRC_STEP: Source = Source {
    op: "env.step",
    component: "env",
};
pub(super) const SRC_PLAY: Source = Source {
    op: "env.play",
    component: "env",
};
pub(super) const SRC_PLAN: Source = Source {
    op: "env.plan",
    component: "env",
};
pub(super) const SRC_RENDER: Source = Source {
    op: "env.render",
    component: "env",
};
pub(super) const SRC_RESET: Source = Source {
    op: "env.reset",
    component: "env",
};
pub(crate) const SRC_TRANSFORM_OBS: Source = Source {
    op: "runner.transform_observation",
    component: "runner",
};
pub(crate) const SRC_TRANSFORM_ACTION: Source = Source {
    op: "runner.transform_action",
    component: "runner",
};
/// One wait of a ready predict for more copies to share it.
pub(super) const SRC_WAIT: Source = Source {
    op: "runner.wait",
    component: "runner",
};
pub(super) const SRC_ROUND: Source = Source {
    op: "runner.round",
    component: "runner",
};

pub(crate) fn record_transform(telemetry: &mut Aggregator, source: Source, took: Duration) {
    telemetry.record(Sample::dur(source, metrics::RPC_TOTAL, took));
}

pub(super) fn leaf_bytes(leaves: &[Bytes]) -> u64 {
    leaves.iter().map(|leaf| leaf.len() as u64).sum()
}

pub(super) fn observation_bytes(observation: &ModelObservation) -> u64 {
    observation.observation.as_deref().map_or(0, leaf_bytes)
        + observation
            .history
            .iter()
            .map(|row| row.observation.as_deref().map_or(0, leaf_bytes))
            .sum::<u64>()
}

pub(super) fn lock_agg(telemetry: &Mutex<Aggregator>) -> MutexGuard<'_, Aggregator> {
    telemetry
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

pub(super) fn record_history_rows(telemetry: &Arc<Mutex<Aggregator>>, msg: &ModelObservation) {
    if !msg.history.is_empty() {
        lock_agg(telemetry).record(Sample::count(
            SRC_PREDICT,
            metrics::HISTORY_ROWS,
            msg.history.len() as u64,
        ));
    }
}

pub(super) fn record_chunk_delays(telemetry: &Mutex<Aggregator>, delays: &[u64]) {
    let mut agg = lock_agg(telemetry);
    for &delay in delays {
        agg.record(Sample::count(SRC_PREDICT, metrics::CHUNK_DELAY, delay));
    }
}

pub(super) fn record_op(
    telemetry: &Mutex<Aggregator>,
    src: Source,
    rpc: Duration,
    peer: PeerReport,
    request_bytes: u64,
    response_bytes: u64,
) {
    let mut agg = lock_agg(telemetry);
    agg.record(Sample::dur(src, metrics::RPC_TOTAL, rpc));
    record_peer_into(&mut agg, src, peer);
    agg.record(Sample::bytes(src, metrics::REQUEST_BYTES, request_bytes));
    agg.record(Sample::bytes(src, metrics::RESPONSE_BYTES, response_bytes));
}

/// Records what the peer measured answering, with no round trip or bytes of the driver's own:
/// a tick of a play had none.
pub(super) fn record_peer(telemetry: &Mutex<Aggregator>, src: Source, peer: PeerReport) {
    record_peer_into(&mut lock_agg(telemetry), src, peer);
}

/// Records how many ticks of a play the driver applied and how many the env delivered.
pub(super) fn record_play_ticks(telemetry: &Mutex<Aggregator>, applied: u64, delivered: u64) {
    let mut agg = lock_agg(telemetry);
    agg.record(Sample::count(SRC_PLAY, metrics::PLAY_TICKS, applied));
    agg.record(Sample::count(SRC_PLAY, metrics::PLAY_DELIVERED, delivered));
}

/// The calls a step or play made besides itself: the env's plan before a step, and each render
/// request after it, with the frames the env failed to render.
#[derive(Debug, Default)]
pub(super) struct AuxCalls {
    pub(super) plan: Option<(Duration, u64)>,
    pub(super) renders: Vec<(Duration, u64)>,
    pub(super) missed: Vec<MissedFrame>,
    /// What a render failed with that found the env gone.
    pub(super) gone: Option<super::RuntimeError>,
}

/// A frame the env failed to render itself, or was gone before it could.
#[derive(Clone, Debug)]
pub(super) struct MissedFrame {
    pub(super) lane: u32,
    pub(super) episode_id: String,
    /// The tick of the lane's episode the frame was for, 0 right after its reset.
    pub(super) step: u64,
    pub(super) error: String,
}

impl AuxCalls {
    /// Renders `lane` of `env` as its own request, timing it: the frame of tick `step` of the
    /// lane's episode `episode_id`. A render the env itself fails is no frame, noted in
    /// `missed`, and neither is one that finds the env gone, noted there and in `gone`: the step
    /// it was for was played. Any other failure is the error.
    pub(super) async fn render<E: super::RuntimeEnv>(
        &mut self,
        env: &mut E,
        lane: u32,
        (episode_id, step): (&str, u64),
    ) -> Result<Option<Bytes>, super::RuntimeError> {
        if let Some(gone) = &self.gone {
            let error = gone.to_string();
            self.miss(lane, episode_id, step, error);
            return Ok(None);
        }
        let started = tokio::time::Instant::now();
        let png = match env.render(lane).await {
            Ok(png) => png,
            Err(err) if err.is_env_gone() => {
                self.miss(lane, episode_id, step, err.to_string());
                self.gone = Some(err);
                return Ok(None);
            }
            Err(err) => {
                let Some(error) = err.frame_failure().map(ToString::to_string) else {
                    return Err(err);
                };
                self.miss(lane, episode_id, step, error);
                None
            }
        };
        let bytes = png.as_ref().map_or(0, |png| png.len() as u64);
        self.renders.push((started.elapsed(), bytes));
        Ok(png)
    }

    pub(super) fn miss(&mut self, lane: u32, episode_id: &str, step: u64, error: String) {
        self.missed.push(MissedFrame {
            lane,
            episode_id: episode_id.to_string(),
            step,
            error,
        });
    }
}

/// Records a step's plan and its render requests, each its own op with its time and bytes.
pub(super) fn record_aux(telemetry: &Mutex<Aggregator>, aux: AuxCalls) {
    let mut agg = lock_agg(telemetry);
    if let Some((took, bytes)) = aux.plan {
        agg.record(Sample::dur(SRC_PLAN, metrics::RPC_TOTAL, took));
        agg.record(Sample::bytes(SRC_PLAN, metrics::REQUEST_BYTES, bytes));
    }
    for (took, bytes) in aux.renders {
        agg.record(Sample::dur(SRC_RENDER, metrics::RPC_TOTAL, took));
        agg.record(Sample::bytes(SRC_RENDER, metrics::RESPONSE_BYTES, bytes));
    }
}

fn record_peer_into(agg: &mut Aggregator, src: Source, peer: PeerReport) {
    if let Some(ns) = peer.endpoint_total_ns {
        agg.record(Sample::dur(
            src,
            metrics::ENDPOINT_TOTAL,
            Duration::from_nanos(ns),
        ));
    }
    for (metric, ns) in [
        (metrics::ENDPOINT_DECODE, peer.phases.decode_ns),
        (metrics::ENDPOINT_USER, peer.phases.user_ns),
        (metrics::ENDPOINT_ENCODE, peer.phases.encode_ns),
        (metrics::ENDPOINT_QUEUE, peer.phases.queue_ns),
        (metrics::PREDICT_ADAPTER, peer.phases.adapter_ns),
        (metrics::PREDICT_PREPROCESS, peer.phases.preprocess_ns),
        (metrics::PREDICT_LOCK_WAIT, peer.phases.lock_wait_ns),
        (metrics::PREDICT_FORWARD, peer.phases.forward_ns),
    ] {
        if ns != 0 {
            agg.record(Sample::dur(src, metric, Duration::from_nanos(ns)));
        }
    }
    if let Some(ns) = peer.phases.lane_skew_ns {
        agg.record(Sample::dur(
            src,
            metrics::LANE_SKEW,
            Duration::from_nanos(ns),
        ));
    }
    if peer.phases.in_flight != 0 {
        agg.record(Sample::count(
            src,
            metrics::PREDICT_IN_FLIGHT,
            u64::from(peer.phases.in_flight),
        ));
    }
    if let Some(episodes) = peer.phases.held_episodes {
        agg.record(Sample::count(
            src,
            metrics::HELD_EPISODES,
            u64::from(episodes),
        ));
    }
    if peer.phases.rows != 0 {
        agg.record(Sample::count(src, metrics::PREDICT_ROWS, peer.phases.rows));
    }
    if let Some(bytes) = peer.phases.held_state_bytes {
        agg.record(Sample::bytes(src, metrics::HELD_BYTES, bytes));
    }
    if let Some(group) = peer.group_size {
        agg.record(Sample::count(src, metrics::GROUP_SIZE, group));
    }
}

pub(super) struct TelemetryTicker {
    handle: tokio::task::JoinHandle<()>,
}

impl TelemetryTicker {
    pub(super) fn spawn(
        telemetry: Arc<Mutex<Aggregator>>,
        hooks: Arc<dyn RuntimeHooks>,
        window: Duration,
        session_id: String,
        route: RuntimeEnvContext,
    ) -> Self {
        let period = window.max(Duration::from_millis(1));
        let handle = tokio::spawn(async move {
            let mut ticker = tokio::time::interval(period);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            ticker.tick().await;
            loop {
                ticker.tick().await;
                let window_snap = {
                    let mut agg = lock_agg(&telemetry);
                    let snap = agg.snapshot(Horizon::Window);
                    agg.flush_window();
                    snap
                };
                if window_snap.rows.is_empty() {
                    continue;
                }
                let window_event = TelemetrySnapshotEvent {
                    session_id: session_id.clone(),
                    route: route.clone(),
                    snapshot: window_snap,
                };
                if let Err(err) = hooks.on_telemetry(window_event).await {
                    tracing::warn!("runtime hook on_telemetry (window) failed: {err}");
                }
            }
        });
        Self { handle }
    }
}

impl Drop for TelemetryTicker {
    fn drop(&mut self) {
        self.handle.abort();
    }
}
