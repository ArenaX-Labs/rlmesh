use std::time::Duration;

use napi::bindgen_prelude::Either;
use napi_derive::napi;
use rlmesh::realtime;
use rlmesh_session::{Controller, SkipReason};

use crate::seq;

#[napi(object)]
pub struct SkipCount {
    pub reason: String,
    pub count: i64,
}

#[napi(object)]
pub struct RunStats {
    pub clock: String,
    pub aligned_to: Option<String>,
    pub phase_offset_ms: f64,
    pub starts: i64,
    pub completions: i64,
    pub skipped: Vec<SkipCount>,
    pub chunks_sent: i64,
    pub shadow_predictions: i64,
    pub send_errors: i64,
    pub latency_p50_ms: Option<f64>,
    pub latency_p99_ms: Option<f64>,
    pub latency_max_ms: Option<f64>,
    pub drifting: bool,
    pub clock_refused: Vec<String>,
    pub waiting: Option<String>,
    pub parked: Vec<String>,
    pub inputs: Vec<InputStats>,
}

#[napi(object)]
pub struct InputStats {
    pub entry: String,
    pub part: String,
    pub received: i64,
    pub lost: i64,
}

#[napi(object)]
pub struct EpisodeStats {
    pub reward: f64,
    pub steps: i64,
    pub terminated: bool,
    pub truncated: bool,
}

#[napi(object)]
pub struct LockstepStats {
    pub clock: String,
    pub starts: i64,
    pub chunks_sent: i64,
    pub episodes: Vec<EpisodeStats>,
}

pub(super) fn lockstep_stats(stats: &realtime::LockstepStats) -> LockstepStats {
    LockstepStats {
        clock: "lockstep".into(),
        starts: seq(stats.starts),
        chunks_sent: seq(stats.chunks_sent),
        episodes: stats
            .episodes
            .iter()
            .map(|e| EpisodeStats {
                reward: e.reward,
                steps: seq(e.steps),
                terminated: e.terminated,
                truncated: e.truncated,
            })
            .collect(),
    }
}

pub(super) type AnyStats = Either<RunStats, LockstepStats>;

pub(super) fn run_stats(controller: &Controller) -> RunStats {
    let stats = controller.stats();
    let ms = |d: Option<Duration>| d.map(|d| d.as_secs_f64() * 1e3);
    RunStats {
        clock: "wall".into(),
        aligned_to: controller.aligned_input(),
        phase_offset_ms: controller.phase_offset().as_secs_f64() * 1e3,
        starts: seq(stats.starts),
        completions: seq(stats.completions),
        skipped: SkipReason::ALL
            .iter()
            .map(|reason| SkipCount {
                reason: reason.name().to_string(),
                count: seq(stats.skipped(*reason)),
            })
            .collect(),
        chunks_sent: seq(stats.chunks_sent),
        shadow_predictions: seq(stats.shadow_predictions),
        send_errors: seq(stats.send_errors),
        latency_p50_ms: ms(stats.latency_p50),
        latency_p99_ms: ms(stats.latency_p99),
        latency_max_ms: ms(stats.latency_max),
        drifting: stats.drifting,
        clock_refused: controller
            .clock_refusals()
            .into_iter()
            .map(|(_, message)| message)
            .collect(),
        waiting: controller.waiting(),
        parked: controller.parked().into_iter().map(|p| p.part).collect(),
        inputs: stats
            .inputs
            .iter()
            .map(|i| InputStats {
                entry: i.entry.clone(),
                part: i.part.clone(),
                received: seq(i.received),
                lost: seq(i.lost),
            })
            .collect(),
    }
}
