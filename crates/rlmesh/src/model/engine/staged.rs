//! Assembly and preprocess run outside the handler's lock; the forward and the action apply under
//! it.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use rayon::prelude::*;
use rlmesh_adapters::v1::Value;

use super::adapt::{
    annotate_predict_error, assemble_route_inputs, finish_route_frames, inputs_summary,
};
use super::corners::{
    Inputs, ShortChunkWarned, bucket_fuses, call_corner, corner_for, preprocess_corner,
};
use super::predict::{GroupLane, assembles_in_parallel, charge_wall, fuses_spec_less};
use super::route::{RouteEntry, Routes, SpecLessHorizons};
use crate::model::handler::{ModelPreprocess, PredictFrames, PreprocessedBatch};
use crate::model::predict_fn::{Corner, PredictFn, RouteConfig};
use crate::model::types::{EpisodeInfo, ModelObservation};
use crate::{Error, Result};

pub(super) struct EnginePreprocess {
    pub(super) predict: Arc<dyn PredictFn>,
    pub(super) routes: Routes,
    pub(super) spec_less_horizons: SpecLessHorizons,
    pub(super) fuses: bool,
}

struct Member {
    index: usize,
    lane_count: usize,
    summary: String,
    entry: Arc<Mutex<RouteEntry>>,
    episodes: Vec<EpisodeInfo>,
    num_envs: usize,
}

struct Call {
    corner: Corner,
    horizon: u32,
    members: Vec<Member>,
    episodes: Vec<EpisodeInfo>,
    inputs: Result<Inputs>,
}

pub(super) struct Plan {
    results: Vec<Option<Result<PredictFrames>>>,
    spec_less: Vec<SpecLess>,
    calls: Vec<Call>,
    parallel: bool,
    adapter_ns: u64,
}

struct SpecLess {
    index: usize,
    observation: ModelObservation,
    horizon: u32,
    /// May share one batched corner call with other groups.
    fused: bool,
}

enum Staged {
    SpecLess(ModelObservation, u32),
    Routed(
        Result<(Vec<Value>, Arc<RouteConfig>)>,
        Vec<EpisodeInfo>,
        Arc<Mutex<RouteEntry>>,
        usize,
    ),
}

struct Assembled {
    index: usize,
    inputs: Vec<Value>,
    episodes: Vec<EpisodeInfo>,
    entry: Arc<Mutex<RouteEntry>>,
    config: Arc<RouteConfig>,
    num_envs: usize,
}

impl EnginePreprocess {
    fn lane(&self, env_id: &str) -> GroupLane {
        let entry = self
            .routes
            .lock()
            .expect("routes map poisoned")
            .get(env_id)
            .cloned();
        match entry {
            Some(entry) => GroupLane::Routed { entry },
            None => GroupLane::SpecLess {
                horizon: self
                    .spec_less_horizons
                    .lock()
                    .expect("spec-less horizons poisoned")
                    .get(env_id)
                    .copied()
                    .unwrap_or(1),
            },
        }
    }

    fn plan(&self, lanes: Vec<GroupLane>, observations: Vec<ModelObservation>) -> Plan {
        let fused = self.fuses && observations.len() > 1;
        let parallel = fused && assembles_in_parallel(&lanes);
        let adapter_ns = AtomicU64::new(0);
        let stage = |(lane, observation): (GroupLane, ModelObservation), ns: &AtomicU64| match lane
        {
            GroupLane::SpecLess { horizon } => Staged::SpecLess(observation, horizon),
            GroupLane::Routed { entry } => {
                let assembled = {
                    let mut guard = entry.lock().expect("route entry poisoned");
                    assemble_route_inputs(&mut guard, &observation, ns)
                        .map(|inputs| (inputs, Arc::clone(&guard.config)))
                };
                Staged::Routed(
                    assembled,
                    observation.route.episodes,
                    entry,
                    observation.num_envs,
                )
            }
        };
        let staged: Vec<_> = if parallel {
            charge_wall(&adapter_ns, |ns| {
                lanes
                    .into_par_iter()
                    .zip(observations.into_par_iter())
                    .map(|pair| stage(pair, ns))
                    .collect()
            })
        } else {
            lanes
                .into_iter()
                .zip(observations)
                .map(|pair| stage(pair, &adapter_ns))
                .collect()
        };

        let mut results: Vec<Option<Result<PredictFrames>>> = Vec::with_capacity(staged.len());
        let mut spec_less = Vec::new();
        let mut assembled = Vec::new();
        for (index, staged) in staged.into_iter().enumerate() {
            results.push(None);
            match staged {
                Staged::SpecLess(observation, horizon) => {
                    spec_less.push(SpecLess {
                        index,
                        fused: fused && fuses_spec_less(&observation),
                        observation,
                        horizon,
                    });
                }
                Staged::Routed(Ok((inputs, config)), episodes, entry, num_envs) => {
                    assembled.push(Assembled {
                        index,
                        inputs,
                        episodes,
                        entry,
                        config,
                        num_envs,
                    });
                }
                Staged::Routed(Err(error), ..) => results[index] = Some(Err(error)),
            }
        }

        let mut calls = Vec::new();
        if fused {
            let mut buckets: BTreeMap<u32, Vec<Assembled>> = BTreeMap::new();
            for group in assembled {
                buckets
                    .entry(group.config.execution_horizon.max(1))
                    .or_default()
                    .push(group);
            }
            for (horizon, groups) in buckets {
                if bucket_fuses(self.predict.as_ref(), horizon) {
                    calls.push(self.call(horizon, groups));
                } else {
                    calls.extend(
                        groups
                            .into_iter()
                            .map(|group| self.call(horizon, vec![group])),
                    );
                }
            }
        } else {
            calls.extend(assembled.into_iter().map(|group| {
                let horizon = group.config.execution_horizon;
                self.call(horizon, vec![group])
            }));
        }
        Plan {
            results,
            spec_less,
            calls,
            parallel,
            adapter_ns: adapter_ns.into_inner(),
        }
    }

    fn call(&self, horizon: u32, groups: Vec<Assembled>) -> Call {
        let mut inputs = Vec::new();
        let mut episodes = Vec::new();
        let members = groups
            .into_iter()
            .map(|group| {
                let member = Member {
                    index: group.index,
                    lane_count: group.inputs.len(),
                    summary: inputs_summary(&group.inputs),
                    entry: group.entry,
                    episodes: group.episodes.clone(),
                    num_envs: group.num_envs,
                };
                inputs.extend(group.inputs);
                episodes.extend(group.episodes);
                member
            })
            .collect::<Vec<_>>();
        let num_envs = if let [only] = members.as_slice() {
            only.num_envs
        } else {
            inputs.len()
        };
        let corner = corner_for(self.predict.as_ref(), horizon);
        let inputs = preprocess_corner(&self.predict, corner, inputs, &episodes, num_envs);
        Call {
            corner,
            horizon,
            members,
            episodes,
            inputs,
        }
    }
}

#[async_trait]
impl ModelPreprocess for EnginePreprocess {
    async fn preprocess(&self, observations: Vec<ModelObservation>) -> PreprocessedBatch {
        let groups = observations.len();
        let lanes: Vec<GroupLane> = observations
            .iter()
            .map(|observation| self.lane(&observation.route.env_id))
            .collect();
        let stage = Self {
            predict: Arc::clone(&self.predict),
            routes: Arc::clone(&self.routes),
            spec_less_horizons: Arc::clone(&self.spec_less_horizons),
            fuses: self.fuses,
        };
        let planned = crate::warnings::blocking(move || stage.plan(lanes, observations)).await;
        PreprocessedBatch::new(groups, planned)
    }
}

pub(super) fn forward(
    plan: Result<Plan>,
    groups: usize,
    predict: &Arc<dyn PredictFn>,
    adapter_ns: &AtomicU64,
    short_chunk_warned: &ShortChunkWarned,
) -> Vec<Result<PredictFrames>> {
    let Plan {
        mut results,
        spec_less,
        calls,
        parallel,
        adapter_ns: assembled_ns,
    } = match plan {
        Ok(plan) => plan,
        Err(error) => return (0..groups).map(|_| Err(error.clone())).collect(),
    };
    adapter_ns.fetch_add(assembled_ns, Ordering::Relaxed);
    let mut fused_indices = Vec::new();
    let mut fused = Vec::new();
    for group in spec_less {
        if group.fused {
            fused_indices.push(group.index);
            fused.push((group.observation, group.horizon));
        } else {
            results[group.index] =
                Some(predict.predict_spec_less_chunked(group.observation, group.horizon));
        }
    }
    if !fused.is_empty() {
        let served = predict.predict_spec_less_grouped(fused);
        if served.len() == fused_indices.len() {
            for (index, outcome) in fused_indices.into_iter().zip(served) {
                results[index] = Some(outcome);
            }
        }
    }
    for call in calls {
        let lanes: usize = call.members.iter().map(|m| m.lane_count).sum();
        let num_envs = if let [only] = call.members.as_slice() {
            only.num_envs
        } else {
            lanes
        };
        let called = call.inputs.and_then(|inputs| {
            call_corner(
                predict,
                call.corner,
                inputs,
                &call.episodes,
                call.horizon,
                num_envs,
                short_chunk_warned,
            )
        });
        match called {
            Ok(frames) => {
                let mut frames = frames.into_iter();
                let split: Vec<(Member, Vec<Vec<Value>>)> = call
                    .members
                    .into_iter()
                    .map(|member| {
                        let mine = frames.by_ref().take(member.lane_count).collect();
                        (member, mine)
                    })
                    .collect();
                let finish = |(member, mine): (Member, Vec<Vec<Value>>), ns: &AtomicU64| {
                    let result = finish_route_frames(
                        &member.entry,
                        mine,
                        &member.episodes,
                        member.num_envs,
                        ns,
                    );
                    (member.index, result)
                };
                let finished: Vec<(usize, Result<PredictFrames>)> = if parallel && split.len() > 1 {
                    charge_wall(adapter_ns, |ns| {
                        split.into_par_iter().map(|pair| finish(pair, ns)).collect()
                    })
                } else {
                    split
                        .into_iter()
                        .map(|pair| finish(pair, adapter_ns))
                        .collect()
                };
                for (index, result) in finished {
                    results[index] = Some(result);
                }
            }
            Err(error) => {
                for member in call.members {
                    results[member.index] =
                        Some(Err(annotate_predict_error(error.clone(), &member.summary)));
                }
            }
        }
    }
    results
        .into_iter()
        .map(|result| {
            result.unwrap_or_else(|| {
                Err(Error::Internal(
                    "grouped predict left a preprocessed group unserved".to_string(),
                ))
            })
        })
        .collect()
}

pub(super) fn take_plan(preprocessed: PreprocessedBatch) -> (usize, Result<Plan>) {
    let groups = preprocessed.groups();
    let plan = preprocessed.downcast::<Result<Plan>>().unwrap_or_else(|_| {
        Err(Error::Internal(
            "a predict was preprocessed by another model".to_string(),
        ))
    });
    (groups, plan)
}
