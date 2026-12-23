//! Episode lifecycle: fanning out starts, building completions (env-ended and
//! capped), minting episode ids, and evicting ended episodes' model state.

use std::collections::HashSet;
use std::sync::Mutex;
use std::time::Duration;

use rlmesh_spaces::{MetaMap, MetaValue};
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use super::model_calls::evict;
use super::telemetry::{SRC_RESET_ADAPTER, lock_agg};
use super::{Group, PredictState, RuntimeDriver, RuntimeEnv, RuntimeEnvStep};
use crate::model::handler::ModelHandler;
use crate::run::runtime::hooks::{EpisodeCompletedEvent, EpisodeStartedEvent, RuntimeEnvContext};
use crate::run::runtime::state::{RouteState, StartedEpisode};
use crate::run::runtime::telemetry::{Aggregator, Sample, metrics};

fn success_from_final_info(keys: &[String], final_info: Option<&MetaMap>) -> Option<bool> {
    let entries = final_info?;
    keys.iter().find_map(|key| match entries.get(key)? {
        MetaValue::Bool(value) => Some(*value),
        MetaValue::Int(value) => Some(*value != 0),
        MetaValue::Float(value) => Some(*value != 0.0),
        _ => None,
    })
}
impl<E, M> RuntimeDriver<E, M>
where
    E: RuntimeEnv + Clone + 'static,
    M: ModelHandler,
{
    pub(super) async fn invoke_started_episodes(
        &mut self,
        state: &RouteState,
        context: &RuntimeEnvContext,
        episodes: Vec<StartedEpisode>,
    ) -> Vec<EpisodeStartedEvent> {
        let mut instruction_starts = Vec::new();
        for episode in episodes {
            if state.is_surplus(&episode.episode_id) {
                continue;
            }
            let record = &episode.record;
            let event = EpisodeStartedEvent {
                session_id: state.session_id().to_string(),
                route: context.clone(),
                episode_id: episode.episode_id.clone(),
                episode_record_id: record.record_id.clone(),
                episode_index: record.index,
                env_index: record.env_index,
                started_from_auto_reset: record.started_from_auto_reset,
                seed: state.seed_for_episode(&episode.episode_id),
                trial_index: state.trial_for_episode(&episode.episode_id),
            };
            if self.renders.is_some() && !self.hooks.wants_renders(&event) {
                self.unwanted_renders.insert(event.episode_id.clone());
            }
            if self.instruction_leaf.is_some() {
                instruction_starts.push(event.clone());
            }
            fan_out_event!(self, episode_started, event);
        }
        instruction_starts
    }

    pub(super) fn env_completions(
        &self,
        state: &RouteState,
        group: &Group<E>,
        response: &RuntimeEnvStep,
    ) -> Vec<CompletedEpisode> {
        let width = group.lanes.len();
        state
            .slots_at(&group.positions)
            .into_iter()
            .zip(&group.lanes)
            .enumerate()
            .filter_map(|(lane, (slot, env_index))| {
                let terminated = response.terminated.get(lane).copied().unwrap_or(false);
                let truncated = response.truncated.get(lane).copied().unwrap_or(false);
                if !(terminated || truncated) || group.pending_roll.contains(env_index) {
                    return None;
                }
                let episode = slot.episode.as_ref()?;
                Some(CompletedEpisode {
                    episode_id: episode.episode_id.clone(),
                    env_index: *env_index,
                    step_count: slot.step,
                    cumulative_reward: slot.cumulative_reward,
                    terminated,
                    truncated,
                    duration: slot.started_at.elapsed(),
                    final_info: lane_final_info(response.infos.as_ref(), lane, width),
                })
            })
            .collect()
    }

    /// The step the driver truncates an episode at: `max_episode_steps`, else the default bound
    /// when the driver owns resets.
    pub(super) fn episode_step_cap(&self) -> Option<i64> {
        self.spec.max_episode_steps.or_else(|| {
            self.driver_owns_resets()
                .then_some(self.spec.driver_defaults.default_max_episode_steps)
        })
    }

    pub(super) fn capped_completions(
        &self,
        state: &RouteState,
        positions: &[usize],
        env_completed: &[CompletedEpisode],
        infos: Option<&MetaMap>,
        ended: Option<&[bool]>,
    ) -> Vec<CompletedEpisode> {
        let (step_cap, time_cap) = match ended {
            Some(_) => (None, None),
            None => (self.episode_step_cap(), self.spec.max_episode_seconds),
        };
        if step_cap.is_none() && time_cap.is_none() && ended.is_none() {
            return Vec::new();
        }
        let env_done: Vec<u32> = env_completed
            .iter()
            .map(|metadata| metadata.env_index)
            .collect();
        state
            .slots_at(positions)
            .into_iter()
            .enumerate()
            .filter_map(|(lane, slot)| {
                let episode = slot.episode.as_ref()?;
                let env_index = u32::try_from(slot.env_index).ok()?;
                if env_done.contains(&env_index) {
                    return None;
                }
                let steps_capped = step_cap.is_some_and(|cap| slot.step >= cap);
                let time_capped =
                    time_cap.is_some_and(|cap| slot.started_at.elapsed().as_secs_f64() >= cap);
                let forced = ended.is_some_and(|lanes| lanes.get(lane).copied().unwrap_or(false));
                (forced || steps_capped || time_capped).then(|| CompletedEpisode {
                    episode_id: episode.episode_id.clone(),
                    env_index,
                    step_count: slot.step,
                    cumulative_reward: slot.cumulative_reward,
                    terminated: false,
                    truncated: true,
                    duration: slot.started_at.elapsed(),
                    final_info: lane_final_info(infos, lane, positions.len()),
                })
            })
            .collect()
    }

    pub(super) fn complete_episodes(
        &self,
        state: &mut RouteState,
        context: &RuntimeEnvContext,
        episodes: &[CompletedEpisode],
    ) -> Vec<EpisodeCompletedEvent> {
        let mut events = Vec::with_capacity(episodes.len());
        for completed in episodes {
            if state.is_surplus(&completed.episode_id) {
                continue;
            }
            let (predict_ms, step_ms) = state.slot_timings_ms(completed.env_index);
            let record = state.complete_episode(&completed.episode_id);
            let episode_record_id = record
                .as_ref()
                .map(|record| record.record_id.clone())
                .unwrap_or_default();
            let env_index = i32::try_from(completed.env_index).unwrap_or(i32::MAX);
            let seed = state.seed_for_episode(&completed.episode_id);
            let trial_index = state.trial_for_episode(&completed.episode_id);
            if self.spec.max_episodes.is_some() {
                state.record_episode_summary(crate::run::runtime::spec::EpisodeSummary {
                    episode_index: record.as_ref().map_or(0, |record| record.index),
                    env_index,
                    seed,
                    trial_index,
                    step_count: completed.step_count,
                    cumulative_reward: completed.cumulative_reward,
                    terminated: completed.terminated,
                    truncated: completed.truncated,
                    duration_ms: completed.duration.as_millis() as i64,
                    success: success_from_final_info(
                        &self.spec.driver_defaults.success_info_keys,
                        completed.final_info.as_ref(),
                    ),
                    predict_ms,
                    step_ms,
                });
            }
            events.push(EpisodeCompletedEvent {
                session_id: state.session_id().to_string(),
                route: context.clone(),
                episode_id: completed.episode_id.clone(),
                episode_record_id,
                episode_index: record.as_ref().map_or(0, |record| record.index),
                env_index,
                step_count: completed.step_count,
                cumulative_reward: completed.cumulative_reward,
                terminated: completed.terminated,
                truncated: completed.truncated,
                duration_ms: completed.duration.as_millis() as i64,
                success: success_from_final_info(
                    &self.spec.driver_defaults.success_info_keys,
                    completed.final_info.as_ref(),
                ),
                final_info: completed.final_info.clone(),
                seed,
                trial_index,
                predict_ms,
                step_ms,
            });
        }
        events
    }

    pub(super) async fn fan_out_completions(&self, events: Vec<EpisodeCompletedEvent>) {
        for event in events {
            fan_out_event!(self, episode_completed, event);
        }
    }

    pub(super) fn queue_evictions(
        &mut self,
        gid: usize,
        group: &Group<E>,
        state: &mut RouteState,
        env_indices: impl Iterator<Item = u32>,
    ) {
        let ids = env_indices.filter_map(|env_index| state.end_episode_at(env_index));
        if matches!(group.predict, PredictState::InFlight) {
            self.held_evictions.extend(ids.map(|id| (gid, id)));
        } else {
            self.pending_evictions.extend(ids);
        }
    }

    pub(super) async fn flush_evictions(
        &mut self,
        state: &mut RouteState,
        telemetry: &Mutex<Aggregator>,
        cancellation: Option<&CancellationToken>,
        deadline: Duration,
    ) {
        if self.pending_evictions.is_empty() {
            return;
        }
        let episode_ids = std::mem::take(&mut self.pending_evictions);
        let episodes = episode_ids.len();
        let evicted = evict(&self.model, state.env_id().to_string(), episode_ids);
        let cancelled = async {
            match cancellation {
                Some(cancellation) => cancellation.cancelled().await,
                None => std::future::pending().await,
            }
        };
        let started = Instant::now();
        tokio::select! {
            biased;
            () = cancelled => {
                tracing::warn!(episodes, "model reset_adapter (evict) abandoned: route cancelled");
            }
            result = tokio::time::timeout(deadline, evicted) => match result {
                Ok(result) => {
                    lock_agg(telemetry).record(Sample::dur(
                        SRC_RESET_ADAPTER,
                        metrics::RPC_TOTAL,
                        started.elapsed(),
                    ));
                    if let Err(err) = result {
                        tracing::warn!("model reset_adapter (evict) failed: {err}");
                    }
                }
                Err(_) => tracing::warn!(
                    episodes,
                    timeout_ms = deadline.as_millis(),
                    "model reset_adapter (evict) timed out; abandoning"
                ),
            }
        }
    }
}

fn mint_episode_id() -> String {
    uuid::Uuid::now_v7().to_string()
}

pub(super) fn mint_episode_ids(count: usize) -> Vec<String> {
    (0..count).map(|_| mint_episode_id()).collect()
}

pub(super) fn episode_ids_with_roll(
    mut ids: Vec<String>,
    lanes: &[u32],
    pending_roll: &HashSet<u32>,
) -> Vec<String> {
    for (id, lane) in ids.iter_mut().zip(lanes) {
        if pending_roll.contains(lane) {
            *id = mint_episode_id();
        }
    }
    ids
}

/// A lane's finished episode, as the driver accounts for it.
pub(super) struct CompletedEpisode {
    pub(super) episode_id: String,
    pub(super) env_index: u32,
    pub(super) step_count: i64,
    pub(super) cumulative_reward: f64,
    pub(super) terminated: bool,
    pub(super) truncated: bool,
    pub(super) duration: std::time::Duration,
    pub(super) final_info: Option<MetaMap>,
}

/// A completing lane's final info from a step's `infos`, `lane` being its
/// position among the `width` lanes the step covered.
fn lane_final_info(info: Option<&MetaMap>, lane: usize, width: usize) -> Option<MetaMap> {
    let info = info?;
    let Some(final_info) = info.get("final_info") else {
        if width == 1 {
            return Some(info.clone());
        }
        let sliced = vector_info_lane(info, lane, width, false);
        return (!sliced.is_empty()).then_some(sliced);
    };
    let is_present = match info.get("_final_info") {
        Some(mask) => meta_bool_at(mask, lane).unwrap_or(false),
        None => width == 1,
    };
    if !is_present {
        return None;
    }
    match final_info {
        MetaValue::Map(map) => Some(map.clone()),
        MetaValue::List(items) => match items.get(lane)? {
            MetaValue::Map(map) => Some(map.clone()),
            _ => None,
        },
        _ => None,
    }
}

/// `info` as the lane at position `lane` of the `width` lanes it covers has it: its own entries,
/// and whatever is not one entry per lane.
pub(crate) fn lane_info(info: &MetaMap, lane: usize, width: usize) -> MetaMap {
    match width {
        0 | 1 => info.clone(),
        _ => vector_info_lane(info, lane, width, true),
    }
}

/// The lane's entries of `info`, with the values all lanes share when `shared`.
fn vector_info_lane(info: &MetaMap, lane: usize, width: usize, shared: bool) -> MetaMap {
    let masks = |value: &MetaValue| !shared || is_mask(value, width);
    info.iter()
        .filter(|(key, value)| {
            !key.strip_prefix('_')
                .is_some_and(|masked| info.contains_key(masked) && masks(value))
        })
        .filter(|(key, _)| {
            info.get(&format!("_{key}"))
                .filter(|mask| masks(mask))
                .is_none_or(|mask| meta_bool_at(mask, lane) == Some(true))
        })
        .filter_map(|(key, value)| {
            let lane_value = match value {
                MetaValue::Map(map) => MetaValue::Map(vector_info_lane(map, lane, width, shared)),
                MetaValue::List(items) if items.len() == width => items[lane].clone(),
                value if shared => value.clone(),
                _ => return None,
            };
            Some((key.clone(), lane_value))
        })
        .collect()
}

fn is_mask(value: &MetaValue, width: usize) -> bool {
    matches!(value, MetaValue::List(items)
        if items.len() == width && items.iter().all(|item| matches!(item, MetaValue::Bool(_))))
}

fn meta_bool_at(value: &MetaValue, lane: usize) -> Option<bool> {
    match value {
        MetaValue::List(items) => match items.get(lane)? {
            MetaValue::Bool(flag) => Some(*flag),
            _ => None,
        },
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::{lane_final_info, lane_info, success_from_final_info};
    use rlmesh_spaces::{MetaMap, MetaValue};

    fn keys() -> Vec<String> {
        crate::editions::DriverDefaults::unpublished().success_info_keys
    }

    fn info(entries: &[(&str, MetaValue)]) -> MetaMap {
        entries
            .iter()
            .map(|(key, value)| (key.to_string(), value.clone()))
            .collect()
    }

    #[test]
    fn success_skips_keys_whose_kind_carries_no_outcome() {
        let skipped = info(&[
            ("is_success", MetaValue::String("False".into())),
            ("success", MetaValue::Null),
            ("task_success", MetaValue::Int(1)),
        ]);
        assert_eq!(success_from_final_info(&keys(), Some(&skipped)), Some(true));

        let undecided = info(&[("is_success", MetaValue::String("True".into()))]);
        assert_eq!(success_from_final_info(&keys(), Some(&undecided)), None);
        assert_eq!(success_from_final_info(&keys(), None), None);
    }

    #[test]
    fn success_takes_the_first_deciding_key_by_priority() {
        let both = info(&[
            ("is_success", MetaValue::Float(0.0)),
            ("success", MetaValue::Bool(true)),
        ]);
        assert_eq!(success_from_final_info(&keys(), Some(&both)), Some(false));
    }

    #[test]
    fn lane_final_info_reads_each_gymnasium_info_layout() {
        use MetaValue::{Bool, List, Map};
        let success = |flag: bool| info(&[("is_success", Bool(flag))]);

        let scalar = success(false);
        assert_eq!(lane_final_info(Some(&scalar), 0, 1), Some(success(false)));
        assert_eq!(lane_final_info(None, 0, 2), None);

        let explicit = info(&[
            (
                "final_info",
                List(vec![Map(success(true)), Map(MetaMap::default())]),
            ),
            ("_final_info", List(vec![Bool(true), Bool(false)])),
        ]);
        assert_eq!(lane_final_info(Some(&explicit), 0, 2), Some(success(true)));
        assert_eq!(lane_final_info(Some(&explicit), 1, 2), None);

        let unmasked = info(&[("is_success", List(vec![Bool(false), Bool(true)]))]);
        assert_eq!(lane_final_info(Some(&unmasked), 1, 2), Some(success(true)));

        let masked_out = info(&[
            ("is_success", List(vec![Bool(true), Bool(false)])),
            ("_is_success", List(vec![Bool(true), Bool(false)])),
        ]);
        assert_eq!(lane_final_info(Some(&masked_out), 1, 2), None);
    }

    #[test]
    fn a_lane_s_info_is_its_own_entries_and_what_all_lanes_share() {
        use MetaValue::{Bool, Float, Int, List, Map, String};
        let step = info(&[
            ("tick", List(vec![Int(4), Int(7)])),
            (
                "scores",
                Map(info(&[
                    ("grip", List(vec![Float(0.5), Float(0.0)])),
                    ("_grip", List(vec![Bool(true), Bool(false)])),
                    ("unit", String("newton".into())),
                ])),
            ),
            ("_scores", List(vec![Bool(true), Bool(true)])),
            (
                "tool",
                List(vec![List(vec![Int(1), Int(2)]), List(vec![Int(3), Int(4)])]),
            ),
            ("limits", List(vec![Int(1), Int(2), Int(3)])),
            ("success", Bool(true)),
            ("_success", Int(3)),
        ]);
        let own = |tick, tool, scores: &[(&str, MetaValue)]| {
            info(&[
                ("tick", Int(tick)),
                ("scores", Map(info(scores))),
                ("tool", List(tool)),
                ("limits", List(vec![Int(1), Int(2), Int(3)])),
                ("success", Bool(true)),
                ("_success", Int(3)),
            ])
        };
        let unit = ("unit", String("newton".into()));
        let first = own(
            4,
            vec![Int(1), Int(2)],
            &[("grip", Float(0.5)), unit.clone()],
        );
        assert_eq!(lane_info(&step, 0, 2), first);
        assert_eq!(
            lane_info(&step, 1, 2),
            own(7, vec![Int(3), Int(4)], &[unit])
        );
        assert_eq!(lane_info(&step, 0, 1), step);

        let result = lane_final_info(Some(&step), 0, 2);
        assert_eq!(success_from_final_info(&keys(), result.as_ref()), None);
    }
}
