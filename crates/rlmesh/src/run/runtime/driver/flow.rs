//! Ending episodes and the route as an observer's [`Flow`] asks.

use rlmesh_spaces::MetaMap;
use tokio::task::JoinSet;

use super::lifecycle::CompletedEpisode;
use super::{EnvOutcome, EnvPhase, Group, PredictState, RuntimeDriver, RuntimeEnv};
use crate::model::handler::ModelHandler;
use crate::run::Flow;
use crate::run::runtime::state::RouteState;

/// The lanes of a group whose running episode an observer ended, and whether it stopped the
/// route.
pub(super) struct HookEnded {
    pub(super) lanes: Vec<bool>,
    pub(super) stop: bool,
}

impl<E, M> RuntimeDriver<E, M>
where
    E: RuntimeEnv + Clone + 'static,
    M: ModelHandler,
{
    pub(super) fn stop_asked(&self) -> bool {
        matches!(self.hooks.directive(None), Flow::Stop(_))
    }

    /// What the observer asks for the group's running episodes, other than those in `done`;
    /// `None` when it asks to carry on. An env that issues its own resets cannot end one
    /// episode, so there only a stop counts.
    pub(super) fn hook_flow(
        &self,
        state: &RouteState,
        group: &Group<E>,
        done: &[CompletedEpisode],
    ) -> Option<HookEnded> {
        let mut stop = self.stop_asked();
        if !stop && !self.driver_owns_resets() {
            return None;
        }
        let lanes: Vec<bool> = state
            .slots_at(&group.positions)
            .into_iter()
            .map(|slot| {
                let Some(episode) = slot.episode.as_ref() else {
                    return false;
                };
                let rolling = u32::try_from(slot.env_index)
                    .is_ok_and(|lane| group.pending_roll.contains(&lane));
                if rolling
                    || state.is_surplus(&episode.episode_id)
                    || done
                        .iter()
                        .any(|ended| ended.episode_id == episode.episode_id)
                {
                    return false;
                }
                match self.hooks.directive(Some(&episode.episode_id)) {
                    Flow::Continue => false,
                    flow => {
                        stop |= matches!(flow, Flow::Stop(_));
                        true
                    }
                }
            })
            .collect();
        (stop || lanes.contains(&true)).then_some(HookEnded { lanes, stop })
    }

    /// Ends the lanes an observer ended before the group's next step, truncated, then resets
    /// the group or, on a stop, leaves it idle.
    pub(super) async fn end_by_hooks(
        &mut self,
        gid: usize,
        groups: &mut [Group<E>],
        state: &mut RouteState,
        env_ops: &mut JoinSet<EnvOutcome<E>>,
        ended: HookEnded,
        infos: Option<&MetaMap>,
    ) {
        let positions = groups[gid].positions.clone();
        let context = state.group_context(&positions, groups[gid].lane_group);
        let completed = self.capped_completions(state, &positions, &[], infos, Some(&ended.lanes));
        let completions = self.complete_episodes(state, &context, &completed);
        let pending = std::mem::take(&mut groups[gid].pending_completed);
        self.fan_out_completions(pending).await;
        self.fan_out_completions(completions).await;
        let rolled = std::mem::take(&mut groups[gid].pending_roll);
        let lanes: Vec<u32> = completed
            .iter()
            .map(|ended| ended.env_index)
            .chain(rolled)
            .collect();
        let group = &mut groups[gid];
        group.replay.clear();
        for lane in &mut group.per_lane {
            lane.replay.clear();
        }
        group.predict = match std::mem::replace(&mut group.predict, PredictState::None) {
            PredictState::InFlight { .. } => PredictState::InFlight { stale: true },
            _ => PredictState::None,
        };
        self.queue_evictions(gid, &groups[gid], state, lanes.into_iter());
        if ended.stop || self.stop_asked() {
            groups[gid].phase = EnvPhase::Idle;
            groups[gid].predict = PredictState::None;
        } else {
            self.begin_reset(gid, groups, state, env_ops, false);
        }
    }
}
