//! Observations: building each group's predict request, the observation and
//! instruction transforms, and observation-history rows.

use std::sync::{Arc, Mutex};

use bytes::Bytes;
use tokio::time::Instant;

use rlmesh_protocol::chunk_schedule::{LaneChunks, ScheduleProblem};

use super::telemetry::{SRC_TRANSFORM_OBS, lock_agg, record_history_rows, record_transform};
use super::{
    EnvPhase, Group, HISTORY_BACKLOG_CAP, PredictState, RuntimeDriver, RuntimeEnv, RuntimeError,
};
use crate::model::handler::ModelHandler;
use crate::model::types::{HistoryFrame, ModelObservation};
use crate::run::runtime::hooks::{HookError, ObservationEmittedEvent, RuntimeEnvContext};
use crate::run::runtime::state::{RequestPhase, RouteSnapshot, RouteState};
use crate::run::runtime::telemetry::Aggregator;

impl<E, M> RuntimeDriver<E, M>
where
    E: RuntimeEnv + Clone + 'static,
    M: ModelHandler,
{
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn observe(
        &mut self,
        gid: usize,
        groups: &mut [Group<E>],
        state: &mut RouteState,
        telemetry: &Arc<Mutex<Aggregator>>,
        observation: Option<Vec<Bytes>>,
        infos: Option<rlmesh_spaces::MetaMap>,
        phase: RequestPhase,
        is_reset: bool,
        renders: Vec<(u32, Bytes)>,
    ) -> Result<(), RuntimeError> {
        let positions = groups[gid].positions.clone();
        let context = state.group_context(&positions, groups[gid].lane_group);
        if let Some(leaves) = &observation {
            groups[gid].obs_bytes = super::telemetry::leaf_bytes(leaves);
        }
        let mut event = self.observation_event(
            state,
            context,
            state.snapshot_at(&positions),
            is_reset,
            observation,
            infos,
            groups[gid].width(),
        );
        event.renders = renders;
        let started = Instant::now();
        self.transform_instruction(&mut groups[gid], &mut event)
            .await?;
        let transformed = self
            .hooks
            .transform_observation(&event)
            .await
            .map_err(|err| transform_failed("transform_observation", err))?;
        if let Some(observation) = transformed {
            let raw = event.observation.replace(observation);
            event
                .raw_observation
                .get_or_insert_with(|| raw.unwrap_or_default());
        }
        if event.raw_observation.is_some() {
            record_transform(
                &mut lock_agg(telemetry),
                SRC_TRANSFORM_OBS,
                started.elapsed(),
            );
        }
        let mut msg =
            state.predict_request_at(&positions, event.observation.clone(), phase, &self.contract);
        fan_out_event!(self, observation_emitted, event);

        let group = &mut groups[gid];
        if self.deliver_history {
            msg.step = Some(group.steps);
            let frame = HistoryFrame {
                observation: msg.observation.clone(),
                episodes: msg.route.episodes.clone(),
                step: group.steps,
            };
            if group.per_lane.is_empty() {
                if group.history.len() >= HISTORY_BACKLOG_CAP {
                    return Err(backlog_error(state, group.history.len()));
                }
                group.history.push(frame);
            } else {
                let frame = Arc::new(frame);
                for lane in &mut group.per_lane {
                    if lane.history.len() >= HISTORY_BACKLOG_CAP {
                        return Err(backlog_error(state, lane.history.len()));
                    }
                    lane.history.push(Arc::clone(&frame));
                }
            }
        }
        group.obs_msg = Some(msg);
        group.phase = EnvPhase::Ready;
        Ok(())
    }

    /// Asks for the group's next chunk when its schedule says the predict is due, computed from
    /// the newest observation.
    pub(super) fn plan_group(
        &self,
        group: &mut Group<E>,
        telemetry: &Arc<Mutex<Aggregator>>,
    ) -> Result<(), RuntimeError> {
        if !matches!(group.predict, PredictState::None) || !group.chunks.due() {
            return Ok(());
        }
        self.check_spent(&group.chunks)?;
        if let Some(msg) = self.latest_request(group, telemetry) {
            group.chunks.issue();
            group.predict = PredictState::Wanted(msg);
        }
        Ok(())
    }

    fn check_spent(&self, chunks: &LaneChunks) -> Result<(), RuntimeError> {
        let Some(returned) = chunks.spent() else {
            return Ok(());
        };
        let latency = self.schedule.latency();
        let spent = ScheduleProblem::ChunkSpent { returned, latency };
        let time = self.clock.as_ref().and_then(|clock| clock.latency_time());
        Err(RuntimeError::InvalidSpec(match time {
            Some(time) => format!("{spent} (latency={latency} ticks is {time})"),
            None => spent.to_string(),
        }))
    }

    /// Asks for the next chunk of every lane whose schedule says its predict is due, computed from
    /// the newest observation. True when a lane is due while the group's predict is busy: the
    /// group holds its step until that predict lands, so the lane's chunk is still computed from
    /// this observation.
    pub(super) fn plan_lanes(
        &self,
        group: &mut Group<E>,
        telemetry: &Arc<Mutex<Aggregator>>,
    ) -> Result<bool, RuntimeError> {
        let in_phase = self.in_phase(group);
        let due: Vec<usize> = (0..group.width())
            .filter(|&lane| {
                group.per_lane[lane].chunks.due()
                    && !(in_phase && group.pending_roll.contains(&group.lanes[lane]))
            })
            .collect();
        if due.is_empty() {
            return Ok(false);
        }
        if !matches!(group.predict, PredictState::None) {
            return Ok(true);
        }
        let Some(msg) = group.obs_msg.clone() else {
            return Ok(false);
        };
        for &lane in &due {
            let lane = &mut group.per_lane[lane];
            self.check_spent(&lane.chunks)?;
            if lane.history.last().map(|row| row.step) == msg.step {
                lane.history.pop();
            }
        }
        let request = self.lane_request(group, msg, &due)?;
        record_history_rows(telemetry, &request);
        for &lane in &due {
            group.per_lane[lane].chunks.issue();
        }
        group.predict = PredictState::Wanted(request);
        group.predict_lanes = due;
        Ok(false)
    }

    fn lane_request(
        &self,
        group: &mut Group<E>,
        msg: ModelObservation,
        lanes: &[usize],
    ) -> Result<ModelObservation, RuntimeError> {
        let width = group.width();
        let pending: Vec<(usize, Arc<HistoryFrame>)> = lanes
            .iter()
            .flat_map(|&lane| {
                std::mem::take(&mut group.per_lane[lane].history)
                    .into_iter()
                    .map(move |frame| (lane, frame))
            })
            .collect();
        let mut steps: Vec<i64> = pending.iter().map(|(_, frame)| frame.step).collect();
        steps.sort_unstable();
        steps.dedup();
        let history = steps
            .into_iter()
            .map(|step| {
                let at_step = || pending.iter().filter(|(_, frame)| frame.step == step);
                let rows: Vec<usize> = at_step().map(|(lane, _)| *lane).collect();
                let (_, frame) = at_step().next().expect("a pending step has its frame");
                if rows.len() == width {
                    return Ok(HistoryFrame::clone(frame));
                }
                Ok(HistoryFrame {
                    observation: frame
                        .observation
                        .as_deref()
                        .map(|leaves| self.observation_rows(leaves, width, &rows))
                        .transpose()?,
                    episodes: rows
                        .iter()
                        .map(|&row| frame.episodes[row].clone())
                        .collect(),
                    step,
                })
            })
            .collect::<Result<Vec<_>, RuntimeError>>()?;
        let mut request = if lanes.len() == width {
            msg
        } else {
            ModelObservation {
                observation: msg
                    .observation
                    .as_deref()
                    .map(|leaves| self.observation_rows(leaves, width, lanes))
                    .transpose()?,
                num_envs: lanes.len(),
                route: crate::model::types::ModelRouteContext {
                    episodes: lanes
                        .iter()
                        .map(|&lane| msg.route.episodes[lane].clone())
                        .collect(),
                    ..msg.route
                },
                ..msg
            }
        };
        request.history = history;
        request.starts = lanes
            .iter()
            .enumerate()
            .filter_map(|(row, &lane)| {
                let start = group.per_lane[lane].cut_start.take()?;
                Some((row as u32, start))
            })
            .collect();
        Ok(request)
    }

    fn observation_rows(
        &self,
        leaves: &[Bytes],
        width: usize,
        rows: &[usize],
    ) -> Result<Vec<Bytes>, RuntimeError> {
        let space = self.contract.observation_space.as_ref().ok_or_else(|| {
            RuntimeError::Protocol("the env contract has no observation space".to_string())
        })?;
        select_rows(leaves, space, width, rows)
            .map_err(|err| RuntimeError::Protocol(format!("lane observation rows: {err}")))
    }

    fn latest_request(
        &self,
        group: &mut Group<E>,
        telemetry: &Arc<Mutex<Aggregator>>,
    ) -> Option<ModelObservation> {
        let mut msg = group.obs_msg.clone()?;
        if self.deliver_history {
            if group.history.last().map(|row| row.step) == msg.step {
                group.history.pop();
            }
            msg.history = std::mem::take(&mut group.history);
            record_history_rows(telemetry, &msg);
        }
        if let Some(start) = group.cut_start.take() {
            msg.starts = (0..msg.num_envs as u32).map(|row| (row, start)).collect();
        }
        Some(msg)
    }

    #[allow(clippy::too_many_arguments)]
    fn observation_event(
        &self,
        state: &RouteState,
        route: RuntimeEnvContext,
        snapshot: RouteSnapshot,
        is_reset: bool,
        observation: Option<Vec<Bytes>>,
        infos: Option<rlmesh_spaces::MetaMap>,
        width: usize,
    ) -> ObservationEmittedEvent {
        ObservationEmittedEvent {
            session_id: state.session_id().to_string(),
            route,
            episode_id: snapshot.episode_id,
            episode_record_id: snapshot.episode_record_id,
            episode_ids: snapshot.episode_ids,
            episode_record_ids: snapshot.episode_record_ids,
            step: snapshot.step,
            env_index: snapshot.env_index,
            is_reset,
            num_envs: width as u32,
            observation_space: Arc::clone(&self.observation_space),
            observation,
            raw_observation: None,
            infos,
            renders: Vec::new(),
        }
    }

    async fn transform_instruction(
        &self,
        group: &mut Group<E>,
        event: &mut ObservationEmittedEvent,
    ) -> Result<(), RuntimeError> {
        let Some((leaf, space)) = &self.instruction_leaf else {
            return Ok(());
        };
        let Some(leaves) = event.observation.as_ref() else {
            return Ok(());
        };
        let width = group.width();
        let decode = |leaves: &[Bytes]| {
            let slab = leaves.get(*leaf..=*leaf).ok_or_else(|| {
                RuntimeError::Protocol(format!("observation has no instruction leaf {leaf}"))
            })?;
            rlmesh_spaces::leaves::decode_leaf_slab(slab, space, width)
                .map_err(|err| RuntimeError::Protocol(format!("instruction leaf: {err}")))
        };
        let mut texts = None;
        for episode in std::mem::take(&mut group.instruction_starts) {
            let Some(lane) = group
                .lanes
                .iter()
                .position(|&lane| i64::from(lane) == i64::from(episode.env_index))
            else {
                continue;
            };
            if texts.is_none() {
                texts = Some(decode(leaves)?);
            }
            let current = match texts.as_ref().and_then(|texts| texts.get(lane)) {
                Some(rlmesh_spaces::SpaceValue::Text(text)) => text.as_str(),
                _ => "",
            };
            group.instructions[lane] = self
                .hooks
                .transform_instruction(&episode, current)
                .await
                .map_err(|err| transform_failed("transform_instruction", err))?
                .map(|text| (episode.episode_id, text));
        }
        let live = |lane: usize| {
            group.instructions[lane]
                .as_ref()
                .filter(|(id, _)| event.episode_ids.get(lane) == Some(id))
                .map(|(_, text)| text.clone())
        };
        if !(0..width).any(|lane| live(lane).is_some()) {
            return Ok(());
        }
        let mut texts = match texts {
            Some(texts) => texts,
            None => decode(leaves)?,
        };
        for (lane, value) in texts.iter_mut().enumerate() {
            if let Some(text) = live(lane) {
                *value = rlmesh_spaces::SpaceValue::Text(text);
            }
        }
        let slab = rlmesh_spaces::leaves::encode_leaf_slab(&texts, space)
            .map_err(|err| RuntimeError::Protocol(format!("instruction leaf: {err}")))?
            .pop()
            .unwrap_or_default();
        let mut rewritten = leaves.clone();
        rewritten[*leaf] = slab;
        event.raw_observation = event.observation.replace(rewritten);
        Ok(())
    }
}

fn backlog_error(state: &RouteState, rows: usize) -> RuntimeError {
    RuntimeError::Protocol(format!(
        "route {} buffered {rows} observation-history rows without a predict: the model \
         endpoint returned a chunk longer than any replan_every a run takes",
        state.env_id(),
    ))
}

pub(super) fn select_rows(
    leaves: &[Bytes],
    space: &rlmesh_spaces::SpaceSpec,
    width: usize,
    rows: &[usize],
) -> Result<Vec<Bytes>, String> {
    let values = rlmesh_spaces::leaves::decode_leaf_slab(leaves, space, width)
        .map_err(|err| err.to_string())?;
    let picked: Vec<rlmesh_spaces::SpaceValue> =
        rows.iter().map(|&row| values[row].clone()).collect();
    rlmesh_spaces::leaves::encode_leaf_slab(&picked, space).map_err(|err| err.to_string())
}

pub(super) fn transform_failed(hook: &str, err: HookError) -> RuntimeError {
    tracing::warn!("runtime hook {hook} failed: {err}");
    RuntimeError::Hook(HookError::Message(format!("{hook}: {err}")))
}

pub(super) fn instruction_leaf(
    contract: &rlmesh_spaces::EnvContract,
) -> Option<(usize, rlmesh_spaces::SpaceSpec)> {
    use crate::adapters::{INSTRUCTION, ObsLeaf, ObsNode};
    use rlmesh_spaces::SpaceKind;
    fn leaves(space: &rlmesh_spaces::SpaceSpec) -> usize {
        rlmesh_spaces::leaf_specs(space).len()
    }
    fn walk<'a>(
        node: Option<&ObsNode>,
        space: &'a rlmesh_spaces::SpaceSpec,
        offset: &mut usize,
    ) -> Option<&'a rlmesh_spaces::SpaceSpec> {
        match (node, space.spec.as_ref()) {
            (Some(ObsNode::Dict(nodes)), Some(SpaceKind::Dict(dict))) => {
                dict.keys.iter().zip(&dict.spaces).find_map(|(key, child)| {
                    let node = nodes.get(key);
                    walk(node, child, offset)
                })
            }
            (Some(ObsNode::Tuple(nodes)), Some(SpaceKind::Tuple(tuple))) => tuple
                .spaces
                .iter()
                .enumerate()
                .find_map(|(i, child)| walk(nodes.get(i), child, offset)),
            (Some(ObsNode::Leaf(ObsLeaf::Text(tag))), Some(SpaceKind::Text(_)))
                if tag.role == INSTRUCTION =>
            {
                Some(space)
            }
            _ => {
                *offset += leaves(space);
                None
            }
        }
    }
    let facade = crate::specs::EnvContract::from_wire(contract).ok()?;
    let tags = crate::adapters::driver_tags(&facade).ok()??;
    let space = contract.observation_space.as_ref()?;
    let mut offset = 0;
    let found = walk(Some(&tags.observation), space, &mut offset)?;
    Some((offset, found.clone()))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use rlmesh_spaces::leaves::{decode_leaf_slab, encode_leaf_slab};
    use rlmesh_spaces::spaces::BoxSpaceBuilder;
    use rlmesh_spaces::{
        DType, DictSpec, DiscreteSpec, SpaceKind, SpaceSpec, SpaceValue, Tensor, TextSpec,
    };

    use super::select_rows;

    #[test]
    fn select_rows_keeps_the_picked_lanes_of_a_dict_of_image_text_and_discrete() {
        let image = BoxSpaceBuilder::scalar(0.0, 255.0, vec![2, 2, 3])
            .dtype(DType::Uint8)
            .build()
            .unwrap();
        let space = SpaceSpec {
            spec: Some(SpaceKind::Dict(DictSpec {
                keys: vec!["image".into(), "instruction".into(), "task".into()],
                spaces: vec![
                    image,
                    SpaceSpec {
                        spec: Some(SpaceKind::Text(TextSpec::default())),
                        ..Default::default()
                    },
                    SpaceSpec {
                        dtype: DType::Int64,
                        spec: Some(SpaceKind::Discrete(DiscreteSpec { n: 10, start: 0 })),
                        ..Default::default()
                    },
                ],
            })),
            ..Default::default()
        };
        let lane = |i: u8| {
            SpaceValue::Dict(BTreeMap::from([
                (
                    "image".to_string(),
                    SpaceValue::Box(
                        Tensor::from_vec(vec![i; 12], vec![2, 2, 3], DType::Uint8).unwrap(),
                    ),
                ),
                (
                    "instruction".to_string(),
                    SpaceValue::Text("x".repeat(usize::from(i))),
                ),
                ("task".to_string(), SpaceValue::Discrete(i64::from(i))),
            ]))
        };
        let lanes: Vec<SpaceValue> = (0..4).map(lane).collect();
        let slab = encode_leaf_slab(&lanes, &space).unwrap();
        let picked = select_rows(&slab, &space, 4, &[1, 3]).unwrap();
        assert_eq!(
            decode_leaf_slab(&picked, &space, 2).unwrap(),
            vec![lane(1), lane(3)]
        );
    }
}
