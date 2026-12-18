//! The env side of the Gym path: a served env behind the lockstep
//! exchange, on native values.
//!
//! - **Reward width.** Gym rewards are `f64` and the Gym path sends `f64 [N]` so they stay
//!   bit-exact; readers take `f32 [N]` or `f64 [N]` by length.
//! - **Info.** `info_json` always carries the env's `info` ([`mod@crate::lockstep::meta_json`]);
//!   empty means unset.
//! - **Episode ids.** A driver numbers its episodes (1, 2, ...) in `LockstepReset.episode_ids`; a
//!   `LockstepStep` has no id field and a reply's `episode_ids` stays empty.

use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use rlmesh_session::wire::timing::ns;
use rlmesh_session::wire::{
    EndpointTiming, LockstepPlan, LockstepPlay, LockstepReply, LockstepReset, LockstepStep,
    LockstepTicks, PartValues, PlayEnd, PlayStop, TickParts, TickRender,
};
use rlmesh_spaces::leaves::{decode_leaf_slab, encode_leaf_slab};
use rlmesh_spaces::{EnvContract, MetaMap, SpaceSpec, SpaceValue};
use tokio_util::sync::CancellationToken;

use crate::lockstep::error::GymError;
use crate::lockstep::exchange::{LockstepHandler, Request, TickOut};
use crate::lockstep::map::{self, GymMap, Side};
use crate::lockstep::meta_json;
use crate::lockstep::record::Tee;
use crate::{EnvironmentError, ErrorCode};

/// A reset's answer: one observation per lane reset, and the info.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Reset {
    /// One observation per lane.
    pub observations: Vec<SpaceValue>,
    /// The info.
    pub info: Option<MetaMap>,
}

/// A step's answer, one entry per lane stepped.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Step {
    /// One observation per lane.
    pub observations: Vec<SpaceValue>,
    /// One reward per lane.
    pub rewards: Vec<f64>,
    /// Per-lane `terminated`.
    pub terminated: Vec<bool>,
    /// Per-lane `truncated`.
    pub truncated: Vec<bool>,
    /// The info.
    pub info: Option<MetaMap>,
}

/// An env as the lockstep path serves it. `lanes` names lanes by index
/// (empty: every lane); a reset's `seeds` are positional to them.
#[async_trait]
pub trait Served: Send + Sync + 'static {
    /// The contract, its `num_envs` the env's lane count.
    fn contract(&self) -> EnvContract;

    /// Whether lanes reset and step individually (v1's `subset_step`).
    fn subset_step(&self) -> bool;

    /// Resets `lanes`.
    async fn reset(
        &self,
        lanes: &[u32],
        seeds: Vec<i64>,
        options: Option<MetaMap>,
    ) -> Result<Reset, EnvironmentError>;

    /// Steps `lanes` with one action each.
    async fn step(&self, lanes: &[u32], actions: Vec<SpaceValue>)
    -> Result<Step, EnvironmentError>;

    /// Lane `lane`'s frame as PNG bytes, if it has one.
    async fn render(&self, lane: u32) -> Result<Option<Vec<u8>>, EnvironmentError>;

    /// Hands `lanes` their next actions before the first of them is stepped: `actions[k]` holds
    /// one action per lane for the k-th step. By default the env takes none.
    async fn plan(
        &self,
        lanes: &[u32],
        actions: Vec<Vec<SpaceValue>>,
    ) -> Result<(), EnvironmentError> {
        let _ = (lanes, actions);
        Ok(())
    }

    /// Closes the env.
    async fn close(&self) -> Result<(), EnvironmentError>;
}

pub(crate) fn tagged(side: &Side, slabs: Vec<Bytes>) -> Vec<PartValues> {
    side.parts
        .iter()
        .zip(slabs)
        .map(|(part, payload)| PartValues {
            channel: part.spec.channel,
            payload,
        })
        .collect()
}

pub(crate) fn ordered(side: &Side, values: &[PartValues]) -> Result<Vec<Bytes>, GymError> {
    side.parts
        .iter()
        .map(|part| {
            values
                .iter()
                .find(|v| v.channel == part.spec.channel)
                .map(|v| v.payload.clone())
                .ok_or_else(|| GymError::Malformed(format!("no slab for part {}", part.spec.path)))
        })
        .collect()
}

fn rewards_bytes(rewards: &[f64], lanes: usize) -> Bytes {
    let mut out = Vec::with_capacity(lanes * 8);
    for lane in 0..lanes {
        out.extend_from_slice(&rewards.get(lane).copied().unwrap_or(0.0).to_le_bytes());
    }
    Bytes::from(out)
}

fn mask(flags: &[bool], lanes: usize) -> Bytes {
    let mut out = vec![0_u8; lanes];
    for (lane, flag) in flags.iter().take(lanes).enumerate() {
        out[lane] = u8::from(*flag);
    }
    Bytes::from(out)
}

fn refused(code: ErrorCode, message: String) -> GymError {
    GymError::env(code, message, true)
}

/// The env side: a served env answering lockstep requests.
pub struct GymEnv {
    env: Arc<dyn Served>,
    map: GymMap,
    num_envs: usize,
    tee: Option<Tee>,
    played: std::sync::Mutex<Vec<u64>>,
}

impl GymEnv {
    /// Serves `env` with `map` (channels bound).
    pub fn new(env: Arc<dyn Served>, map: GymMap) -> Self {
        let num_envs = (map.info.contract.num_envs as usize).max(1);
        Self {
            env,
            map,
            num_envs,
            tee: None,
            played: std::sync::Mutex::new(vec![0; num_envs]),
        }
    }

    /// Tees every request and reply into a recording.
    #[must_use]
    pub fn with_tee(mut self, tee: Tee) -> Self {
        self.tee = Some(tee);
        self
    }

    /// The map it serves.
    pub fn map(&self) -> &GymMap {
        &self.map
    }

    fn space(spec: &Option<SpaceSpec>) -> Result<&SpaceSpec, GymError> {
        spec.as_ref()
            .ok_or_else(|| GymError::Map("the env has no space".into()))
    }

    fn width(&self, op: &str, lanes: &[u32], seeds: usize) -> Result<usize, GymError> {
        if lanes.is_empty() {
            return Ok(self.num_envs);
        }
        if !self.env.subset_step() {
            return Err(refused(
                ErrorCode::Unsupported,
                match op {
                    "partial reset" => "partial reset (ResetRequest.env_indices) is not supported \
                                        by this environment"
                        .into(),
                    _ => "subset stepping (StepRequest.env_indices) is not supported by this \
                          environment"
                        .into(),
                },
            ));
        }
        if seeds != 0 && seeds != lanes.len() {
            return Err(refused(
                ErrorCode::InvalidAction,
                format!(
                    "{op}: seeds length {seeds} does not match env_indices length {} (provide \
                     one seed per reset lane, or none)",
                    lanes.len()
                ),
            ));
        }
        let mut seen = std::collections::HashSet::with_capacity(lanes.len());
        for &lane in lanes {
            if lane as usize >= self.num_envs {
                return Err(refused(
                    ErrorCode::InvalidAction,
                    format!(
                        "{op}: env_index {lane} out of range for num_envs {}",
                        self.num_envs
                    ),
                ));
            }
            if !seen.insert(lane) {
                return Err(refused(
                    ErrorCode::InvalidAction,
                    format!("{op}: duplicate env_index {lane}"),
                ));
            }
        }
        Ok(lanes.len())
    }

    fn observations(&self, values: &[SpaceValue], lanes: usize) -> Result<Vec<Bytes>, GymError> {
        let space = Self::space(&self.map.info.contract.observation_space)?;
        let leaves = encode_leaf_slab(values, space)
            .map_err(|e| GymError::env(ErrorCode::Internal, e.to_string(), false))?;
        map::pack(&self.map.observation, &leaves, lanes)
    }

    fn played(&self) -> std::sync::MutexGuard<'_, Vec<u64>> {
        self.played
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Adds `ticks` to the ticks `lanes` (empty: every lane) played since their reset, or
    /// zeroes them for `None`.
    fn count(&self, lanes: &[u32], ticks: Option<u64>) {
        let mut played = self.played();
        let mut touch = |lane: usize| {
            if let Some(count) = played.get_mut(lane) {
                *count = ticks.map_or(0, |ticks| *count + ticks);
            }
        };
        if lanes.is_empty() {
            (0..self.num_envs).for_each(&mut touch);
        } else {
            lanes.iter().for_each(|&lane| touch(lane as usize));
        }
    }

    /// Whether every lane of `lanes` (empty: every lane) played `start` ticks since its reset.
    fn continues(&self, lanes: &[u32], start: u64) -> bool {
        let played = self.played();
        if lanes.is_empty() {
            played.iter().all(|&count| count == start)
        } else {
            lanes
                .iter()
                .all(|&lane| played.get(lane as usize) == Some(&start))
        }
    }

    /// `count × lanes` command rows, one action per lane per tick.
    fn actions(
        &self,
        commands: &[PartValues],
        count: usize,
        lanes: usize,
    ) -> Result<Vec<Vec<SpaceValue>>, GymError> {
        let rows = count * lanes;
        let leaves = map::unpack(
            &self.map.action,
            &ordered(&self.map.action, commands)?,
            rows,
        )?;
        let space = Self::space(&self.map.info.contract.action_space)?;
        let mut values = decode_leaf_slab(&leaves, space, rows)
            .map_err(|e| GymError::env(ErrorCode::InvalidAction, e.to_string(), true))?
            .into_iter();
        Ok((0..count)
            .map(|_| values.by_ref().take(lanes).collect())
            .collect())
    }

    async fn plan_ahead(&self, plan: LockstepPlan) -> Result<(), GymError> {
        let lanes = self.width("subset step", &plan.lanes, 0)?;
        let actions = self.actions(&plan.commands, plan.count as usize, lanes)?;
        self.env
            .plan(&plan.lanes, actions)
            .await
            .map_err(GymError::Env)
    }

    async fn play_ticks(
        &self,
        play: LockstepPlay,
        out: &mut (dyn TickOut + '_),
        cancel: &CancellationToken,
    ) -> Result<LockstepTicks, GymError> {
        let lanes = self.width("subset step", &play.lanes, 0)?;
        if !self.continues(&play.lanes, play.start) {
            return Ok(LockstepTicks {
                end: Some(PlayEnd {
                    played: 0,
                    stop: PlayStop::NotContinuous,
                }),
                ..LockstepTicks::default()
            });
        }
        let decoded = std::time::Instant::now();
        let count = play.count as usize;
        let mut actions = self.actions(&play.commands, count, lanes)?;
        let mut decode_ns = ns(decoded.elapsed());
        let plan_every = (play.plan_every as usize).max(1);
        let mut batch = Batch::new(0);
        for offset in 0..count {
            if cancel.is_cancelled() {
                return Err(GymError::Closed("the play was cancelled".into()));
            }
            let tick = offset as u32;
            let started = std::time::Instant::now();
            if play.plan_every > 1 && offset % plan_every == 0 {
                let block = actions[offset..count.min(offset + plan_every)].to_vec();
                if let Err(err) = self.env.plan(&play.lanes, block).await {
                    batch.flush(out)?;
                    return Err(GymError::Env(err));
                }
            }
            let called = std::time::Instant::now();
            let step = match self
                .env
                .step(&play.lanes, std::mem::take(&mut actions[offset]))
                .await
            {
                Ok(step) => step,
                Err(err) => {
                    batch.flush(out)?;
                    return Err(GymError::Env(err));
                }
            };
            let user_ns = ns(called.elapsed());
            self.count(&play.lanes, Some(1));
            let ended = step
                .terminated
                .iter()
                .chain(&step.truncated)
                .take(lanes * 2)
                .any(|&done| done);
            let last = ended || offset + 1 == count;
            let encoded = std::time::Instant::now();
            let mut bytes = lanes * 10;
            if play.observe_every || last || play.observe_at.binary_search(&tick).is_ok() {
                let parts = tagged(
                    &self.map.observation,
                    self.observations(&step.observations, lanes)?,
                );
                bytes += parts.iter().map(|part| part.payload.len()).sum::<usize>();
                batch.observations.push(TickParts { tick, parts });
            }
            let rendered = play.render_every || play.render_at.binary_search(&tick).is_ok();
            if rendered {
                for &lane in &play.render_lanes {
                    let png = match self.env.render(lane).await {
                        Ok(png) => png.map(Bytes::from).unwrap_or_default(),
                        Err(err) => {
                            batch.flush(out)?;
                            return Err(GymError::Env(err));
                        }
                    };
                    bytes += png.len();
                    batch.renders.push(TickRender { tick, lane, png });
                }
            }
            let info = meta_json::optional_to_json(step.info.as_ref());
            bytes += info.len();
            batch.push(
                &step,
                lanes,
                info,
                EndpointTiming {
                    total_ns: ns(started.elapsed()).map(|t| t + decode_ns.unwrap_or(0)),
                    decode_ns: decode_ns.take(),
                    user_ns,
                    encode_ns: ns(encoded.elapsed()),
                    ..EndpointTiming::default()
                },
                bytes,
            );
            if last {
                return Ok(batch.finish(
                    offset as u32 + 1,
                    if ended {
                        PlayStop::EpisodeEnd
                    } else {
                        PlayStop::Count
                    },
                ));
            }
            let waited_on = play.observe_at.binary_search(&tick).is_ok()
                || play.render_at.binary_search(&tick).is_ok();
            if waited_on || batch.bytes >= play.pack_bytes as usize {
                batch.flush(out)?;
            }
        }
        Err(GymError::Malformed("a play of no ticks".into()))
    }

    async fn reset(&self, reset: LockstepReset) -> Result<LockstepReply, GymError> {
        let lanes = self.width("partial reset", &reset.lanes, reset.seeds.len())?;
        let options =
            meta_json::optional_from_json(&reset.options_json).map_err(GymError::Malformed)?;
        let seeds = reset.seeds.iter().map(|s| *s as i64).collect();
        let called = std::time::Instant::now();
        let ok = self
            .env
            .reset(&reset.lanes, seeds, options)
            .await
            .map_err(GymError::Env)?;
        self.count(&reset.lanes, None);
        let user_ns = ns(called.elapsed());
        let encoded = std::time::Instant::now();
        let slabs = self.observations(&ok.observations, lanes)?;
        Ok(LockstepReply {
            timing: Some(EndpointTiming {
                user_ns,
                encode_ns: ns(encoded.elapsed()),
                ..EndpointTiming::default()
            }),
            epoch: reset.epoch,
            step: 0,
            observations: tagged(&self.map.observation, slabs),
            reward: Bytes::new(),
            terminated: Bytes::new(),
            truncated: Bytes::new(),
            episode_ids: reset.episode_ids,
            info_json: meta_json::optional_to_json(ok.info.as_ref()),
        })
    }

    async fn step(&self, step: &LockstepStep) -> Result<LockstepReply, GymError> {
        let lanes = self.width("subset step", &step.lanes, 0)?;
        let decoded = std::time::Instant::now();
        let leaves = map::unpack(
            &self.map.action,
            &ordered(&self.map.action, &step.commands)?,
            lanes,
        )?;
        let space = Self::space(&self.map.info.contract.action_space)?;
        let actions = decode_leaf_slab(&leaves, space, lanes)
            .map_err(|e| GymError::env(ErrorCode::InvalidAction, e.to_string(), true))?;
        let decode_ns = ns(decoded.elapsed());
        let called = std::time::Instant::now();
        let ok = self
            .env
            .step(&step.lanes, actions)
            .await
            .map_err(GymError::Env)?;
        self.count(&step.lanes, Some(1));
        let user_ns = ns(called.elapsed());
        let encoded = std::time::Instant::now();
        let slabs = self.observations(&ok.observations, lanes)?;
        Ok(LockstepReply {
            timing: Some(EndpointTiming {
                decode_ns,
                user_ns,
                encode_ns: ns(encoded.elapsed()),
                ..EndpointTiming::default()
            }),
            epoch: step.epoch,
            step: step.step,
            observations: tagged(&self.map.observation, slabs),
            reward: rewards_bytes(&ok.rewards, lanes),
            terminated: mask(&ok.terminated, lanes),
            truncated: mask(&ok.truncated, lanes),
            episode_ids: Vec::new(),
            info_json: meta_json::optional_to_json(ok.info.as_ref()),
        })
    }
}

#[async_trait]
impl LockstepHandler for GymEnv {
    async fn flush(&self) {
        if let Some(tee) = &self.tee {
            tee.flush().await;
        }
    }

    async fn handle(&self, request: Request) -> Result<LockstepReply, GymError> {
        let tee = self.tee.as_ref().map(|_| request.clone());
        let reply = match request {
            Request::Reset(reset) => self.reset(reset).await,
            Request::Step(step) => self.step(&step).await,
        };
        if let (Some(tee), Some(request), Ok(reply)) = (&self.tee, tee, &reply) {
            tee.record(request, reply.clone());
        }
        reply
    }

    async fn render(&self, lane: u32) -> Result<Option<Bytes>, GymError> {
        let frame = self.env.render(lane).await.map_err(GymError::Env)?;
        Ok(frame.map(Bytes::from))
    }

    fn concurrent(&self) -> bool {
        self.env.subset_step()
    }

    fn plays(&self) -> bool {
        self.tee.is_none()
    }

    async fn play(
        &self,
        play: LockstepPlay,
        out: &mut (dyn TickOut + '_),
        cancel: &CancellationToken,
    ) -> Result<LockstepTicks, GymError> {
        self.play_ticks(play, out, cancel).await
    }

    async fn plan(&self, plan: LockstepPlan) -> Result<(), GymError> {
        self.plan_ahead(plan).await
    }
}

/// Ticks played and not sent yet.
struct Batch {
    ticks: LockstepTicks,
    reward: Vec<u8>,
    terminated: Vec<u8>,
    truncated: Vec<u8>,
    observations: Vec<TickParts>,
    renders: Vec<TickRender>,
    bytes: usize,
}

impl Batch {
    fn new(first: u32) -> Self {
        Self {
            ticks: LockstepTicks {
                first,
                ..LockstepTicks::default()
            },
            reward: Vec::new(),
            terminated: Vec::new(),
            truncated: Vec::new(),
            observations: Vec::new(),
            renders: Vec::new(),
            bytes: 0,
        }
    }

    fn push(
        &mut self,
        step: &Step,
        lanes: usize,
        info: String,
        timing: EndpointTiming,
        bytes: usize,
    ) {
        self.reward
            .extend_from_slice(&rewards_bytes(&step.rewards, lanes));
        self.terminated
            .extend_from_slice(&mask(&step.terminated, lanes));
        self.truncated
            .extend_from_slice(&mask(&step.truncated, lanes));
        self.ticks.info_json.push(info);
        self.ticks.timing.push(timing);
        self.ticks.count += 1;
        self.bytes += bytes;
    }

    fn take(&mut self) -> LockstepTicks {
        let next = self.ticks.first + self.ticks.count;
        let mut ticks = std::mem::replace(self, Self::new(next));
        ticks.ticks.reward = Bytes::from(ticks.reward);
        ticks.ticks.terminated = Bytes::from(ticks.terminated);
        ticks.ticks.truncated = Bytes::from(ticks.truncated);
        ticks.ticks.observations = ticks.observations;
        ticks.ticks.renders = ticks.renders;
        ticks.ticks
    }

    fn flush(&mut self, out: &mut (dyn TickOut + '_)) -> Result<(), GymError> {
        if self.ticks.count == 0 {
            return Ok(());
        }
        out.send(self.take())
    }

    fn finish(&mut self, played: u32, stop: PlayStop) -> LockstepTicks {
        let mut ticks = self.take();
        ticks.end = Some(PlayEnd { played, stop });
        ticks
    }
}

#[cfg(test)]
pub(crate) mod tests;
