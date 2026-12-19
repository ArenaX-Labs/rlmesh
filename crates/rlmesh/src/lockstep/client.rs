//! The driver side of the Gym path: `LockstepClient` resets,
//! steps and renders a lockstep Gym env on native values, rebuilding its
//! exact spaces from the robot's `gym_env`.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;
use rlmesh_session::wire::{
    ChannelId, EndpointTiming, Epoch, LeaseToken, LockstepPlan, LockstepPlay, LockstepReset,
    LockstepStep, LockstepTicks, PartValues, PlayEnd, PlayStop, TickLanes,
};
use rlmesh_spaces::leaves::{decode_leaf_slab, encode_leaf_slab};
use rlmesh_spaces::{MetaMap, SpaceSpec, SpaceValue};

use crate::lockstep::error::GymError;
use crate::lockstep::exchange::{LockstepLink, Request, TickOut};
use crate::lockstep::map::{self, GymEnvInfo, GymMap, Side};
use crate::lockstep::meta_json;
use crate::lockstep::served::{Reset, Step, ordered, tagged};

fn rewards_from(bytes: &[u8], lanes: usize) -> Result<Vec<f64>, GymError> {
    if bytes.len() == lanes * 8 {
        Ok(bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect())
    } else if bytes.len() == lanes * 4 {
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f64::from(f32::from_le_bytes(*c)))
            .collect())
    } else {
        Err(GymError::Malformed(format!(
            "reward is {} bytes for {lanes} lanes",
            bytes.len()
        )))
    }
}

fn flags(bytes: &[u8]) -> Vec<bool> {
    bytes.iter().map(|b| *b != 0).collect()
}

/// A step's answer with the observation as leaf slabs.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LeafStep {
    /// The lanes' next observation, as leaf slabs.
    pub observation: Vec<Bytes>,
    /// One reward per lane.
    pub rewards: Vec<f64>,
    /// Per-lane `terminated`.
    pub terminated: Vec<bool>,
    /// Per-lane `truncated`.
    pub truncated: Vec<bool>,
    /// The info.
    pub info: Option<MetaMap>,
}

/// One tick of a play, with the observation as leaf slabs when the play carried it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LeafTick {
    /// The tick's offset in its play.
    pub offset: u32,
    /// The lanes' observation after the tick, when the play carried it.
    pub observation: Option<Vec<Bytes>>,
    /// One reward per lane.
    pub rewards: Vec<f64>,
    /// Per-lane `terminated`.
    pub terminated: Vec<bool>,
    /// Per-lane `truncated`.
    pub truncated: Vec<bool>,
    /// The info.
    pub info: Option<MetaMap>,
    /// What the env measured for the tick.
    pub timing: EndpointTiming,
    /// The PNG renders taken right after the tick, by lane.
    pub renders: Vec<(u32, Bytes)>,
}

/// What a play asks the env for besides its ticks' rewards and done flags.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PlayAsks {
    /// Every tick carries the observation.
    pub observe_every: bool,
    /// Offsets that carry the observation and leave at once, ascending.
    pub observe_at: Vec<u32>,
    /// The lanes to render right after each listed tick, ascending by tick.
    pub renders: Vec<TickLanes>,
    /// The longest the env may hold a played tick before sending it, in microseconds (0: the
    /// env's own bound).
    pub max_hold_us: u32,
    /// A reply is sent once it holds this many bytes (0: the env's own threshold).
    pub max_reply_bytes: u32,
    /// The tick the play stops at carries the observation.
    pub observe_stop: bool,
}

/// What a driver holds for its run: the session participant whose lease
/// it steps under.
#[async_trait]
pub trait Keep: Send + Sync + 'static {
    /// Releases the lease and detaches (the next driver can then take it).
    async fn release(self: Box<Self>);
}

struct Driver {
    link: Arc<dyn LockstepLink>,
    map: GymMap,
    num_envs: usize,
    epoch: AtomicU64,
    token: AtomicU64,
    step: AtomicU64,
    episodes: AtomicU64,
    keep: tokio::sync::Mutex<Option<Box<dyn Keep>>>,
    last: std::sync::Mutex<Option<EndpointTiming>>,
}

impl Drop for Driver {
    fn drop(&mut self) {
        if let Some(keep) = self.keep.get_mut().take() {
            crate::drive::runtime().spawn(keep.release());
        }
    }
}

/// A driver of a lockstep Gym env. Clones share one link.
#[derive(Clone)]
pub struct LockstepClient {
    inner: Arc<Driver>,
}

impl LockstepClient {
    /// Drives the env behind `link`, whose robot is `map` (channels bound),
    /// in `epoch` under the lease `token`.
    pub fn new(link: Arc<dyn LockstepLink>, map: GymMap, epoch: Epoch, token: LeaseToken) -> Self {
        Self::with_keep(link, map, epoch, token, None)
    }

    /// [`Self::new`], keeping `keep` (the session participant) alive with
    /// the client.
    pub fn with_keep(
        link: Arc<dyn LockstepLink>,
        map: GymMap,
        epoch: Epoch,
        token: LeaseToken,
        keep: Option<Box<dyn Keep>>,
    ) -> Self {
        let num_envs = (map.info.contract.num_envs as usize).max(1);
        Self {
            inner: Arc::new(Driver {
                link,
                map,
                num_envs,
                epoch: AtomicU64::new(epoch.0),
                token: AtomicU64::new(token.0),
                step: AtomicU64::new(0),
                episodes: AtomicU64::new(0),
                keep: tokio::sync::Mutex::new(keep),
                last: std::sync::Mutex::default(),
            }),
        }
    }

    /// The env's contract and handshake.
    pub fn info(&self) -> &GymEnvInfo {
        &self.inner.map.info
    }

    /// The robot map.
    pub fn map(&self) -> &GymMap {
        &self.inner.map
    }

    /// What the env measured answering the last reset or step (v1's
    /// endpoint phases), when it measured.
    pub fn last_timing(&self) -> Option<EndpointTiming> {
        *self
            .inner
            .last
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn timed(&self, timing: Option<EndpointTiming>) {
        *self
            .inner
            .last
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = timing;
    }

    /// The epoch and lease token its steps carry.
    pub fn authority(&self) -> (Epoch, LeaseToken) {
        (
            Epoch(self.inner.epoch.load(Ordering::Acquire)),
            LeaseToken(self.inner.token.load(Ordering::Acquire)),
        )
    }

    /// Moves to a new epoch and lease (after a re-arm and a fresh grant).
    pub fn set_authority(&self, epoch: Epoch, token: LeaseToken) {
        self.inner.token.store(token.0, Ordering::Release);
        self.inner.epoch.store(epoch.0, Ordering::Release);
    }

    /// The channel of every commandable part.
    pub fn command_channels(&self) -> Vec<ChannelId> {
        self.inner
            .map
            .action
            .parts
            .iter()
            .map(|p| p.spec.channel)
            .collect()
    }

    fn lanes(&self, named: &[u32]) -> usize {
        if named.is_empty() {
            self.inner.num_envs
        } else {
            named.len()
        }
    }

    fn space(spec: &Option<SpaceSpec>) -> Result<&SpaceSpec, GymError> {
        spec.as_ref()
            .ok_or_else(|| GymError::Map("the env has no space".into()))
    }

    fn observation_leaves(
        &self,
        values: &[rlmesh_session::wire::PartValues],
        lanes: usize,
    ) -> Result<Vec<Bytes>, GymError> {
        let side: &Side = &self.inner.map.observation;
        map::unpack(side, &ordered(side, values)?, lanes)
    }

    fn decode(&self, leaves: &[Bytes], lanes: usize) -> Result<Vec<SpaceValue>, GymError> {
        let space = Self::space(&self.inner.map.info.contract.observation_space)?;
        decode_leaf_slab(leaves, space, lanes).map_err(|e| GymError::Malformed(e.to_string()))
    }

    /// Resets `lanes` (empty: every lane), `seeds` positional to them.
    pub async fn reset(
        &self,
        lanes: &[u32],
        seeds: &[i64],
        options: Option<&MetaMap>,
        timeout: Option<Duration>,
    ) -> Result<Reset, GymError> {
        let width = self.lanes(lanes);
        let (leaves, info) = self.reset_leaves(lanes, seeds, options, timeout).await?;
        Ok(Reset {
            observations: self.decode(&leaves, width)?,
            info,
        })
    }

    /// [`Self::reset`], the observation as leaf slabs.
    pub async fn reset_leaves(
        &self,
        lanes: &[u32],
        seeds: &[i64],
        options: Option<&MetaMap>,
        timeout: Option<Duration>,
    ) -> Result<(Vec<Bytes>, Option<MetaMap>), GymError> {
        let d = &self.inner;
        let width = self.lanes(lanes);
        let first = d.episodes.fetch_add(width as u64, Ordering::Relaxed) + 1;
        let reset = LockstepReset {
            epoch: Epoch(d.epoch.load(Ordering::Acquire)),
            lanes: lanes.to_vec(),
            seeds: seeds.iter().map(|s| *s as u64).collect(),
            options_json: meta_json::optional_to_json(options),
            episode_ids: (first..first + width as u64).collect(),
            lease_token: LeaseToken(d.token.load(Ordering::Acquire)),
        };
        let reply = d.link.call(Request::Reset(reset), timeout).await?;
        self.timed(reply.timing);
        Ok((
            self.observation_leaves(&reply.observations, width)?,
            meta_json::optional_from_json(&reply.info_json).map_err(GymError::Malformed)?,
        ))
    }

    /// Steps `lanes` (empty: every lane) with one action each.
    pub async fn step(
        &self,
        lanes: &[u32],
        actions: &[SpaceValue],
        timeout: Option<Duration>,
    ) -> Result<Step, GymError> {
        let space = Self::space(&self.inner.map.info.contract.action_space)?;
        let leaves =
            encode_leaf_slab(actions, space).map_err(|e| GymError::Value(e.to_string()))?;
        let step = self.step_leaves(lanes, &leaves, timeout).await?;
        Ok(Step {
            observations: self.decode(&step.observation, self.lanes(lanes))?,
            rewards: step.rewards,
            terminated: step.terminated,
            truncated: step.truncated,
            info: step.info,
        })
    }

    /// [`Self::step`] on leaf slabs: one action per lane in, the next
    /// observation out.
    pub async fn step_leaves(
        &self,
        lanes: &[u32],
        leaves: &[Bytes],
        timeout: Option<Duration>,
    ) -> Result<LeafStep, GymError> {
        let d = &self.inner;
        let width = self.lanes(lanes);
        let commands = tagged(&d.map.action, map::pack(&d.map.action, leaves, width)?);
        let step = LockstepStep {
            epoch: Epoch(d.epoch.load(Ordering::Acquire)),
            step: d.step.fetch_add(1, Ordering::Relaxed) + 1,
            lease_token: LeaseToken(d.token.load(Ordering::Acquire)),
            lanes: lanes.to_vec(),
            commands,
        };
        let reply = d.link.call(Request::Step(step), timeout).await?;
        self.timed(reply.timing);
        Ok(LeafStep {
            observation: self.observation_leaves(&reply.observations, width)?,
            rewards: rewards_from(&reply.reward, width)?,
            terminated: flags(&reply.terminated),
            truncated: flags(&reply.truncated),
            info: meta_json::optional_from_json(&reply.info_json).map_err(GymError::Malformed)?,
        })
    }

    /// Whether the env plays chunks of ticks, and its actions can be carried several ticks to
    /// a request (no part of variable size).
    pub fn plays(&self) -> bool {
        self.inner.link.plays() && self.fixed_actions()
    }

    /// Whether the env takes plans, and its actions can be carried several to a request.
    pub fn plans(&self) -> bool {
        self.inner.link.plans() && self.fixed_actions()
    }

    fn fixed_actions(&self) -> bool {
        self.inner
            .map
            .action
            .parts
            .iter()
            .all(|part| part.layout.stride().is_some())
    }

    fn commands(&self, actions: &[Vec<Bytes>], width: usize) -> Result<Vec<PartValues>, GymError> {
        let d = &self.inner;
        let mut slabs: Vec<Vec<u8>> = vec![Vec::new(); d.map.action.parts.len()];
        for leaves in actions {
            for (slab, part) in slabs
                .iter_mut()
                .zip(map::pack(&d.map.action, leaves, width)?)
            {
                slab.extend_from_slice(&part);
            }
        }
        Ok(tagged(
            &d.map.action,
            slabs.into_iter().map(Bytes::from).collect(),
        ))
    }

    /// Hands the env the next actions of its chunk, one leaf-slab action of `lanes` (empty:
    /// every lane) per tick, before the first of them is stepped.
    pub async fn plan_leaves(
        &self,
        lanes: &[u32],
        actions: &[Vec<Bytes>],
        timeout: Option<Duration>,
    ) -> Result<(), GymError> {
        let plan = LockstepPlan {
            lanes: lanes.to_vec(),
            count: u32::try_from(actions.len())
                .map_err(|_| GymError::Value(format!("{} actions in a plan", actions.len())))?,
            commands: self.commands(actions, self.lanes(lanes))?,
        };
        self.inner.link.plan(plan, timeout).await
    }

    /// Plays one leaf-slab action of `lanes` (empty: every lane) per tick, the first on the
    /// tick after the `start` the lanes played since their reset, handing each tick to `out`
    /// in order as it arrives, and returns how the play ended. Dropping the future cancels the
    /// play between two ticks.
    pub async fn play_leaves(
        &self,
        lanes: &[u32],
        start: u64,
        actions: &[Vec<Bytes>],
        asks: PlayAsks,
        out: &mut (dyn FnMut(LeafTick) -> Result<(), GymError> + Send),
    ) -> Result<PlayEnd, GymError> {
        let width = self.lanes(lanes);
        let play = LockstepPlay {
            lanes: lanes.to_vec(),
            start,
            count: u32::try_from(actions.len())
                .map_err(|_| GymError::Value(format!("{} actions in a play", actions.len())))?,
            commands: self.commands(actions, width)?,
            observe_every: asks.observe_every,
            observe_at: asks.observe_at.clone(),
            renders: asks.renders.clone(),
            max_hold_us: asks.max_hold_us,
            max_reply_bytes: asks.max_reply_bytes,
            observe_stop: asks.observe_stop,
        };
        let count = play.count;
        let mut sink = Ticks {
            client: self,
            width,
            out,
            asks,
            count,
            next: 0,
            ended: false,
            unseen: None,
            held: Vec::new(),
        };
        let last = self.inner.link.play(play, &mut sink).await?;
        let end = last
            .end
            .ok_or_else(|| GymError::Malformed("a play's last reply has no end".into()))?;
        for tick in self.ticks(last, width)? {
            sink.check(&tick)?;
            sink.held.push(tick);
        }
        sink.check_end(end, count)?;
        for tick in std::mem::take(&mut sink.held) {
            (sink.out)(tick)?;
        }
        Ok(end)
    }

    fn ticks(&self, ticks: LockstepTicks, width: usize) -> Result<Vec<LeafTick>, GymError> {
        let count = ticks.count as usize;
        let rewards = rewards_from(&ticks.reward, width * count)?;
        let (terminated, truncated) = (flags(&ticks.terminated), flags(&ticks.truncated));
        if terminated.len() != width * count || truncated.len() != width * count {
            return Err(GymError::Malformed(format!(
                "done flags for {} rows, {count} ticks of {width} lanes expected",
                terminated.len().min(truncated.len())
            )));
        }
        let mut observations = ticks.observations.into_iter().peekable();
        let mut renders = ticks.renders.into_iter().peekable();
        let mut out = Vec::with_capacity(count);
        for (k, (info, timing)) in ticks.info_json.iter().zip(ticks.timing).enumerate() {
            let offset = ticks.first + k as u32;
            let rows = k * width..(k + 1) * width;
            let observation = match observations.next_if(|o| o.tick == offset) {
                Some(parts) => Some(self.observation_leaves(&parts.parts, width)?),
                None => None,
            };
            let mut tick_renders = Vec::new();
            while let Some(render) = renders.next_if(|r| r.tick == offset) {
                if !render.png.is_empty() {
                    tick_renders.push((render.lane, render.png));
                }
            }
            out.push(LeafTick {
                offset,
                observation,
                rewards: rewards[rows.clone()].to_vec(),
                terminated: terminated[rows.clone()].to_vec(),
                truncated: truncated[rows].to_vec(),
                info: meta_json::optional_from_json(info).map_err(GymError::Malformed)?,
                timing,
                renders: tick_renders,
            });
        }
        if observations.next().is_some() || renders.next().is_some() {
            return Err(GymError::Malformed(
                "a play's observations or renders are out of tick order".into(),
            ));
        }
        Ok(out)
    }

    /// Lane `lane`'s frame as PNG bytes, if it has one.
    pub async fn render(
        &self,
        lane: u32,
        timeout: Option<Duration>,
    ) -> Result<Option<Bytes>, GymError> {
        self.inner.link.render(lane, timeout).await
    }

    /// Releases the lease and detaches (idempotent); every clone is closed.
    pub async fn close(&self) {
        if let Some(keep) = self.inner.keep.lock().await.take() {
            keep.release().await;
        }
    }
}

struct Ticks<'a, 'o> {
    client: &'a LockstepClient,
    width: usize,
    out: &'o mut (dyn FnMut(LeafTick) -> Result<(), GymError> + Send),
    asks: PlayAsks,
    /// The ticks the play asked for.
    count: u32,
    /// The offset the next tick must have.
    next: u32,
    /// A tick so far ended an episode.
    ended: bool,
    /// The last tick checked carried no observation.
    unseen: Option<u32>,
    /// Ticks checked and not handed on: the last a play may run and one that ended an episode,
    /// which wait for the play's end to be checked too.
    held: Vec<LeafTick>,
}

impl Ticks<'_, '_> {
    fn bad(why: String) -> GymError {
        GymError::Malformed(format!("a play's reply {why}"))
    }

    fn check(&mut self, tick: &LeafTick) -> Result<(), GymError> {
        if tick.offset >= self.count {
            return Err(Self::bad(format!(
                "carries tick {} of a play of {} ticks",
                tick.offset, self.count
            )));
        }
        if tick.offset != self.next {
            return Err(Self::bad(format!(
                "carries tick {} where tick {} comes next",
                tick.offset, self.next
            )));
        }
        if self.ended {
            return Err(Self::bad(format!(
                "carries tick {} after an episode ended",
                tick.offset
            )));
        }
        let needed =
            self.asks.observe_every || self.asks.observe_at.binary_search(&tick.offset).is_ok();
        if needed && tick.observation.is_none() {
            return Err(Self::bad(format!(
                "leaves out the observation of tick {}, which the driver asked for",
                tick.offset
            )));
        }
        let asked: &[u32] = self
            .asks
            .renders
            .iter()
            .find(|ask| ask.tick == tick.offset)
            .map_or(&[], |ask| ask.lanes.as_slice());
        if let Some((lane, _)) = tick.renders.iter().find(|(lane, _)| !asked.contains(lane)) {
            return Err(Self::bad(format!(
                "renders lane {lane} after tick {}, which the driver did not ask for",
                tick.offset
            )));
        }
        self.unseen = tick.observation.is_none().then_some(tick.offset);
        self.ended = tick
            .terminated
            .iter()
            .chain(&tick.truncated)
            .any(|&done| done);
        self.next += 1;
        Ok(())
    }

    fn check_end(&self, end: PlayEnd, count: u32) -> Result<(), GymError> {
        if end.played != self.next {
            return Err(Self::bad(format!(
                "ends after {} ticks and carried {}",
                end.played, self.next
            )));
        }
        if let Some(tick) = self
            .unseen
            .filter(|_| self.next > 0 && self.asks.observe_stop)
        {
            return Err(Self::bad(format!(
                "leaves out the observation of tick {tick}, the one it stopped at"
            )));
        }
        let consistent = match end.stop {
            PlayStop::Count => end.played == count && !self.ended,
            PlayStop::EpisodeEnd => self.ended,
            PlayStop::NotContinuous => end.played == 0,
            PlayStop::Unspecified => false,
        };
        if !consistent {
            return Err(Self::bad(format!(
                "stops with {:?} after {} of {count} ticks",
                end.stop, end.played
            )));
        }
        Ok(())
    }
}

impl TickOut for Ticks<'_, '_> {
    fn send(&mut self, ticks: LockstepTicks) -> Result<(), GymError> {
        if ticks.end.is_some() {
            return Err(Self::bad("ends the play before its last reply".into()));
        }
        for tick in self.client.ticks(ticks, self.width)? {
            self.check(&tick)?;
            if self.ended || tick.offset + 1 == self.count || !self.held.is_empty() {
                self.held.push(tick);
            } else {
                (self.out)(tick)?;
            }
        }
        Ok(())
    }
}
