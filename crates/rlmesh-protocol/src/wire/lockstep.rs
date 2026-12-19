//! The lockstep fast path: one request/reply per step between the driver (the
//! controller side) and the env (the embodiment side), on `l/{robot}`, with no
//! host round trip and no pacing.
//!
//! ```text
//! driver ──LockstepStep{epoch, step, lanes, commands}──▶ env
//! driver ◀──LockstepReply{step, observations, reward, terminated, truncated, episode_ids}── env
//! ```

#[allow(unused_imports)]
use crate::prelude::*;

use bytes::Bytes;

use crate::wire::authority::{ClockMode, ParticipantInfo};
use crate::wire::ids::{ChannelId, Epoch, LeaseToken};
use crate::wire::part::PartSpec;
use crate::wire::timing::EndpointTiming;

/// An N-lane slab of one part.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartValues {
    /// The part (its stream id).
    pub channel: ChannelId,
    /// `lanes × stride` bytes.
    pub payload: Bytes,
}

/// Resets lanes (all when `lanes` is empty).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LockstepReset {
    /// The epoch.
    pub epoch: Epoch,
    /// The lanes; empty is every lane.
    pub lanes: Vec<u32>,
    /// Seeds, aligned with `lanes` when present.
    pub seeds: Vec<u64>,
    /// Gymnasium `options`, as JSON.
    pub options_json: String,
    /// Episode ids, minted by the driver (as v1).
    pub episode_ids: Vec<u64>,
    /// The driver's lease token on the env's commandable parts: a reset
    /// needs the lease, like a step.
    pub lease_token: LeaseToken,
}

/// One step: exactly one wrapped Gym step.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LockstepStep {
    /// The epoch.
    pub epoch: Epoch,
    /// The step number.
    pub step: u64,
    /// The driver's lease token on the env's commandable parts.
    pub lease_token: LeaseToken,
    /// The lanes; empty is every lane.
    pub lanes: Vec<u32>,
    /// One slab per commanded part.
    pub commands: Vec<PartValues>,
}

/// The env's answer to one step.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LockstepReply {
    /// The epoch.
    pub epoch: Epoch,
    /// The step it answers.
    pub step: u64,
    /// One slab per published part that changed this step.
    pub observations: Vec<PartValues>,
    /// `f32 [N]`.
    pub reward: Bytes,
    /// `bool [N]`.
    pub terminated: Bytes,
    /// `bool [N]`.
    pub truncated: Bytes,
    /// Per lane, after autoreset.
    pub episode_ids: Vec<u64>,
    /// Gymnasium `info`, as JSON (only when `record_info` is on).
    pub info_json: String,
    /// What the env measured answering.
    pub timing: Option<EndpointTiming>,
}

/// A lane group's chunk: the env plays up to `count` ticks, one per action, and stops early
/// after the tick on which any of its lanes' episodes ends, or between ticks once cancelled.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LockstepPlay {
    /// The lanes; empty is every lane.
    pub lanes: Vec<u32>,
    /// The ticks these lanes have played since their last reset request, as the driver counts
    /// them.
    pub start: u64,
    /// The ticks the env may play.
    pub count: u32,
    /// One slab per commanded part: `count × lanes × stride` bytes, tick-major.
    pub commands: Vec<PartValues>,
    /// Every tick carries the lanes' observation.
    pub observe_every: bool,
    /// Offsets whose observation the driver needs at once, ascending.
    pub observe_at: Vec<u32>,
    /// The lanes to render right after each listed tick, ascending by tick.
    pub renders: Vec<TickLanes>,
    /// The longest the env may hold a played tick before sending it, in microseconds (0: the
    /// env's own bound).
    pub max_hold_us: u32,
    /// A reply is sent once it holds this many bytes (0: the env's own threshold); a tick is
    /// never split.
    pub max_reply_bytes: u32,
    /// The tick the play stops at carries the lanes' observation.
    pub observe_stop: bool,
}

/// The lanes to render after one tick of a play.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TickLanes {
    /// Its offset in the play.
    pub tick: u32,
    /// The lanes.
    pub lanes: Vec<u32>,
}

/// One tick's observation slabs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TickParts {
    /// Its offset in the play.
    pub tick: u32,
    /// One slab per observation part.
    pub parts: Vec<PartValues>,
}

/// One lane's render after one tick.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TickRender {
    /// Its offset in the play.
    pub tick: u32,
    /// The lane.
    pub lane: u32,
    /// PNG bytes; empty when the env rendered nothing.
    pub png: Bytes,
}

/// Why a play stopped.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PlayStop {
    /// Not set, or a value this build does not know.
    #[default]
    Unspecified,
    /// It played every tick it was given.
    Count,
    /// A lane's episode ended on the last tick played.
    EpisodeEnd,
    /// The play's `start` was not where its lanes are; nothing was played.
    NotContinuous,
}

/// How a play ended.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlayEnd {
    /// The ticks played, all sent before or with it.
    pub played: u32,
    /// Why it stopped.
    pub stop: PlayStop,
}

/// One or more consecutive ticks of a play.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LockstepTicks {
    /// The offset of the first tick here.
    pub first: u32,
    /// How many ticks follow (0 only when nothing was played).
    pub count: u32,
    /// `f64 [count × lanes]`, tick-major.
    pub reward: Bytes,
    /// `bool [count × lanes]`.
    pub terminated: Bytes,
    /// `bool [count × lanes]`.
    pub truncated: Bytes,
    /// One per tick, empty when the env returned no info.
    pub info_json: Vec<String>,
    /// One per tick: what the env measured for that tick.
    pub timing: Vec<EndpointTiming>,
    /// The ticks here that carry an observation.
    pub observations: Vec<TickParts>,
    /// The renders taken here.
    pub renders: Vec<TickRender>,
    /// Set on the play's last reply only.
    pub end: Option<PlayEnd>,
}

/// The next actions of an env that chunks itself, before the first of them is stepped.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LockstepPlan {
    /// The lanes; empty is every lane.
    pub lanes: Vec<u32>,
    /// The env's chunk, or fewer when the episode is truncated after the last of them.
    pub count: u32,
    /// One slab per commanded part: `count × lanes × stride` bytes, tick-major.
    pub commands: Vec<PartValues>,
}

/// What a lockstep request asks: carried in the authenticated body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LockstepOp {
    /// One step.
    Step(LockstepStep),
    /// Reset lanes.
    Reset(LockstepReset),
    /// Render one lane's frame.
    Render(u32),
    /// Is the route to the env up?
    Probe,
    /// Play a chunk of ticks (a pair only).
    Play(Box<LockstepPlay>),
    /// Hand an env that chunks itself its next actions (a pair only).
    Plan(LockstepPlan),
}

/// A lockstep request: kind 11 under the lease's `k_cmd`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LockstepRequest {
    /// Matches the reply to the request.
    pub request_id: u64,
    /// The operation.
    pub op: LockstepOp,
}

/// What the env answered.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LockstepResult {
    /// A step's or a reset's observation.
    Obs(Box<LockstepReply>),
    /// A rendered frame's PNG bytes; empty for none.
    Frame(Bytes),
    /// The route is up.
    Probe,
    /// The env's failure, as JSON `{code, message, recoverable}`.
    Failure(String),
    /// Ticks a play played (a pair only).
    Ticks(Box<LockstepTicks>),
}

/// What an env is, for a pair client with no session state: the answer to a describe
/// ([`Operation::EnvDescribe`](crate::wire::channel::Operation::EnvDescribe)).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LockstepDescription {
    /// Its parts, normalised, with their channel ids.
    pub parts: Vec<PartSpec>,
    /// The kind table version the parts follow.
    pub spec_version: u32,
    /// The clocks it runs under; a decoded description omits values this build does not know.
    pub clocks: Vec<ClockMode>,
    /// The ticks one step request advances (0 or 1: one).
    pub chunk_ticks: u32,
    /// Its tick rate in Hz (0: undeclared).
    pub tick_hz: f64,
    /// Its lane count.
    pub lanes: u32,
    /// What a roster says about a participant: its versions, features, edition and build.
    pub participant: Option<ParticipantInfo>,
}

/// The env's answer: kind 12 under the `k_obs` of the request's token.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LockstepResponse {
    /// The request it answers.
    pub request_id: u64,
    /// The result.
    pub result: LockstepResult,
}
