#[allow(unused_imports)]
use crate::prelude::*;

use bytes::Bytes;

use crate::wire::authority::ClockMode;
use crate::wire::ids::{ChannelId, Epoch, LeaseToken};
use crate::wire::part::PartSpec;
use crate::wire::timing::EndpointTiming;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartValues {
    pub channel: ChannelId,
    /// `lanes × stride` bytes.
    pub payload: Bytes,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LockstepReset {
    pub epoch: Epoch,
    /// Empty is every lane.
    pub lanes: Vec<u32>,
    /// Aligned with `lanes` when present.
    pub seeds: Vec<u64>,
    /// JSON.
    pub options_json: String,
    /// Minted by the driver.
    pub episode_ids: Vec<u64>,
    /// A reset needs the lease, like a step.
    pub lease_token: LeaseToken,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LockstepStep {
    pub epoch: Epoch,
    pub step: u64,
    pub lease_token: LeaseToken,
    /// Empty is every lane.
    pub lanes: Vec<u32>,
    pub commands: Vec<PartValues>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LockstepReply {
    pub epoch: Epoch,
    pub step: u64,
    /// One slab per published part that changed this step.
    pub observations: Vec<PartValues>,
    /// `f64 [N]`; readers take `f32 [N]` too.
    pub reward: Bytes,
    /// `bool [N]`.
    pub terminated: Bytes,
    /// `bool [N]`.
    pub truncated: Bytes,
    /// Per lane, after autoreset.
    pub episode_ids: Vec<u64>,
    /// JSON, only when `record_info` is on.
    pub info_json: String,
    pub timing: Option<EndpointTiming>,
}

/// The env stops early after the tick on which any of its lanes' episodes ends, or between ticks
/// once cancelled.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LockstepPlay {
    /// Empty is every lane.
    pub lanes: Vec<u32>,
    /// The ticks these lanes have played since their last reset request, as the driver counts them.
    pub start: u64,
    pub count: u32,
    /// `count × lanes × stride` bytes each, tick-major.
    pub commands: Vec<PartValues>,
    pub observe_every: bool,
    /// Offsets whose observation the driver needs at once, ascending.
    pub observe_at: Vec<u32>,
    /// Ascending by tick.
    pub renders: Vec<TickLanes>,
    /// The longest the env may hold a played tick before sending it (0: the env's own bound).
    pub max_hold_us: u32,
    /// A reply is sent once it holds this many bytes (0: the env's own threshold); a tick is never
    /// split.
    pub max_reply_bytes: u32,
    /// The tick the play stops at carries the lanes' observation.
    pub observe_stop: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TickLanes {
    /// Its offset in the play.
    pub tick: u32,
    pub lanes: Vec<u32>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TickParts {
    /// Its offset in the play.
    pub tick: u32,
    pub parts: Vec<PartValues>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TickRender {
    /// Its offset in the play.
    pub tick: u32,
    pub lane: u32,
    /// Empty when the env rendered nothing.
    pub png: Bytes,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PlayStop {
    /// Not set, or a value this build does not know.
    #[default]
    Unspecified,
    Count,
    EpisodeEnd,
    /// The play's `start` was not where its lanes are; nothing was played.
    NotContinuous,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlayEnd {
    /// All sent before or with it.
    pub played: u32,
    pub stop: PlayStop,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LockstepTicks {
    /// Its offset in the play.
    pub first: u32,
    /// 0 only when nothing was played.
    pub count: u32,
    /// `f64 [count × lanes]`, tick-major.
    pub reward: Bytes,
    /// `bool [count × lanes]`.
    pub terminated: Bytes,
    /// `bool [count × lanes]`.
    pub truncated: Bytes,
    /// One per tick, empty when the env returned no info.
    pub info_json: Vec<String>,
    /// One per tick.
    pub timing: Vec<EndpointTiming>,
    pub observations: Vec<TickParts>,
    pub renders: Vec<TickRender>,
    /// On the play's last reply only.
    pub end: Option<PlayEnd>,
}

/// The next actions of an env that chunks itself, before the first of them is stepped.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LockstepPlan {
    /// Empty is every lane.
    pub lanes: Vec<u32>,
    /// The env's chunk, or fewer when the episode is truncated after the last of them.
    pub count: u32,
    /// `count × lanes × stride` bytes each, tick-major.
    pub commands: Vec<PartValues>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LockstepOp {
    Step(LockstepStep),
    Reset(LockstepReset),
    /// One lane's frame.
    Render(u32),
    /// Is the route to the env up?
    Probe,
    Play(Box<LockstepPlay>),
    Plan(LockstepPlan),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LockstepRequest {
    pub request_id: u64,
    pub op: LockstepOp,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LockstepResult {
    Obs(Box<LockstepReply>),
    /// PNG bytes; empty for none.
    Frame(Bytes),
    Probe,
    /// JSON `{code, message, recoverable}`, with an optional `class`.
    Failure(String),
    Ticks(Box<LockstepTicks>),
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct LockstepDescription {
    pub parts: Vec<PartSpec>,
    /// Of the table its parts follow.
    pub spec_version: u32,
    /// A decoded description omits values this build does not know.
    pub clocks: Vec<ClockMode>,
    /// The ticks one step request advances (0 or 1: one).
    pub chunk_ticks: u32,
    /// 0: undeclared.
    pub tick_hz: f64,
    pub lanes: u32,
    pub requires: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LockstepResponse {
    pub request_id: u64,
    pub result: LockstepResult,
}
