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
