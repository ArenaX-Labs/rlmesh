use crate::prelude::*;

use alloc::collections::BTreeMap;
use core::fmt;

use crate::wire::contract::{ActionGrid, Demand, StreamContract};
use crate::wire::heartbeat::ClockRefusal;
use crate::wire::ids::{ChannelId, Epoch, Fingerprint, LeaseToken, ParticipantId, SessionId};
use crate::wire::key::{IssuedKey, KeysAck};
use crate::wire::part::{PartSpec, StreamSpec};

/// One participant may hold several.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Role {
    Embodiment,
    Controller,
    Observer,
}

/// The session mode, owned by the host and enforced by every edge.
///
/// ```text
/// DISARMED ──arm──▶ ARMED ──grant lease──▶ ACTIVE ──lease lapse──▶ SAFE
///     ▲               ▲  ◀──release last lease─┘                    │
///     └──── disarm ───┴───────────── arm (fresh epoch) ─────────────┘
/// ANY ──estop──▶ ESTOP (latched; leaving needs local clear, disarm, arm)
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mode {
    Disarmed,
    Armed,
    Active,
    /// Re-arming, in a fresh epoch, is the way back.
    Safe,
    Estop,
}

impl fmt::Display for Mode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Disarmed => "DISARMED",
            Self::Armed => "ARMED",
            Self::Active => "ACTIVE",
            Self::Safe => "SAFE",
            Self::Estop => "ESTOP",
        })
    }
}

/// A higher class preempts a lower one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PriorityClass {
    /// Scripted controllers.
    Scripted,
    /// Model replicas.
    #[default]
    Model,
    /// Human operators (jump-in teleop).
    Operator,
    /// Safety supervisors.
    Safety,
}

impl PriorityClass {
    /// Lowest first.
    pub const ALL: [Self; 4] = [Self::Scripted, Self::Model, Self::Operator, Self::Safety];

    /// `scripted`, `model`, `operator` or `safety`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Scripted => "scripted",
            Self::Model => "model",
            Self::Operator => "operator",
            Self::Safety => "safety",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|class| class.name() == name)
    }
}

impl core::fmt::Display for PriorityClass {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.name())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ClockMode {
    /// The host's monotonic clock plus per-participant mappings.
    #[default]
    Wall,
    /// Reserved: nothing sends it.
    Virtual,
    /// An env advances one tick per step request and waits between them.
    Stepped,
}

/// One code for a mode change, an edge or the host going SAFE, and a lease ending.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ReasonCode {
    #[default]
    Unspecified,
    Armed,
    Disarmed,
    FirstLease,
    LastRelease,
    /// A `ctl` `Estop` through the host.
    EstopRemote,
    /// `robot.estop()` or a hardware input at the edge.
    EstopLocal,
    /// An e-stop signal latched at the edge.
    EstopSignal,
    EstopCleared,
    /// The lease holder's heartbeats lapsed.
    HolderLost,
    /// The holder was silent past its lease's ttl.
    HeartbeatLapse,
    /// Edge: no valid action within `hold_max`.
    QueueDry,
    /// Edge: the lease expired by the edge's clock.
    EdgeLeaseLapsed,
    /// Edge: a group handover took longer than `hold_max`.
    HandoverTimeout,
    /// The robot fell back on its own.
    DeviceWatchdog,
    RobotLost,
    /// Participant side only.
    HostLost,
    Released,
    Preempted,
    Rebound,
    VoidedBySafe,
    VoidedByEstop,
    VoidedByDisarm,
    /// Arm or reset.
    VoidedByEpoch,
    PartRemoved,
    HolderDetached,
    Revoked,
    AccessChanged,
}

impl ReasonCode {
    /// Without the wire's enum prefix.
    pub fn name(self) -> &'static str {
        match self {
            Self::Unspecified => "UNSPECIFIED",
            Self::Armed => "ARMED",
            Self::Disarmed => "DISARMED",
            Self::FirstLease => "FIRST_LEASE",
            Self::LastRelease => "LAST_RELEASE",
            Self::EstopRemote => "ESTOP_REMOTE",
            Self::EstopLocal => "ESTOP_LOCAL",
            Self::EstopSignal => "ESTOP_SIGNAL",
            Self::EstopCleared => "ESTOP_CLEARED",
            Self::HolderLost => "HOLDER_LOST",
            Self::HeartbeatLapse => "HEARTBEAT_LAPSE",
            Self::QueueDry => "QUEUE_DRY",
            Self::EdgeLeaseLapsed => "EDGE_LEASE_LAPSED",
            Self::HandoverTimeout => "HANDOVER_TIMEOUT",
            Self::DeviceWatchdog => "DEVICE_WATCHDOG",
            Self::RobotLost => "ROBOT_LOST",
            Self::HostLost => "HOST_LOST",
            Self::Released => "RELEASED",
            Self::Preempted => "PREEMPTED",
            Self::Rebound => "REBOUND",
            Self::VoidedBySafe => "VOIDED_BY_SAFE",
            Self::VoidedByEstop => "VOIDED_BY_ESTOP",
            Self::VoidedByDisarm => "VOIDED_BY_DISARM",
            Self::VoidedByEpoch => "VOIDED_BY_EPOCH",
            Self::PartRemoved => "PART_REMOVED",
            Self::HolderDetached => "HOLDER_DETACHED",
            Self::Revoked => "REVOKED",
            Self::AccessChanged => "ACCESS_CHANGED",
        }
    }
}

impl fmt::Display for ReasonCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Reason {
    pub code: ReasonCode,
    /// Empty: none.
    pub by: String,
    /// Empty: none.
    pub detail: String,
    /// Host session clock (the participant's for `HostLost`).
    pub at_ns: i64,
    pub revision: u64,
    /// The host authenticated the sender itself.
    pub verified: bool,
}

impl Reason {
    pub fn new(code: ReasonCode) -> Self {
        Self {
            code,
            ..Self::default()
        }
    }
}

impl fmt::Display for Reason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.code)?;
        if !self.by.is_empty() {
            write!(f, " by {}", self.by)?;
        }
        if !self.detail.is_empty() {
            write!(f, ": {}", self.detail)?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeaseEnd {
    pub lease: Lease,
    pub reason: Reason,
    /// The lease that preempted or re-issued it.
    pub by: Option<Lease>,
    /// A release that handed the parts back: the participant the lease had preempted, who takes
    /// them again.
    pub to: Option<ParticipantId>,
}

/// Never lowered: a snapshot showing `epoch ≥ E` proves the host stopped at or after epoch E.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LastStop {
    pub epoch: Epoch,
    pub revision: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParticipantInfo {
    pub id: ParticipantId,
    pub name: String,
    pub roles: Vec<Role>,
    pub priority: PriorityClass,
    /// On the host's session clock.
    pub attached_ns: i64,
    pub protocol_minor: u32,
    pub supports: Vec<String>,
    pub requires: Vec<String>,
    /// Empty: none.
    pub workflow_edition: String,
    /// A robot whose heartbeats lapsed stays in the roster, absent, while its parts remain.
    pub present: bool,
    pub left: Option<Reason>,
    pub device: String,
    /// Rises with every handshake that takes effect.
    pub generation: u32,
}

impl ParticipantInfo {
    pub fn has_role(&self, role: Role) -> bool {
        self.roles.contains(&role)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lease {
    pub channel: ChannelId,
    pub holder: ParticipantId,
    pub priority: PriorityClass,
    pub token: LeaseToken,
    /// Each heartbeat from the holder pushes `expires_ns` to arrival + ttl.
    pub ttl_ns: u64,
    pub granted_ns: i64,
    /// On the host's session clock.
    pub expires_ns: i64,
    pub binding: Fingerprint,
    /// The id of its `k_cmd`: never the key itself.
    pub key_id: u32,
}

/// `session_ns = participant_ns + offset_ns`, within `± error_ns`.
#[derive(Clone, Debug, PartialEq)]
pub struct ClockMapping {
    pub participant: ParticipantId,
    pub offset_ns: i64,
    /// As of the snapshot.
    pub error_ns: u64,
    pub rtt_ns: u64,
    pub sample_ns: i64,
    /// The error grows by it with the sample's age.
    pub drift_bound_ppm: f64,
}

impl ClockMapping {
    pub fn to_session_ns(&self, participant_ns: i64) -> (i64, u64) {
        (participant_ns.saturating_add(self.offset_ns), self.error_ns)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BindingRecord {
    pub participant: ParticipantId,
    pub fingerprint: Fingerprint,
    pub revision: u32,
    /// JSON, opaque to the host.
    pub table_json: String,
    pub channels: Vec<ChannelId>,
    /// 0: unset.
    pub replan_hz: f64,
    /// One per bound input stream.
    pub contracts: Vec<StreamContract>,
    /// One per commanded part.
    pub grids: Vec<ActionGrid>,
}

impl BindingRecord {
    pub fn grid(&self, channel: ChannelId) -> Option<core::time::Duration> {
        self.grids
            .iter()
            .find(|g| g.channel == channel)
            .map(|g| g.dt)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum FenceError {
    #[error("epoch {got} is not the current {current}")]
    StaleEpoch { current: Epoch, got: Epoch },
    #[error("no lease on {channel}")]
    NoLease { channel: ChannelId },
    #[error("token {got} on {channel} is fenced; the current lease is {current}")]
    StaleToken {
        channel: ChannelId,
        current: LeaseToken,
        got: LeaseToken,
    },
    #[error("the lease on {channel} expired")]
    Expired { channel: ChannelId },
}

#[derive(Clone, Debug, PartialEq)]
pub struct AuthoritySnapshot {
    pub session: SessionId,
    pub epoch: Epoch,
    /// Bumps on every structural change.
    pub revision: u64,
    pub mode: Mode,
    pub estop_latched: bool,
    pub roster: Vec<ParticipantInfo>,
    pub leases: Vec<Lease>,
    pub clocks: Vec<ClockMapping>,
    pub host_ns: i64,
    pub parts: Vec<PartSpec>,
    pub protocol_minor: u32,
    pub supports: Vec<String>,
    pub clock_mode: ClockMode,
    /// 0 in wall mode.
    pub tick_ns: u64,
    pub bindings: Vec<BindingRecord>,
    pub contract: BTreeMap<ParticipantId, Fingerprint>,
    /// Of every stream some binding has a contract on.
    pub demands: Vec<Demand>,
    pub mode_reason: Reason,
    /// Oldest first: of holders still in the roster, and those that handed a part back to
    /// someone who is.
    pub ended: Vec<LeaseEnd>,
    pub last_stop: LastStop,
    /// Stopped on their own, and waiting to be re-armed by name.
    pub held: Vec<HeldRobot>,
    /// Every robot that left with parts that nobody knows to be safe, in this session or one of
    /// its name before it, also when it is back ([`Self::gone`]).
    pub left: Vec<LeftRobot>,
}

/// A robot that left with parts that nobody knows to be safe: a command reached them, and no
/// safe behaviour is known to have followed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeftRobot {
    /// The robot.
    pub robot: ParticipantId,
    /// The device it ran on.
    pub device: String,
    /// Its parts that may still move, by path.
    pub parts: Vec<String>,
    /// When it left, session time.
    pub at_ns: i64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeldRobot {
    pub robot: ParticipantId,
    pub reason: Reason,
}

pub fn held_refusal(robot: &ParticipantId, why: &Reason) -> String {
    let code = match (why.code, &why.detail[..]) {
        (ReasonCode::DeviceWatchdog, detail) if !detail.is_empty() => detail.to_string(),
        (code, _) => code.to_string(),
    };
    format!("{robot} stopped on its own ({code}): call robot.rearm(\"{robot}\") to drive it again")
}

/// Who set the e-stop that stands for `why`, how long before `now_ns`, and how to clear it.
pub fn estop_refusal(why: &Reason, now_ns: i64) -> String {
    let seconds = now_ns.saturating_sub(why.at_ns).max(0) / 1_000_000_000;
    let ago = match seconds {
        ..120 => format!("{seconds} s"),
        120..7200 => format!("{} min", seconds / 60),
        7200..172_800 => format!("{} h", seconds / 3600),
        _ => format!("{} days", seconds / 86_400),
    };
    let detail = match &why.detail[..] {
        "" => String::new(),
        detail => format!(" ({detail})"),
    };
    format!(
        "{} set an e-stop {ago} ago{detail}: robot.clear_estop() clears it, on the robot that set \
         it or on one that joined with the session host's address; then disarm and arm",
        why.by
    )
}

impl AuthoritySnapshot {
    /// Who set the e-stop, when, and how to clear it, while one is latched.
    pub fn estop_refusal(&self) -> Option<String> {
        self.estop_latched
            .then(|| estop_refusal(&self.mode_reason, self.host_ns))
    }

    /// [`Self::left`] without the parts that answer for themselves: those that the same robot, on
    /// the same device, is back with and takes commands for.
    pub fn gone(&self) -> impl Iterator<Item = LeftRobot> {
        self.left.iter().filter_map(|left| {
            let back = self
                .participant(&left.robot)
                .is_some_and(|here| here.present && here.device == left.device);
            let answers = |path: &String| {
                back && self.parts.iter().any(|p| {
                    p.owner == left.robot && p.command.is_some() && p.path.as_str() == path
                })
            };
            let mut gone = left.clone();
            gone.parts.retain(|path| !answers(path));
            (!gone.parts.is_empty()).then_some(gone)
        })
    }

    /// What the host would refuse a lease on it with.
    pub fn held_refusal(&self, robot: &ParticipantId) -> Option<String> {
        let held = self.held.iter().find(|h| &h.robot == robot)?;
        Some(held_refusal(robot, &held.reason))
    }

    pub fn part(&self, channel: ChannelId) -> Option<&PartSpec> {
        self.parts.iter().find(|p| p.channel == channel)
    }

    pub fn part_name(&self, channel: ChannelId) -> String {
        self.stream(channel)
            .map_or_else(|| channel.to_string(), |s| s.qualified())
    }

    pub fn part_at(&self, robot: &ParticipantId, path: &str) -> Option<&PartSpec> {
        self.parts
            .iter()
            .find(|p| &p.owner == robot && p.path.as_str() == path)
    }

    /// A part's samples or its applied stream.
    pub fn stream(&self, channel: ChannelId) -> Option<StreamSpec> {
        self.parts.iter().find_map(|p| {
            if p.channel == channel {
                p.stream().ok()
            } else if p.applied_channel == Some(channel) {
                p.applied_stream().and_then(Result::ok)
            } else {
                None
            }
        })
    }

    /// Judged from this state as the edge judges it.
    pub fn clock_refusal(
        &self,
        channel: ChannelId,
        source: &ParticipantId,
    ) -> Option<ClockRefusal> {
        if self.clock_mode != ClockMode::Wall {
            return None;
        }
        let part = self.part(channel)?;
        let command = part.command.as_ref()?;
        let bound = match &command.group {
            Some(group) => self
                .group_members(&part.owner, group)
                .filter_map(|p| p.command.as_ref())
                .map(|c| c.max_clock_error)
                .min()?,
            None => command.max_clock_error,
        };
        ClockRefusal::judge(
            channel,
            u64::try_from(bound.as_nanos()).unwrap_or(u64::MAX),
            [
                (&part.owner, self.clock(&part.owner)?.error_ns),
                (source, self.clock(source)?.error_ns),
            ],
        )
    }

    pub fn group_members<'a>(
        &'a self,
        robot: &'a ParticipantId,
        group: &'a str,
    ) -> impl Iterator<Item = &'a PartSpec> + 'a {
        self.parts.iter().filter(move |p| {
            &p.owner == robot
                && p.command
                    .as_ref()
                    .is_some_and(|c| c.group.as_deref() == Some(group))
        })
    }

    pub fn lease(&self, channel: ChannelId) -> Option<&Lease> {
        self.leases.iter().find(|lease| lease.channel == channel)
    }

    pub fn participant(&self, id: &ParticipantId) -> Option<&ParticipantInfo> {
        self.roster.iter().find(|p| &p.id == id)
    }

    pub fn clock(&self, id: &ParticipantId) -> Option<&ClockMapping> {
        self.clocks.iter().find(|c| &c.participant == id)
    }

    pub fn binding(&self, id: &ParticipantId) -> Option<&BindingRecord> {
        self.bindings.iter().find(|b| &b.participant == id)
    }

    pub fn demand(&self, channel: ChannelId) -> Option<&Demand> {
        self.demands.iter().find(|d| d.channel == channel)
    }

    pub fn check_fence(
        &self,
        channel: ChannelId,
        token: LeaseToken,
        epoch: Epoch,
    ) -> Result<&Lease, FenceError> {
        fence(self.epoch, self.lease(channel), channel, token, epoch)
    }

    /// A later revision, or a later republish of the same one with fresher clock mappings.
    pub fn is_newer_than(&self, other: &Self) -> bool {
        (self.revision, self.host_ns) > (other.revision, other.host_ns)
    }
}

/// Shared by the host and the edges.
pub fn fence(
    current_epoch: Epoch,
    lease: Option<&Lease>,
    channel: ChannelId,
    token: LeaseToken,
    epoch: Epoch,
) -> Result<&Lease, FenceError> {
    if epoch != current_epoch {
        return Err(FenceError::StaleEpoch {
            current: current_epoch,
            got: epoch,
        });
    }
    let lease = lease.ok_or(FenceError::NoLease { channel })?;
    if lease.token != token {
        return Err(FenceError::StaleToken {
            channel,
            current: lease.token,
            got: token,
        });
    }
    Ok(lease)
}

/// Every robot edge latches it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EstopSignal {
    pub reason: String,
    /// On the sender's clock.
    pub sent_ns: i64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Command {
    /// A re-join keeps held leases.
    Attach {
        name: String,
        roles: Vec<Role>,
        priority: PriorityClass,
        protocol_minor: u32,
        supports: Vec<String>,
        /// Refused with `Incompatible` when the host lacks one.
        requires: Vec<String>,
        workflow_edition: String,
        /// The embodiment's latch from its previous session: the session starts in ESTOP with this
        /// reason.
        estop: Option<Reason>,
    },
    /// Leave, releasing leases and removing owned parts.
    Detach {
        /// A robot's parts, by path, that may still move on their last command.
        moving: Vec<String>,
        /// Those that are safe since their last command. One in neither took no command from
        /// this process.
        safe: Vec<String>,
    },
    /// In a fresh epoch; nothing when already armed. It clears no robot's hold.
    Arm,
    /// On the wire, an `Arm` naming the robot.
    Rearm {
        robot: ParticipantId,
    },
    /// Revokes every lease.
    Disarm,
    DeclareParts {
        spec_version: u32,
        /// As authored: the host normalises it.
        robot_json: String,
        /// The part paths this robot process can seal.
        seal: Vec<String>,
    },
    /// A changed fingerprint voids the controller's leases and re-issues them under fresh tokens.
    DeclareBinding {
        fingerprint: Fingerprint,
        revision: u32,
        table_json: String,
        channels: Vec<ChannelId>,
        replan_hz: f64,
        contracts: Vec<StreamContract>,
        grids: Vec<ActionGrid>,
    },
    DemandAck {
        channel: ChannelId,
        revision: u64,
    },
    /// All or none; also renews.
    GrantLease {
        channels: Vec<ChannelId>,
        /// Released in the same revision: a switch between members of one command group.
        release: Vec<ChannelId>,
        binding: Fingerprint,
        /// `None`: the session's lease grace.
        ttl_ns: Option<u64>,
    },
    ReleaseLease {
        channels: Vec<ChannelId>,
        token: LeaseToken,
        /// The participant this lease preempted, who takes the parts again. `None`: a plain
        /// release.
        to: Option<ParticipantId>,
    },
    /// Accepted from anyone.
    Estop {
        reason: String,
        /// `EstopLocal` or `EstopSignal` when an edge reports its own latch; anything else is a
        /// remote e-stop.
        code: ReasonCode,
        /// Whose signal the edge latched.
        origin: Option<ParticipantId>,
        /// On the sender's clock (0: not given).
        at_ns: i64,
    },
    /// An embodiment's local clear of a latched e-stop.
    Clear,
    /// An embodiment fell back on its own account: ACTIVE, ARMED and DISARMED go SAFE; SAFE and
    /// ESTOP record why.
    EnterSafe {
        reason: String,
        code: ReasonCode,
    },
    KeysAck(KeysAck),
    /// Answered with every key issued to the sender's generation.
    GetKeys,
    /// Keep the host's recent recording as an incident: whoever may arm may keep.
    Keep {
        label: String,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Request {
    pub from: ParticipantId,
    /// What the sender believes current; lease grants enforce it.
    pub epoch: Option<Epoch>,
    /// Rises per participant generation from 1; a retry keeps it.
    pub request_id: u64,
    pub command: Command,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CtlStatus {
    InvalidRequest,
    NotAttached,
    Forbidden,
    InvalidTransition,
    EstopLatched,
    StaleEpoch,
    StaleToken,
    LeaseBusy,
    UnknownPath,
    /// Declared but not implemented.
    Unsupported,
    Incompatible,
    /// Held by an equal or higher class, or by the requester without releasing it.
    GroupBusy,
    /// A part outside the requester's binding.
    NotBound,
    /// Some stream of the requester's binding has not installed a plan that includes its contract.
    NotReady,
    /// Unknown, superseded or forged keys.
    Unauthenticated,
    /// The sender's device may not do this.
    NotAuthorized,
    /// Below the host's reply window: never applied, and its first outcome is unknown.
    Expired,
    /// The participant a verb names isn't attached.
    NotPresent,
    /// A pair server that serves one client at a time is serving another.
    Busy,
}

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{status:?}: {message}")]
pub struct CtlError {
    pub status: CtlStatus,
    pub message: String,
}

impl CtlError {
    pub fn new(status: CtlStatus, message: impl fmt::Display) -> Self {
        Self {
            status,
            message: message.to_string(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CtlReply {
    pub result: Result<(), CtlError>,
    /// Right after the verb, accepted or not.
    pub state: AuthoritySnapshot,
    /// One per part.
    pub leases: Vec<Lease>,
    pub request_id: u64,
    pub keys: Vec<IssuedKey>,
}

/// Noise IK msg 1, with an empty payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandshakeRequest {
    pub participant: ParticipantId,
    pub noise: Vec<u8>,
    /// 0: none sent.
    pub wire_revision: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandshakeAccept {
    /// Rises per host instance.
    pub generation: u32,
    pub device: String,
    /// `None`: observer only.
    pub max_priority: Option<PriorityClass>,
    pub host_sign_key: [u8; 32],
    pub host_instance: u64,
    /// `k_up`, participant to host.
    pub up_key_id: u32,
    /// `k_down`, host to participant.
    pub down_key_id: u32,
    pub datagram: Option<crate::wire::datagram::DatagramOffer>,
    /// 0: none sent.
    pub wire_revision: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_clock_mapping_moves_a_participants_time_by_its_offset_and_keeps_its_error() {
        let mapping = ClockMapping {
            participant: ParticipantId::new("robot").expect("id"),
            offset_ns: -5,
            error_ns: 7,
            rtt_ns: 0,
            sample_ns: 0,
            drift_bound_ppm: 0.0,
        };
        assert_eq!(mapping.to_session_ns(100), (95, 7));
        assert_eq!(mapping.to_session_ns(i64::MIN), (i64::MIN, 7));
    }
}
