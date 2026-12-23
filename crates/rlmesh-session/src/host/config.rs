//! How a host runs: [`HostConfig`] and the history store's [`HistoryConfig`].

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use crate::wire::{ParticipantId, SessionId, TenantId};
use rlmesh_protocol::auth::{Device, HostIdentity, Pin};

use crate::authority::{Kept, SealPolicy};
use crate::clock::{Clock, MonotonicClock, OffsetEstimatorConfig};
use crate::error::SessionError;
use crate::host::OsRng;
#[cfg(doc)]
use crate::{authority::AuthorityConfig, host::SessionHost};

/// What the history store keeps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HistoryConfig {
    /// Keep histories at all.
    pub enabled: bool,
    /// Keep bulk streams (cameras) too. Off by default: a raw camera ring is
    /// large, and windows on bulk streams are rare.
    pub bulk: bool,
    /// Samples kept per stream: the controller-side history cap.
    pub depth: usize,
}

impl Default for HistoryConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            bulk: false,
            depth: 1024,
        }
    }
}

/// How a host runs.
#[derive(Clone)]
pub struct HostConfig {
    /// The tenant namespace.
    pub tenant: TenantId,
    /// The session.
    pub session: SessionId,
    /// The session clock (wall mode: the host's monotonic clock).
    pub clock: Arc<dyn Clock>,
    /// How long a lease holder's heartbeats may stop before its lease lapses.
    pub lease_grace: Duration,
    /// How long any participant's heartbeats may stop before it is lost (at
    /// least `lease_grace`; a liveliness delete shortens it to that).
    pub presence_grace: Duration,
    /// How often lease expiry is checked: the lapse latency on top of grace.
    pub tick: Duration,
    /// Republish the snapshot this often, so clock mappings stay fresh. While
    /// any lease is held the host also republishes every quarter of
    /// `lease_grace`, so edges see renewed expiries in time. Keep it well under 5 s: a robot
    /// that hears nothing from its host for that long joins again.
    pub republish: Duration,
    /// Log every participant's link health this often (`None`: never).
    pub health_log: Option<Duration>,
    /// How participants' clock offsets are filtered.
    pub offset: OffsetEstimatorConfig,
    /// Features this session implements.
    pub supports: Vec<String>,
    /// The history store.
    pub history: HistoryConfig,
    /// The parts whose streams, chunks and lockstep traffic are encrypted
    /// rather than signed: none by default.
    pub seal: SealPolicy,
    /// The host's keys, shared by every session a multi-session host runs:
    /// participants handshake with its static key, and it signs its
    /// broadcasts with its Ed25519 key. Holders of its local secret (the
    /// address's key) attach as device `local`.
    pub identity: Arc<HostIdentity>,
    /// The devices besides `local` it accepts, each with its entry; none by default.
    /// One listed as `local` is another key of that device, its entry unused.
    /// Change them at runtime with [`SessionHost::set_access`],
    /// [`SessionHost::admit`] and [`SessionHost::revoke`].
    pub devices: Vec<Device>,
    /// Robot name → its pin (rlmeshd's `[robots.*]`): the device, checked at
    /// the handshake. None by default, so a name binds to its first
    /// embodiment's device for the host instance. Change one at runtime with
    /// [`SessionHost::pin`].
    pub pins: BTreeMap<ParticipantId, Pin>,
    /// Whether a robot that went safe, restarted or came back from a loss
    /// may be leased again at once ([`AuthorityConfig::rearm_robots`]).
    pub rearm_robots: bool,
    /// Answers `Keep`: keeps the session's recent recording, and says
    /// where. `None` by default: refused UNSUPPORTED. A
    /// recording [`crate::server::SessionServer`] sets it.
    pub keep: Option<KeepRecording>,
    /// The host's datagram path: robots that take it get their realtime
    /// parts over UDP. `None` by default: every part rides the session's
    /// links, and the handshake offers nothing. Wall-clock sessions only.
    pub datagram: Option<Arc<crate::host::DatagramRelay>>,
    /// Keep every robot on the datagram path whatever it loses: a setting
    /// for measuring the path (`rlmesh host --board-data udp-only`), where
    /// loss is loss. Off by default: the host moves a robot's realtime parts
    /// back to the session's links when the path is shown broken, and onto
    /// it again once its probes arrive.
    pub datagram_strict: bool,
    /// What an earlier session of this name left: its e-stop, and the robots that may still move.
    /// [`crate::server::SessionServer`] sets it for a session it starts again.
    pub kept: Kept,
}

/// Keeps `session`'s recent recording as an incident named `label`: where
/// it went, or why not.
pub type KeepRecording = Arc<dyn Fn(SessionId, &str) -> Result<String, String> + Send + Sync>;

impl HostConfig {
    /// Defaults for `session` in `tenant`: wall mode, a 250 ms lease grace,
    /// a 1 s presence grace, a 10 ms expiry tick, a 500 ms republish, a
    /// 1 s health log, and fresh keys.
    ///
    /// # Panics
    /// If the operating system's random number generator fails.
    pub fn new(tenant: TenantId, session: SessionId) -> Self {
        Self {
            identity: Arc::new(
                HostIdentity::generate(&mut OsRng)
                    .expect("the operating system's random number generator failed"),
            ),
            tenant,
            session,
            clock: MonotonicClock::new().shared(),
            lease_grace: Duration::from_millis(250),
            presence_grace: Duration::from_secs(1),
            tick: Duration::from_millis(10),
            republish: Duration::from_millis(500),
            health_log: Some(Duration::from_secs(1)),
            offset: OffsetEstimatorConfig::default(),
            supports: crate::wire::version::FEATURES
                .iter()
                .map(ToString::to_string)
                .collect(),
            history: HistoryConfig::default(),
            seal: SealPolicy::None,
            devices: Vec::new(),
            pins: BTreeMap::new(),
            rearm_robots: false,
            keep: None,
            datagram: None,
            datagram_strict: false,
            kept: Kept::default(),
        }
    }

    pub(super) fn validate(&self) -> Result<(), SessionError> {
        if self.lease_grace.is_zero() || self.presence_grace.is_zero() {
            return Err(SessionError::Config(
                "lease_grace and presence_grace must be positive".into(),
            ));
        }
        if self.tick.is_zero() || self.republish.is_zero() {
            return Err(SessionError::Config(
                "tick and republish must be positive".into(),
            ));
        }
        for (i, device) in self.devices.iter().enumerate() {
            if self.devices[..i]
                .iter()
                .any(|d| d.id == device.id || d.public == device.public)
            {
                return Err(SessionError::Config(format!(
                    "device {} is listed twice",
                    device.id
                )));
            }
        }
        Ok(())
    }
}

impl std::fmt::Debug for HostConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut f = f.debug_struct("HostConfig");
        f.field("tenant", &self.tenant)
            .field("session", &self.session)
            .field("lease_grace", &self.lease_grace)
            .field("presence_grace", &self.presence_grace)
            .field("tick", &self.tick)
            .field("republish", &self.republish)
            .field("health_log", &self.health_log)
            .field("offset", &self.offset)
            .field("supports", &self.supports)
            .field("history", &self.history)
            .field("seal", &self.seal)
            .field("devices", &self.devices)
            .field("pins", &self.pins)
            .field("rearm_robots", &self.rearm_robots)
            .field("datagram", &self.datagram.as_ref().map(|d| d.port()));
        f.finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::authority::DeviceAccess;

    fn device(id: &str, key: u8) -> Device {
        Device {
            id: id.into(),
            public: [key; 32],
            access: DeviceAccess::new(None),
        }
    }

    #[test]
    fn a_config_with_a_zero_period_or_a_device_listed_twice_is_refused() {
        type Change = fn(&mut HostConfig);
        let cases: [(&str, Change, Option<&str>); 8] = [
            ("defaults", |_| {}, None),
            (
                "no lease grace",
                |c| c.lease_grace = Duration::ZERO,
                Some("lease_grace"),
            ),
            (
                "no presence grace",
                |c| c.presence_grace = Duration::ZERO,
                Some("lease_grace"),
            ),
            ("no tick", |c| c.tick = Duration::ZERO, Some("tick")),
            (
                "no republish",
                |c| c.republish = Duration::ZERO,
                Some("tick"),
            ),
            (
                "two devices",
                |c| c.devices = vec![device("a", 1), device("b", 2)],
                None,
            ),
            (
                "one id twice",
                |c| c.devices = vec![device("a", 1), device("a", 2)],
                Some("device a"),
            ),
            (
                "one key twice",
                |c| c.devices = vec![device("a", 1), device("b", 1)],
                Some("device b"),
            ),
        ];
        for (case, change, refusal) in cases {
            let mut config = HostConfig::new(TenantId::new("t").expect("tenant"), SessionId::new());
            change(&mut config);
            match (config.validate(), refusal) {
                (Ok(()), None) => {}
                (Err(SessionError::Config(why)), Some(starts)) => {
                    assert!(why.starts_with(starts), "{case}: {why}");
                }
                (got, _) => panic!("{case}: {got:?}"),
            }
        }
    }
}
