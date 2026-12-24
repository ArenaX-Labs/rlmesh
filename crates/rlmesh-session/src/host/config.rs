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

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HistoryConfig {
    pub enabled: bool,
    pub bulk: bool,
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

#[derive(Clone)]
pub struct HostConfig {
    pub tenant: TenantId,
    pub session: SessionId,
    pub clock: Arc<dyn Clock>,
    pub lease_grace: Duration,
    /// At least `lease_grace`, to which a withdrawn liveliness token shortens it.
    pub presence_grace: Duration,
    /// The lapse latency on top of the grace.
    pub tick: Duration,
    /// Well under 5 s: a robot that hears nothing for that long joins again.
    pub republish: Duration,
    pub health_log: Option<Duration>,
    pub offset: OffsetEstimatorConfig,
    pub supports: Vec<String>,
    pub history: HistoryConfig,
    pub seal: SealPolicy,
    pub identity: Arc<HostIdentity>,
    /// One listed as `local` is another key of that device, its entry unused.
    pub devices: Vec<Device>,
    /// A robot not listed is bound to its first embodiment's device.
    pub pins: BTreeMap<ParticipantId, Pin>,
    /// After it went safe, restarted or was lost.
    pub rearm_robots: bool,
    pub keep: Option<KeepRecording>,
    pub datagram: Option<Arc<crate::host::DatagramRelay>>,
    /// For measuring the path, where loss is loss.
    pub datagram_strict: bool,
    /// What an earlier session of this name left: its e-stop, and the robots that may still move.
    /// [`crate::server::SessionServer`] sets it for a session it starts again.
    pub kept: Kept,
}

pub type KeepRecording = Arc<dyn Fn(SessionId, &str) -> Result<String, String> + Send + Sync>;

impl HostConfig {
    /// Panics when the operating system has no randomness.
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
