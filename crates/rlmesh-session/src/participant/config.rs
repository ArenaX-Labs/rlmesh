use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::wire::version::LEASE_HANDBACK;
use crate::wire::{ParticipantId, PriorityClass, Role, SessionId, TenantId};
use rlmesh_protocol::auth::Credential;

use crate::clock::{Clock, MonotonicClock};
#[cfg(doc)]
use crate::participant::Participant;
use crate::participant::edge::LocalLatch;

/// A host instance and the generation it issued.
pub(crate) type Seat = (u64, u32);

/// The seat it had, then one per handshake since, whose attach may not have taken effect.
pub(crate) type OwnSeats = Arc<Mutex<Vec<Seat>>>;

#[derive(Clone)]
pub struct ParticipantConfig {
    pub tenant: TenantId,
    pub session: SessionId,
    pub id: ParticipantId,
    pub name: String,
    pub roles: Vec<Role>,
    pub priority: PriorityClass,
    pub clock: Arc<dyn Clock>,
    pub heartbeat_period: Duration,
    pub ctl_timeout: Duration,
    pub host_timeout: Duration,
    pub supports: Vec<String>,
    pub requires: Vec<String>,
    pub workflow_edition: String,
    pub(crate) latch: Option<Arc<LocalLatch>>,
    pub(crate) own: Option<OwnSeats>,
    pub credential: Option<Credential>,
}

impl ParticipantConfig {
    pub fn new(
        tenant: TenantId,
        session: SessionId,
        id: ParticipantId,
        roles: Vec<Role>,
        priority: PriorityClass,
    ) -> Self {
        let supports = if roles.contains(&Role::Controller) {
            vec![LEASE_HANDBACK.to_string()]
        } else {
            Vec::new()
        };
        Self {
            tenant,
            session,
            name: id.to_string(),
            id,
            roles,
            priority,
            clock: MonotonicClock::new().shared(),
            heartbeat_period: Duration::from_millis(50),
            ctl_timeout: Duration::from_secs(2),
            host_timeout: Duration::from_secs(10),
            supports,
            requires: Vec::new(),
            workflow_edition: String::new(),
            latch: None,
            own: None,
            credential: None,
        }
    }
}

impl std::fmt::Debug for ParticipantConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParticipantConfig")
            .field("tenant", &self.tenant)
            .field("session", &self.session)
            .field("id", &self.id)
            .field("roles", &self.roles)
            .field("priority", &self.priority)
            .field("heartbeat_period", &self.heartbeat_period)
            .field("ctl_timeout", &self.ctl_timeout)
            .finish_non_exhaustive()
    }
}
