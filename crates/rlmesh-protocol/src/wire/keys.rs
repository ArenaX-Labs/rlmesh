#[allow(unused_imports)]
use crate::prelude::*;

use crate::wire::ids::{ParticipantId, SessionId, TenantId};
use crate::wire::version::GENERATION;

/// It hosts any session of `tenant` a participant attaches to.
pub fn session_server(tenant: &TenantId) -> String {
    format!("rlmesh/v{GENERATION}/{tenant}/server")
}

pub fn tenant_participants(tenant: &TenantId) -> String {
    format!("rlmesh/v{GENERATION}/{tenant}/s/*/p/*")
}

/// Of any tenant.
pub fn session_hosts() -> String {
    format!("rlmesh/v{GENERATION}/*/s/*/host/state")
}

pub fn session_of(key: &str) -> Option<(&str, SessionId)> {
    let mut segments = key.split('/').skip(2);
    let tenant = segments.next()?;
    (segments.next()? == "s").then_some(())?;
    Some((tenant, segments.next()?.parse().ok()?))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionKeys {
    prefix: String,
}

impl SessionKeys {
    pub fn new(tenant: &TenantId, session: SessionId) -> Self {
        Self {
            prefix: format!("rlmesh/v{GENERATION}/{tenant}/s/{session}"),
        }
    }

    pub fn prefix(&self) -> &str {
        &self.prefix
    }

    pub fn host_liveliness(&self) -> String {
        format!("{}/host", self.prefix)
    }

    /// Queryable, and published on every change, signed.
    pub fn host_state(&self) -> String {
        format!("{}/host/state", self.prefix)
    }

    /// Signed, about once a second.
    pub fn host_health(&self) -> String {
        format!("{}/host/health", self.prefix)
    }

    /// Queryable, and published when it changes, signed.
    pub fn host_view(&self, robot: &ParticipantId) -> String {
        format!("{}/host/view/{robot}", self.prefix)
    }

    pub fn host_views(&self) -> String {
        format!("{}/host/view/*", self.prefix)
    }

    pub fn view_of(&self, key: &str) -> Option<ParticipantId> {
        let robot = key
            .strip_prefix(&self.prefix)?
            .strip_prefix("/host/view/")?;
        ParticipantId::new(robot).ok()
    }

    /// The only request that isn't sealed.
    pub fn handshake(&self) -> String {
        format!("{}/hs", self.prefix)
    }

    pub fn ctl(&self) -> String {
        format!("{}/ctl", self.prefix)
    }

    pub fn participant(&self, id: &ParticipantId) -> String {
        format!("{}/p/{id}", self.prefix)
    }

    pub fn participants(&self) -> String {
        format!("{}/p/*", self.prefix)
    }

    pub fn heartbeat(&self, id: &ParticipantId) -> String {
        format!("{}/p/{id}/hb", self.prefix)
    }

    /// What a robot's datagram probes are sealed on: nothing is published there.
    pub fn datagram_probe(&self, id: &ParticipantId) -> String {
        format!("{}/p/{id}/udp", self.prefix)
    }

    pub fn heartbeats(&self) -> String {
        format!("{}/p/*/hb", self.prefix)
    }

    pub fn heartbeat_echo(&self, id: &ParticipantId) -> String {
        format!("{}/p/{id}/hb/echo", self.prefix)
    }

    /// Sealed under the robot's own `k_down`.
    pub fn participant_view(&self, id: &ParticipantId) -> String {
        format!("{}/p/{id}/view", self.prefix)
    }

    pub fn participant_keys(&self, id: &ParticipantId) -> String {
        format!("{}/p/{id}/keys", self.prefix)
    }

    pub fn report(&self, id: &ParticipantId) -> String {
        format!("{}/p/{id}/report", self.prefix)
    }

    pub fn reports(&self) -> String {
        format!("{}/p/*/report", self.prefix)
    }

    /// `path` may end in `/_applied`.
    pub fn data(&self, robot: &ParticipantId, path: &str) -> String {
        format!("{}/d/{robot}/{path}", self.prefix)
    }

    pub fn commands(&self, robot: &ParticipantId, path: &str) -> String {
        format!("{}/c/{robot}/{path}", self.prefix)
    }

    pub fn history(&self, robot: &ParticipantId, path: &str) -> String {
        format!("{}/h/{robot}/{path}", self.prefix)
    }

    pub fn histories(&self) -> String {
        format!("{}/h/**", self.prefix)
    }

    pub fn lockstep(&self, robot: &ParticipantId) -> String {
        format!("{}/l/{robot}", self.prefix)
    }

    pub fn model(&self, model: &ParticipantId) -> String {
        format!("{}/m/{model}", self.prefix)
    }

    pub fn participant_of(&self, key: &str) -> Option<ParticipantId> {
        let rest = key.strip_prefix(&self.prefix)?.strip_prefix("/p/")?;
        let id = rest.split('/').next()?;
        ParticipantId::new(id).ok()
    }

    pub fn estop(&self, id: &ParticipantId) -> String {
        format!("{}/estop/{id}", self.prefix)
    }

    pub fn estops(&self) -> String {
        format!("{}/estop/*", self.prefix)
    }

    pub fn history_of<'a>(&self, key: &'a str) -> Option<(ParticipantId, &'a str)> {
        let rest = key.strip_prefix(&self.prefix)?.strip_prefix("/h/")?;
        let (robot, path) = rest.split_once('/')?;
        Some((ParticipantId::new(robot).ok()?, path))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_follow_the_layout_and_parse_back() {
        let tenant = TenantId::new("acme").expect("tenant");
        let session = SessionId::named("keys");
        let keys = SessionKeys::new(&tenant, session);
        let me = ParticipantId::new("haptic-emu").expect("id");
        let ur = ParticipantId::new("ur10e").expect("id");
        assert_eq!(
            keys.heartbeat(&me),
            format!("rlmesh/v2/acme/s/{session}/p/haptic-emu/hb")
        );
        assert_eq!(
            keys.participant_of(&keys.heartbeat_echo(&me)),
            Some(me.clone())
        );
        assert_eq!(keys.participant_of(&keys.report(&me)), Some(me.clone()));
        assert_eq!(
            keys.participant_of(&keys.participant(&me)),
            Some(me.clone())
        );
        assert_eq!(keys.participant_of(&keys.ctl()), None);
        assert_eq!(keys.participant_of("elsewhere/p/x"), None);
        assert_eq!(
            keys.data(&ur, "wrist/cam"),
            format!("rlmesh/v2/acme/s/{session}/d/ur10e/wrist/cam")
        );
        assert_eq!(
            keys.data(&ur, "arm/_applied"),
            format!("rlmesh/v2/acme/s/{session}/d/ur10e/arm/_applied")
        );
        assert_eq!(
            keys.commands(&ur, "arm"),
            format!("rlmesh/v2/acme/s/{session}/c/ur10e/arm")
        );
        assert_eq!(
            keys.history_of(&keys.history(&ur, "left/wrist/cam")),
            Some((ur.clone(), "left/wrist/cam"))
        );
        assert_eq!(keys.history_of(&keys.data(&ur, "arm")), None);
        assert_eq!(keys.view_of(&keys.host_view(&ur)), Some(ur.clone()));
        assert_eq!(keys.view_of(&keys.host_state()), None);
        assert_eq!(
            keys.lockstep(&ur),
            format!("rlmesh/v2/acme/s/{session}/l/ur10e")
        );
        let p = format!("rlmesh/v2/acme/s/{session}");
        for (key, want) in [
            (session_server(&tenant), "rlmesh/v2/acme/server".to_string()),
            (
                tenant_participants(&tenant),
                "rlmesh/v2/acme/s/*/p/*".into(),
            ),
            (session_hosts(), "rlmesh/v2/*/s/*/host/state".into()),
            (keys.prefix().to_string(), p.clone()),
            (keys.host_liveliness(), format!("{p}/host")),
            (keys.host_state(), format!("{p}/host/state")),
            (keys.host_health(), format!("{p}/host/health")),
            (keys.host_views(), format!("{p}/host/view/*")),
            (keys.handshake(), format!("{p}/hs")),
            (keys.ctl(), format!("{p}/ctl")),
            (keys.participants(), format!("{p}/p/*")),
            (keys.datagram_probe(&ur), format!("{p}/p/ur10e/udp")),
            (keys.heartbeats(), format!("{p}/p/*/hb")),
            (keys.participant_view(&ur), format!("{p}/p/ur10e/view")),
            (keys.participant_keys(&ur), format!("{p}/p/ur10e/keys")),
            (keys.reports(), format!("{p}/p/*/report")),
            (keys.histories(), format!("{p}/h/**")),
            (keys.model(&ur), format!("{p}/m/ur10e")),
            (keys.estop(&me), format!("{p}/estop/haptic-emu")),
            (keys.estops(), format!("{p}/estop/*")),
        ] {
            assert_eq!(key, want);
        }
        assert_eq!(session_of(&keys.host_state()), Some(("acme", session)));
        assert_eq!(session_of("rlmesh/v2/acme/server"), None);
        for key in [
            keys.data(&ur, "arm"),
            keys.commands(&ur, "arm"),
            keys.history(&ur, "arm"),
            keys.host_state(),
            keys.handshake(),
            keys.ctl(),
        ] {
            assert!(key.split('/').all(|c| !c.is_empty() && !c.contains('*')));
        }
    }
}
