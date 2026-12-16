//! Runtime changes of the device table and robot pins.

use crate::wire::{ParticipantId, Role};
use rlmesh_protocol::auth::{Device, LOCAL_DEVICE, Pin};
use tracing::{info, warn};

use crate::authority::{AuthorityEvent, DeviceAccess};
use crate::error::SessionError;
#[cfg(doc)]
use crate::host::SessionHost;
use crate::host::state::{HostState, Io, Output};

impl HostState {
    pub(super) fn set_access(
        &mut self,
        device: &str,
        entry: DeviceAccess,
        io: &mut dyn Io,
    ) -> Result<(), SessionError> {
        if self.authority.config().access.get(device).is_none() {
            return Err(SessionError::Config(format!(
                "device {device} has no entry on this host"
            )));
        }
        let (events, detached) = self.authority.set_access(device, entry, self.now());
        info!(%device, ?detached, "device entry changed");
        self.access_changed(events, io);
        Ok(())
    }

    pub(super) fn admit(&mut self, device: Device, io: &mut dyn Io) -> Result<(), SessionError> {
        if device.id == LOCAL_DEVICE || self.authority.config().access.get(&device.id).is_some() {
            return Err(SessionError::Config(format!(
                "device {} is local or known already",
                device.id
            )));
        }
        self.auth.enroll(device.public, device.id.clone());
        let (events, _) = self
            .authority
            .set_access(&device.id, device.access, self.now());
        info!(device = %device.id, "device admitted");
        self.access_changed(events, io);
        Ok(())
    }

    pub(super) fn revoke(&mut self, device: &str, io: &mut dyn Io) -> Result<(), SessionError> {
        if self.authority.config().access.get(device).is_none() {
            return Err(SessionError::Config(format!(
                "device {device} has no entry on this host"
            )));
        }
        self.auth.unenroll(device);
        let (events, detached) = self.authority.revoke(device, self.now());
        info!(%device, ?detached, "device revoked");
        self.access_changed(events, io);
        Ok(())
    }

    fn access_changed(&mut self, events: Vec<AuthorityEvent>, io: &mut dyn Io) {
        let access = self.authority.config().access.clone();
        self.out.push(Output::HistoryAccess(access.clone()));
        self.record(events, io);
        let now = self.now();
        if let Err(err) = self.auth.issuer().reauthorize(&mut *self.rng, &access, now) {
            warn!(%err, "stream keys");
        }
    }

    pub(super) fn pin(&mut self, robot: &ParticipantId, pin: Option<Pin>, io: &mut dyn Io) {
        let device = pin.as_ref().map(|p| p.device.clone());
        let before = self.auth.pin(robot, pin.clone());
        let embodied = self
            .authority
            .participant(robot)
            .filter(|p| p.present && p.has_role(Role::Embodiment))
            .map(|p| p.device.clone());
        info!(%robot, ?device, "pin changed");
        if before != pin
            && let Some(embodied) = embodied
            && (before.is_some() || device.as_deref() != Some(embodied.as_str()))
        {
            let events = self.authority.participant_lost(robot, self.now());
            self.record(events, io);
        }
    }
}
